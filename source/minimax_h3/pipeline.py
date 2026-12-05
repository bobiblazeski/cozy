"""Imperative MiniMax-H3 pipeline built from standalone components.

The pipeline is a thin demonstration of how the components chain:

    encode_conditioning(prompt)  -> Conditioning  (.npz save/load boundary)
    denoise(conditioning, ...)   -> latents       (per-step .npz checkpoints)
    decode(latents)              -> video + audio
    mux(decoded, path)           -> mp4

Every stage loads only the component(s) it needs onto the accelerator and
releases them afterwards, so the four large components never coexist on an
8 GB GPU. ``ComponentsManager`` is the registry that resolves them by name.

One pipeline serves every workflow: ``workflow=`` selects the conditioning
through the ``WORKFLOWS`` registry (``t2va`` default, ``fl2va`` for keyframes,
``ref2va`` for reference images / videos / audio) and never swaps a checkpoint
or component.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from diffusers import ComponentsManager

from .config import (
    DEFAULT_MODEL_ROOT,
    H3RunConfig,
    H3_AUDIO_SAMPLE_RATE,
    H3_FPS,
    latent_shapes,
)
from .decode import VideoOutput, create_video, decode_video_tiled, save_video
from .residency import BlockResidency
from .scheduler import (
    BetaScheduler,
    beta_sigma_schedule,
    euler_steps,
    make_initial_noise,
    resume_euler,
    save_latent_artifact,
)
from .tensor_io import load_tensor_bundle, save_tensor_bundle
from .transformer import (
    AUDIO_COND_TIMESTEP,
    VISUAL_COND_TIMESTEP,
    KeyframeConditioning,
    ReferenceBlock,
    ReferenceConditioning,
)
from .workflows import H3WorkflowSpec, get_workflow


# The ref2va geometry, mirroring the MiniMaxH3ReferenceToVideo node: canvases
# snap to 32 pixels, reference videos adapt onto a 768-short-edge canvas with
# a 768*1344 area cap, and reference images scale down (never up) either to
# the generation's pixel area ("match") or to a 2048 short edge ("max").
CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_REFERENCE_PIXELS = BASE_SHORT_EDGE * 1344
REF_IMAGE_SHORT_EDGE = 2048


def adapt_canvas(width: int, height: int) -> tuple[int, int]:
    """The reference clip's canvas: 768 short edge, 768*1344 area cap, 32-multiples."""
    ratio = width / height
    if ratio >= 1.0:
        nominal_w, nominal_h = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
    else:
        nominal_w, nominal_h = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
    if nominal_w * nominal_h > MAX_REFERENCE_PIXELS:
        scale = math.sqrt(MAX_REFERENCE_PIXELS / (nominal_w * nominal_h))
        nominal_w, nominal_h = nominal_w * scale, nominal_h * scale
    return (
        max(CANVAS_MULTIPLE, round(nominal_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
        max(CANVAS_MULTIPLE, round(nominal_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
    )


def _resize_frames(frames: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Lanczos-stretch a ``[T, H, W, 3]`` clip to ``(width, height)`` (no crop).

    Same arithmetic as the node's ``_resize(frames, cw, ch, "disabled")``.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Reference frames must be [T, H, W, 3] pixels in [0, 1]")
    samples = frames.permute(0, 3, 1, 2)  # [T, 3, H, W]
    return _lanczos_resize(samples, width, height).permute(0, 2, 3, 1)


def _reference_audio(audio: Any, sample_rate: int | None = None) -> tuple[torch.Tensor, int]:
    """Normalize a reference audio input to a ``[1, 2, L]`` waveform + its rate.

    Accepts ComfyUI's audio dict (``{"waveform": [B, C, L], "sample_rate": int}``)
    or a raw ``[C, L]`` / ``[B, C, L]`` tensor with an explicit rate.
    """
    if isinstance(audio, dict):
        waveform = audio["waveform"]
        rate = int(audio.get("sample_rate", sample_rate or H3_AUDIO_SAMPLE_RATE))
    else:
        waveform = audio
        rate = int(sample_rate or H3_AUDIO_SAMPLE_RATE)
    if not isinstance(waveform, torch.Tensor) or waveform.ndim < 2:
        raise ValueError("Reference audio must carry a [C, L] or [B, C, L] waveform")
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[-2] == 1:  # a mono file is duplicated to stereo
        waveform = waveform.repeat(1, 2, 1)
    return waveform[:1].to(torch.float32), rate


@dataclass
class ResolvedKeyframe:
    """A request's keyframe, on the canvas: geometry, anchor and (later) latent."""

    anchor: str
    resolved_frame_index: int
    image: torch.Tensor  # [height, width, 3] in [0, 1], on host memory
    latent: torch.Tensor | None = None  # [1, 24, 1, height/16, width/16]

    def to_payload(self) -> dict[str, Any]:
        image = self.image.detach().cpu() if isinstance(self.image, torch.Tensor) else None
        return {
            "anchor": self.anchor,
            "resolved_frame_index": int(self.resolved_frame_index),
            "latent": self.latent.detach().cpu() if isinstance(self.latent, torch.Tensor) else None,
            "image": image,
        }


@dataclass
class ResolvedReference:
    """One ref2va reference, in request order.

    ``item`` is the presentation entry the Qwen conditioner sees (an image's
    pixels, a video's 2 fps frame copies + timestamps, or an audio label);
    ``block`` is the DiT payload block its VAE latents pack into (``None``
    when the matching VAE is absent — text-only reference conditioning).
    ``geometry`` records the node's sizing arithmetic for inspection.
    """

    kind: str  # "image" | "video" | "audio"
    item: dict[str, Any]
    block: ReferenceBlock | None = None
    geometry: dict[str, Any] = field(default_factory=dict)

    @property
    def type_name(self) -> str:
        return self.kind

    def describe(self) -> dict[str, Any]:
        """A JSON-friendly summary of the reference (for status / reports)."""
        return {
            "kind": self.kind,
            "block": None if self.block is None else self.block.kind,
            "geometry": self.geometry,
        }


def _lanczos_resize(samples: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Resize `[B, 3, H, W]` pixels in [0, 1] like ComfyUI's ``lanczos``:

    the uint8 round-trip and PIL's LANCZOS filter, so keyframe pixels land on
    the same grid the node puts them on.
    """
    from PIL import Image

    images = []
    for image in samples:
        array = np.clip(255.0 * image.detach().cpu().numpy(), 0, 255).astype(np.uint8)
        images.append(Image.fromarray(array.transpose(1, 2, 0), mode="RGB"))
    resized = [
        np.asarray(image.resize((width, height), resample=Image.Resampling.LANCZOS)).astype(np.float32) / 255.0
        for image in images
    ]
    return torch.from_numpy(np.stack(resized)).movedim(-1, 1).to(samples.device, samples.dtype)


def prepare_keyframe_image(
    image: torch.Tensor,
    width: int,
    height: int,
    crop: str,
) -> torch.Tensor:
    """Put one keyframe on the canvas, the way the MiniMaxH3ImageToVideo node does.

    ``crop="disabled"`` stretches (the first keyframe is the geometry anchor);
    ``crop="center"`` crops to the canvas aspect ratio first and resizes after
    (the follower is cover-cropped). ``common_upscale``-compatible arithmetic.
    """
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("A keyframe must be an [H, W, 3] image in [0, 1]")
    samples = image.permute(2, 0, 1).unsqueeze(0)
    if crop == "center":
        old_width, old_height = samples.shape[-1], samples.shape[-2]
        old_aspect, new_aspect = old_width / old_height, width / height
        x = y = 0
        if old_aspect > new_aspect:
            x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
        samples = samples.narrow(-2, y, old_height - y * 2).narrow(-1, x, old_width - x * 2)
    resized = _lanczos_resize(samples, width, height)
    return resized[0].permute(1, 2, 0).contiguous()


@dataclass
class Conditioning:
    """The Qwen hidden state a denoising run consumes, with an explicit save boundary."""

    prompt: str
    embeddings: torch.Tensor
    token_tags: torch.Tensor | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "embeddings": self.embeddings,
            "token_tags": self.token_tags,
            "payload": self.payload,
            "metadata": self.metadata,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "Conditioning":
        if "prompt" not in payload or "embeddings" not in payload:
            raise ValueError("Not a MiniMax-H3 conditioning payload")
        return cls(
            prompt=payload["prompt"],
            embeddings=payload["embeddings"],
            token_tags=payload.get("token_tags"),
            payload=payload.get("payload", {}),
            metadata=payload.get("metadata", {}),
        )

    def save(self, path: str | Path) -> Path:
        return save_tensor_bundle(path, {"conditioning": self.to_payload()})

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "Conditioning":
        return cls.from_payload(load_tensor_bundle(path, map_location)["conditioning"])


class H3Pipeline:
    """Stage-oriented, imperative interface over the four H3 components."""

    def __init__(
        self,
        components: dict[str, Any] | None = None,
        *,
        config: H3RunConfig | None = None,
        model_root: str | Path = DEFAULT_MODEL_ROOT,
        device: str | torch.device = "cuda",
        components_manager: ComponentsManager | None = None,
        resident_blocks: int = 1,
        prefetch: bool = True,
        output_dir: str | Path = "output",
        workflow: str = "t2va",
    ) -> None:
        self.config = config or H3RunConfig()
        if self.config.width % 32 or self.config.height % 32:
            raise ValueError("width and height must be multiples of 32")
        self.device = torch.device(device)
        self.model_root = Path(model_root)
        self.resident_blocks = resident_blocks
        self.prefetch = prefetch
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # The workflow selects the conditioning only: the same components, the
        # same checkpoint, the same denoise loop — see `workflows.py`.
        self.workflow: H3WorkflowSpec = get_workflow(workflow)

        if components is None:
            from .loaders import build_components

            components, manager = build_components(
                model_root=self.model_root,
                device=self.device,
                components_manager=components_manager,
                steps=self.config.steps,
                video_shift=self.config.video_shift,
                audio_shift=self.config.audio_shift,
                video_tile_size=self.config.video_tile_size,
                video_tile_overlap=self.config.video_tile_overlap,
            )
        else:
            manager = components_manager or ComponentsManager()
            for name, component in components.items():
                manager.add(name, component, collection="minimax_h3")
        self.components = components
        self.manager = manager
        self.residency: BlockResidency | None = None

    # -- component access / stage lifecycle ---------------------------------

    def component(self, name: str) -> Any:
        """Resolve a registered component by name through ComponentsManager."""
        return self.manager.get_one(name=name, collection="minimax_h3")

    @contextmanager
    def stage(self, *names: str) -> Iterator[tuple[Any, ...]]:
        """Place the named components on the execution device for one stage."""
        loaded = []
        try:
            for name in names:
                component = self.component(name)
                loader = getattr(component, "load", None)
                if callable(loader):
                    loader(self.device)
                elif hasattr(component, "to"):
                    component.to(self.device)
                loaded.append(component)
            yield tuple(loaded)
        finally:
            for component in reversed(loaded):
                unloader = getattr(component, "unload", None)
                if callable(unloader):
                    unloader()
                elif hasattr(component, "to"):
                    component.to("cpu")

    # -- stage 1: keyframes + conditioning ------------------------------------

    def resolve_keyframes(self, first_frame=None, last_frame=None) -> tuple[ResolvedKeyframe, ...]:
        """Pair the request's images with their anchors and put them on the canvas.

        The canvas is the run config's: the first keyframe is stretched onto
        it (``crop="disabled"``), the follower is cover-cropped
        (``crop="center"``) — the MiniMaxH3ImageToVideo node's rules, using
        only the first image of each input.
        """
        pairs = self.workflow.resolve_anchors(first_frame, last_frame)
        frame_count = self.config.frame_count
        keyframes: list[ResolvedKeyframe] = []
        for anchor, image in pairs:
            if image.ndim == 4:
                image = image[0]  # only the first image of each input batch
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError("A keyframe must be [H, W, 3] pixels in [0, 1]")
            image = image.detach().cpu()
            crop = "disabled" if anchor == "first" else "center"
            keyframes.append(
                ResolvedKeyframe(
                    anchor=anchor,
                    resolved_frame_index=self.workflow.resolved_frame_index(anchor, frame_count),
                    image=prepare_keyframe_image(image, self.config.width, self.config.height, crop),
                )
            )
        return tuple(keyframes)

    @torch.inference_mode()
    def encode_keyframes(self, first_frame=None, last_frame=None) -> tuple[ResolvedKeyframe, ...]:
        """Resolve the request's keyframes onto the canvas and encode each one.

        The video VAE encoder produces the condition latent — the same
        normalization the decoder inverts — which the denoise payload pins in
        front of the generated rows.
        """
        keyframes = self.resolve_keyframes(first_frame, last_frame)
        if not keyframes:
            return ()
        with self.stage("video_vae") as (video_vae,):
            encode = getattr(video_vae, "encode", None)
            if not callable(encode):
                raise RuntimeError("The registered video VAE cannot encode keyframes")
            for keyframe in keyframes:
                keyframe.latent = encode(keyframe.image.to(self.device)).cpu()
        return keyframes

    @torch.inference_mode()
    def _encode_ref_audio(self, audio_vae, audio: Any) -> tuple[torch.Tensor, int]:
        """Resample a reference soundtrack to the audio VAE's rate and encode it.

        Returns ``(latent [1, 32, 2, T], T)``; mirrors the node's
        ``_encode_ref_audio`` (``comfy.audio.resample`` + ``vae.encode``).
        """
        waveform, rate = _reference_audio(audio)
        vae_rate = int(getattr(audio_vae, "sample_rate", H3_AUDIO_SAMPLE_RATE))
        if rate != vae_rate:
            from .audio_vae import resample_waveform

            waveform = resample_waveform(waveform, rate, vae_rate)
        latent = audio_vae.encode(waveform.to(self.device))
        return latent.cpu(), int(latent.shape[-1])

    def _reference_vae(self, name: str):
        """The registered VAE, or None when a request is text-only references."""
        try:
            component = self.component(name)
        except Exception:  # pragma: no cover - unregistered component
            return None
        return component if callable(getattr(component, "encode", None)) else None

    @torch.inference_mode()
    def encode_references(
        self,
        ref_images: Sequence[torch.Tensor] | None = None,
        ref_videos: Sequence[torch.Tensor] | None = None,
        ref_video_audios: Sequence[Any] | None = None,
        ref_audios: Sequence[Any] | None = None,
        ref_image_size: str = "match",
    ) -> tuple[ResolvedReference, ...]:
        """Resolve the request's references onto their canvases and encode them.

        Follows ``MiniMaxH3ReferenceToVideo.execute`` exactly: images in slot
        order (sized ``"match"`` to the generation's pixel area or ``"max"`` to
        a 2048 short edge, aspect-preserving and down-only), then videos on
        their ``adapt_canvas`` (a soundtrack's ``<Audio j>`` label emitted
        before its ``<Video k>``), then standalone audio. Only the first image
        of each input is used. With the video VAE / audio VAE registered, each
        reference also becomes a DiT payload block; without them the
        presentation alone conditions the run.
        """
        if ref_image_size not in ("match", "max"):
            raise ValueError("ref_image_size must be 'match' or 'max'")
        width, height = self.config.width, self.config.height
        frame_count = self.config.frame_count
        video_vae = self._reference_vae("video_vae")
        audio_vae = self._reference_vae("audio_vae")
        references: list[ResolvedReference] = []
        # Both VAEs stage at once (the encoder weights are small; the stage
        # releases them afterwards, like every other pipeline stage).
        vae_names = [
            name
            for name, vae in (("video_vae", video_vae), ("audio_vae", audio_vae))
            if vae is not None
        ]
        with self.stage(*vae_names):

            for image in ref_images or ():
                if image is None:
                    continue
                if image.ndim == 4:
                    image = image[0]  # only the first image of each input batch
                if image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError("A reference image must be [H, W, 3] pixels in [0, 1]")
                image = image.detach().cpu()
                image_height, image_width = image.shape[0], image.shape[1]
                if ref_image_size == "match":
                    scale = min(1.0, math.sqrt((width * height) / (image_width * image_height)))
                else:
                    scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(image_width, image_height))
                target_w = max(CANVAS_MULTIPLE, round(image_width * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                target_h = max(CANVAS_MULTIPLE, round(image_height * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                resized = _resize_frames(image.unsqueeze(0), target_w, target_h)[0]
                block = None
                if video_vae is not None:
                    latent = video_vae.encode(resized.to(self.device))
                    block = ReferenceBlock(kind="image", latent=latent.cpu())
                references.append(
                    ResolvedReference(
                        kind="image",
                        item={"type": "image", "data": resized},
                        block=block,
                        geometry={"size": (target_w, target_h), "ref_image_size": ref_image_size},
                    )
                )

            soundtracks = list(ref_video_audios or [])
            for index, frames in enumerate(ref_videos or ()):
                if frames is None:
                    continue
                if frames.ndim != 4 or frames.shape[-1] != 3:
                    raise ValueError("A reference video must be [T, H, W, 3] frames in [0, 1]")
                frames = frames.detach().cpu()
                soundtrack = soundtracks[index] if index < len(soundtracks) else None
                source_height, source_width = frames.shape[1], frames.shape[2]
                canvas_w, canvas_h = adapt_canvas(source_width, source_height)
                if source_width * source_height < canvas_w * canvas_h:
                    # a small clip keeps its own (32-multiple) size
                    canvas_w = max(CANVAS_MULTIPLE, round(source_width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                    canvas_h = max(CANVAS_MULTIPLE, round(source_height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                resized = _resize_frames(frames, canvas_w, canvas_h)
                if resized.shape[0] > frame_count:
                    resized = resized[:frame_count]
                count = resized.shape[0]
                if count < 5:
                    raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
                while count % 17 != 5:
                    count -= 1
                resized = resized[:count]
                audio_latent = None
                if soundtrack is not None:
                    # the soundtrack gets its own <Audio j> label, before <Video k>
                    references.append(ResolvedReference(kind="audio", item={"type": "audio"}))
                    if audio_vae is not None:
                        audio_latent, _ = self._encode_ref_audio(audio_vae, soundtrack)
                # Qwen sees the video at 2 fps with timestamps
                sample_idx = list(range(0, resized.shape[0], H3_FPS // 2))
                qwen_frames = resized[sample_idx]
                block = None
                if video_vae is not None:
                    latent = video_vae.encode(resized.to(self.device))
                    kind = "video_audio" if audio_latent is not None else "video"
                    block = ReferenceBlock(
                        kind=kind, latent=latent.cpu(), audio_latent=audio_latent
                    )
                references.append(
                    ResolvedReference(
                        kind="video",
                        item={
                            "type": "video",
                            "data": qwen_frames,
                            "timestamps": [i / 2.0 for i in range(len(sample_idx))],
                        },
                        block=block,
                        geometry={
                            "canvas": (canvas_w, canvas_h),
                            "frames": int(resized.shape[0]),
                            "qwen_frames": len(sample_idx),
                            "soundtrack": soundtrack is not None,
                        },
                    )
                )

            for audio in ref_audios or ():
                if audio is None:
                    continue
                audio_latent = None
                if audio_vae is not None:
                    audio_latent, ref_audio_t = self._encode_ref_audio(audio_vae, audio)
                    block: ReferenceBlock | None = ReferenceBlock(kind="audio", audio_latent=audio_latent)
                else:
                    ref_audio_t, block = 0, None
                references.append(
                    ResolvedReference(
                        kind="audio",
                        item={"type": "audio"},
                        block=block,
                        geometry={"ref_audio_t": ref_audio_t},
                    )
                )
        return tuple(references)

    @torch.inference_mode()
    def encode_conditioning(
        self,
        prompt: str | None = None,
        *,
        keyframes: Sequence[ResolvedKeyframe] | None = None,
        refs: Sequence[ResolvedReference] | None = None,
        save_to: str | Path | None = None,
    ) -> Conditioning:
        """Run the text encoder and detach its hidden state to host memory.

        With `keyframes` (fl2va) the prompt presentation carries the Qwen3-VL
        vision blocks of each keyframe ahead of the prompt verbatim, and the
        returned conditioning carries the per-row modality tags, the condition
        latents and the anchor indices for the denoise payload. With `refs`
        (ref2va) the presentation is the ordered reference mix — images, videos
        (each soundtrack's label right before its video) then standalone audio
        — followed by the prompt verbatim, and the conditioning carries the
        reference blocks' latents and geometry for the packed layout.
        """
        prompt = prompt if prompt is not None else self.config.prompt
        images = [keyframe.image for keyframe in keyframes] if keyframes else None
        ref_items = [reference.item for reference in refs] if refs else None
        with self.stage("text_encoder") as (encoder,):
            if ref_items:
                encoded = encoder.encode(prompt, ref_items=ref_items)
            elif images:
                encoded = encoder.encode(prompt, images=images)
            else:
                encoded = encoder.encode(prompt)
        embeddings = encoded["embeddings"]
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3:
            raise ValueError("The text encoder must return [1, tokens, width] embeddings")
        payload = {
            key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in encoded.items()
            if key not in {"embeddings", "token_tags"}
        }
        token_tags = encoded.get("token_tags")
        if keyframes:
            for keyframe in keyframes:
                if not isinstance(keyframe.latent, torch.Tensor):
                    raise ValueError(
                        f"The {keyframe.anchor} keyframe has no latent; run encode_keyframes first"
                    )
            payload["keyframes"] = {
                "latents": [keyframe.latent.detach().cpu() for keyframe in keyframes],
                "resolved_frame_indices": [keyframe.resolved_frame_index for keyframe in keyframes],
                "anchors": [keyframe.anchor for keyframe in keyframes],
                "visual_cond_noise_aug": VISUAL_COND_TIMESTEP,
                "seed": self.config.seed,
            }
            # The canvas-sized keyframes ride the boundary too, so a later
            # stage (or a resumed run) can rebuild the presentation from it.
            payload["keyframe_images"] = [keyframe.image.detach().cpu() for keyframe in keyframes]
        if refs:
            # The reference blocks (their latents and noise-augmentation
            # levels) ride the .npz boundary, so a ref2va run can resume
            # without re-encoding the references.
            conditioning_refs = ReferenceConditioning(
                blocks=[reference.block for reference in refs if reference.block is not None],
                token_tags=token_tags.detach().cpu() if isinstance(token_tags, torch.Tensor) else None,
                visual_cond_noise_aug=VISUAL_COND_TIMESTEP,
                audio_cond_noise_aug=AUDIO_COND_TIMESTEP,
                seed=self.config.seed,
            )
            payload["refs"] = conditioning_refs.to_payload()
            payload["reference_summary"] = [reference.describe() for reference in refs]
        conditioning = Conditioning(
            prompt=prompt,
            embeddings=embeddings.detach().cpu(),
            token_tags=token_tags.detach().cpu() if isinstance(token_tags, torch.Tensor) else None,
            payload=payload,
            metadata={
                "width": self.config.width,
                "height": self.config.height,
                "length": self.config.frame_count,
                "workflow": self.workflow.name,
            },
        )
        if save_to:
            conditioning.save(save_to)
        return conditioning

    # -- stage 2: denoising --------------------------------------------------

    @torch.inference_mode()
    def denoise(
        self,
        conditioning: Conditioning | dict[str, Any],
        *,
        steps: int | None = None,
        seed: int | None = None,
        keyframes: Sequence[ResolvedKeyframe] | None = None,
        refs: Sequence[ResolvedReference] | None = None,
        checkpoint_dir: str | Path | None = None,
        artifact_dir: str | Path | None = None,
        on_step=None,
        resume_from: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run the joint video/audio Euler loop, checkpointing every boundary.

        With `keyframes` (fl2va) their condition latents, per-token text tags
        and noise-augmentation level ride in the packed sequence right after
        the text span, pinned at their own timestep: the sampler's latents stay
        pure generated rows, so the anchors survive every step untouched. With
        `refs` (ref2va) the reference blocks pack between the text span and the
        targets, advance the target timeline, and are rebuilt from their
        payload latents every step, pinned at their own timesteps as well.
        """
        steps = self.config.steps if steps is None else steps
        seed = self.config.seed if seed is None else seed
        transformer = self.component("transformer")
        # The registered schedulers are the imperative objects callers can save
        # and inspect; the pipeline derives the exact grid for this step count.

        if resume_from is not None:
            return self._resume(
                transformer,
                resume_from,
                checkpoint_dir=checkpoint_dir,
                artifact_dir=artifact_dir,
                on_step=on_step,
            )

        embeddings = (
            conditioning.embeddings if isinstance(conditioning, Conditioning) else conditioning["embeddings"]
        )
        keyframe_payload = self._keyframe_conditioning(conditioning, keyframes, seed)
        reference_payload = self._reference_conditioning(conditioning, refs, seed)
        residency = None
        try:
            transformer.load(self.device)
            prepared = transformer.prepare_conditioning(embeddings.to(self.device))
            residency = BlockResidency(
                transformer.blocks,
                device=self.device,
                resident_blocks=self.resident_blocks,
            )

            def model_fn(video, audio, sigma, _cond):
                return transformer.denoise(
                    video, audio, sigma, prepared, residency,
                    prefetch=self.prefetch, keyframes=keyframe_payload, refs=reference_payload,
                )

            sigmas = beta_sigma_schedule(steps, self.config.video_shift)
            shapes = self.config.latent_shape
            noise, generator = make_initial_noise(shapes, seed, self.device)
            video_latent = noise["video"] * sigmas[0].to(self.device)
            audio_latent = noise["audio"] * sigmas[0].to(self.device)
            if artifact_dir:
                save_latent_artifact(artifact_dir, "initial-noise", video_latent, audio_latent)
                save_latent_artifact(artifact_dir, "initial-latents", video_latent, audio_latent)

            states = list(
                euler_steps(
                    video_latent,
                    audio_latent,
                    sigmas,
                    model_fn,
                    conditioning,
                    checkpoint_dir=checkpoint_dir,
                    generator=generator,
                    model_identity=transformer.checkpoint_report(),
                    flow_shifts={
                        "video": self.config.video_shift,
                        "audio": self.config.audio_shift,
                    },
                    generation=self.config.to_dict(),
                    on_step=on_step,
                )
            )
            if not states:
                raise RuntimeError("The denoising loop returned no completed steps")
            final = dict(states[-1])
            final["audio_latent"] = final["audio_latent"] / transformer.audio_scale
            if artifact_dir:
                save_latent_artifact(
                    artifact_dir, "final-latents", final["video_latent"], final["audio_latent"]
                )
            return {
                "video_latent": final["video_latent"],
                "audio_latent": final["audio_latent"],
                "states": states,
                "checkpoint_paths": [s.get("checkpoint_path") for s in states],
            }
        finally:
            if residency is not None:
                residency.unload()
            transformer.unload()

    def _keyframe_conditioning(
        self,
        conditioning: Conditioning | dict[str, Any],
        keyframes: Sequence[ResolvedKeyframe] | None,
        seed: int,
    ) -> KeyframeConditioning | None:
        """Build the denoise payload's keyframe conditioning.

        Explicit `keyframes` win; otherwise a saved conditioning payload (the
        .npz boundary, or a resumed checkpoint) carries the condition latents,
        anchors and tags, so a fl2va run can resume without re-encoding.
        """
        if keyframes is not None:
            if not list(keyframes):
                return None
            missing = [k.anchor for k in keyframes if not isinstance(k.latent, torch.Tensor)]
            if missing:
                raise ValueError(
                    f"Keyframe anchors {missing} have no latent; run encode_keyframes first"
                )
            token_tags = self._conditioning_token_tags(conditioning)
            return KeyframeConditioning(
                latents=[k.latent for k in keyframes],
                resolved_frame_indices=[k.resolved_frame_index for k in keyframes],
                token_tags=token_tags,
                visual_cond_noise_aug=VISUAL_COND_TIMESTEP,
                seed=seed,
            )
        if isinstance(conditioning, Conditioning):
            payload = conditioning.payload
            token_tags = conditioning.token_tags
        else:
            payload = conditioning.get("payload", {})
            token_tags = conditioning.get("token_tags")
        saved = payload.get("keyframes") if isinstance(payload, dict) else None
        if not saved or not saved.get("latents"):
            return None
        return KeyframeConditioning.from_payload(saved, token_tags)

    def _reference_conditioning(
        self,
        conditioning: Conditioning | dict[str, Any],
        refs: Sequence[ResolvedReference] | None,
        seed: int,
    ) -> ReferenceConditioning | None:
        """Build the denoise payload's reference conditioning.

        Explicit `refs` win; otherwise a saved conditioning payload (the .npz
        boundary, or a resumed checkpoint) carries the reference blocks, the
        per-token tags and the noise-augmentation levels, so a ref2va run can
        resume without re-encoding the references.
        """
        if refs is not None:
            blocks = [reference.block for reference in refs if reference.block is not None]
            if not blocks:
                # Text-only references: the presentation conditions the run,
                # but no reference rows pack into the layout.
                return None
            token_tags = self._conditioning_token_tags(conditioning)
            return ReferenceConditioning(
                blocks=blocks,
                token_tags=token_tags,
                visual_cond_noise_aug=VISUAL_COND_TIMESTEP,
                audio_cond_noise_aug=AUDIO_COND_TIMESTEP,
                seed=seed,
            )
        if isinstance(conditioning, Conditioning):
            payload = conditioning.payload
            token_tags = conditioning.token_tags
        else:
            payload = conditioning.get("payload", {})
            token_tags = conditioning.get("token_tags")
        saved = payload.get("refs") if isinstance(payload, dict) else None
        if not saved or not saved.get("blocks"):
            return None
        return ReferenceConditioning.from_payload(saved, token_tags)

    @staticmethod
    def _conditioning_token_tags(conditioning: Conditioning | dict[str, Any]) -> torch.Tensor | None:
        if isinstance(conditioning, Conditioning):
            return conditioning.token_tags
        return conditioning.get("token_tags")

    def _resume(
        self,
        transformer,
        checkpoint: str | Path,
        *,
        checkpoint_dir: str | Path | None,
        artifact_dir: str | Path | None,
        on_step=None,
    ) -> dict[str, Any]:
        from .scheduler import load_sampling_checkpoint

        # Place the globals first so the saved latents are restored onto the
        # same device the model will run on (donor runtime does the same).
        transformer.load(self.device)
        resume_device = getattr(transformer, "global_device", None) or self.device
        loaded = load_sampling_checkpoint(checkpoint, resume_device)
        conditioning = Conditioning.from_payload(loaded["conditioning"])
        keyframe_payload = self._keyframe_conditioning(conditioning, None, self.config.seed)
        reference_payload = self._reference_conditioning(conditioning, None, self.config.seed)
        residency = None
        try:
            prepared = transformer.prepare_conditioning(conditioning.embeddings.to(self.device))
            residency = BlockResidency(
                transformer.blocks,
                device=self.device,
                resident_blocks=self.resident_blocks,
            )

            def model_fn(video, audio, sigma, _cond):
                return transformer.denoise(
                    video, audio, sigma, prepared, residency,
                    prefetch=self.prefetch, keyframes=keyframe_payload, refs=reference_payload,
                )

            states = list(
                resume_euler(
                    checkpoint,
                    model_fn,
                    checkpoint_dir=checkpoint_dir,
                    map_location=resume_device,
                    on_step=on_step,
                )
            )
            if not states:
                return {"video_latent": loaded["video_latent"], "audio_latent": loaded["audio_latent"], "states": []}
            final = dict(states[-1])
            final["audio_latent"] = final["audio_latent"] / transformer.audio_scale
            if artifact_dir:
                save_latent_artifact(
                    artifact_dir, "final-latents", final["video_latent"], final["audio_latent"]
                )
            return {
                "video_latent": final["video_latent"],
                "audio_latent": final["audio_latent"],
                "states": states,
            }
        finally:
            if residency is not None:
                residency.unload()
            transformer.unload()

    # -- stage 3: decoding ---------------------------------------------------

    @torch.inference_mode()
    def decode(self, latents: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Decode the final latent pair with the two VAEs, one at a time."""
        video_latent = latents["video_latent"]
        audio_latent = latents["audio_latent"]
        with self.stage("video_vae") as (video_vae,):
            if getattr(video_vae, "handles_tiling", False):
                frames = video_vae(video_latent.to(self.device))
                if not isinstance(frames, torch.Tensor) or frames.ndim != 5:
                    raise ValueError("Video VAE decoder must return [B,C,T,H,W]")
                video = VideoOutput(
                    frames=frames, fps=self.config.fps, color_space=self.config.color_space
                )
            else:
                video = decode_video_tiled(
                    video_latent,
                    video_vae,
                    tile_size=self.config.video_tile_size,
                    overlap=self.config.video_tile_overlap,
                    temporal_size=self.config.temporal_tile_size,
                    temporal_overlap=self.config.temporal_tile_overlap,
                )
                video.fps = self.config.fps
                video.color_space = self.config.color_space
        with self.stage("audio_vae") as (audio_vae,):
            waveform = audio_vae(audio_latent.to(self.device))
            sample_rate = int(getattr(audio_vae, "sample_rate", H3_AUDIO_SAMPLE_RATE))
        return {"video": video, "audio": waveform, "sample_rate": sample_rate}

    # -- stage 4: mux --------------------------------------------------------

    def mux(
        self,
        decoded: dict[str, Any],
        output_path: str | Path | None = None,
    ) -> Path:
        """Write the decoded frames and audio to one MP4 file."""
        path = Path(output_path) if output_path else self.output_dir / "minimax_h3_output.mp4"
        assembled = create_video(decoded["video"], decoded["audio"], sample_rate=decoded["sample_rate"])
        return save_video(assembled, path)

    # -- convenience ---------------------------------------------------------

    def run(
        self,
        prompt: str | None = None,
        *,
        steps: int | None = None,
        seed: int | None = None,
        first_frame: torch.Tensor | None = None,
        last_frame: torch.Tensor | None = None,
        ref_images: Sequence[torch.Tensor] | None = None,
        ref_videos: Sequence[torch.Tensor] | None = None,
        ref_video_audios: Sequence[Any] | None = None,
        ref_audios: Sequence[Any] | None = None,
        ref_image_size: str = "match",
        conditioning_file: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        artifact_dir: str | Path | None = None,
        output_path: str | Path | None = None,
        on_step=None,
    ) -> dict[str, Any]:
        """Encode -> denoise -> decode -> mux in one call (the demo path).

        A `t2va` pipeline takes no frames; an `fl2va` one needs at least one of
        `first_frame` / `last_frame`, and resolves + encodes them before the
        conditioning so the presentation and the condition latents agree. A
        `ref2va` one takes its own arguments (`ref_images`, `ref_videos`,
        `ref_video_audios`, `ref_audios`, `ref_image_size`), resolves + encodes
        them (and rejects keyframes, symmetric with fl2va's error case).
        """
        # Validate the request against the workflow before any stage runs:
        # t2va rejects keyframes, fl2va requires at least one, ref2va rejects
        # keyframes and references on the other two.
        self.workflow.resolve_anchors(first_frame, last_frame)
        if not self.workflow.refs and any(
            request is not None
            for request in (ref_images, ref_videos, ref_video_audios, ref_audios)
        ):
            raise ValueError(
                f"The {self.workflow.name} workflow takes no references; use workflow='ref2va' for "
                "reference conditioning"
            )
        if (conditioning_file and Path(conditioning_file).is_file()
                and first_frame is None and last_frame is None
                and not any(
                    request is not None
                    for request in (ref_images, ref_videos, ref_video_audios, ref_audios)
                )):
            # Only a request without fresh inputs may resume from the saved
            # conditioning: supplying a keyframe (or a different one) means the
            # presentation and the condition latents on disk no longer match.
            conditioning = Conditioning.load(conditioning_file, self.device)
            keyframes = self._keyframes_from_conditioning(conditioning, None, None)
            references = self._refs_from_conditioning(conditioning)
        else:
            if self.workflow.keyframes:
                keyframes = self.encode_keyframes(first_frame, last_frame)
            else:
                keyframes = None
            if self.workflow.refs and any(
                request is not None
                for request in (ref_images, ref_videos, ref_video_audios, ref_audios)
            ):
                references = self.encode_references(
                    ref_images, ref_videos, ref_video_audios, ref_audios, ref_image_size
                )
            else:
                references = None
            conditioning = self.encode_conditioning(
                prompt, keyframes=keyframes, refs=references, save_to=conditioning_file
            )
        latents = self.denoise(
            conditioning,
            steps=steps,
            seed=seed,
            keyframes=keyframes,
            refs=references,
            checkpoint_dir=checkpoint_dir,
            artifact_dir=artifact_dir,
            on_step=on_step,
        )
        decoded = self.decode(latents)
        output = self.mux(decoded, output_path)
        return {
            "conditioning": conditioning,
            "keyframes": keyframes,
            "references": references,
            "latents": latents,
            "decoded": decoded,
            "output_path": output,
        }

    def _refs_from_conditioning(self, conditioning: Conditioning) -> tuple[ResolvedReference, ...] | None:
        """Rebuild the request's references from a saved conditioning payload.

        The presentation is baked into the saved embeddings, so only the DiT
        blocks (their latents and geometry) ride the boundary back.
        """
        payload = conditioning.payload if isinstance(conditioning.payload, dict) else {}
        saved = payload.get("refs")
        if not saved or not saved.get("blocks"):
            return None
        summary = payload.get("reference_summary") or []
        references = []
        blocks = saved["blocks"]
        for index, block in enumerate(blocks):
            geometry = summary[index]["geometry"] if index < len(summary) else {}
            kind = block["kind"]
            resolved_kind = "audio" if kind == "audio" else "image" if kind == "image" else "video"
            references.append(
                ResolvedReference(
                    kind=resolved_kind,
                    item={"type": resolved_kind},
                    block=ReferenceBlock.from_payload(block),
                    geometry=geometry,
                )
            )
        return tuple(references)

    def _keyframes_from_conditioning(self, conditioning: Conditioning, first_frame, last_frame):
        """Rebuild the request's keyframes from a saved conditioning payload.

        Only the geometry and latents ride the .npz boundary; the images are
        re-resolved from the request when given, and otherwise taken from the
        payload if it carries them.
        """
        if first_frame is not None or last_frame is not None:
            return self.resolve_keyframes(first_frame, last_frame)
        saved = conditioning.payload.get("keyframes") if isinstance(conditioning.payload, dict) else None
        if not saved or not saved.get("latents"):
            return None
        keyframes = []
        for anchor, index, latent in zip(
            saved.get("anchors", []),
            saved.get("resolved_frame_indices", []),
            saved.get("latents", []),
        ):
            image = None
            saved_images = conditioning.payload.get("keyframe_images")
            if saved_images and len(saved_images) == len(saved["latents"]):
                image = saved_images[len(keyframes)]
            keyframes.append(
                ResolvedKeyframe(anchor=anchor, resolved_frame_index=index, image=image, latent=latent)
            )
        return tuple(keyframes)

    def status(self) -> dict[str, Any]:
        """Report component placement and the active config (no side effects)."""

        def device_of(component):
            device = getattr(component, "device", None) or getattr(component, "global_device", None)
            return str(device) if device is not None else "n/a"

        return {
            "device": str(self.device),
            "workflow": self.workflow.name,
            "components": {name: device_of(component) for name, component in self.components.items()},
            "resident_blocks": self.residency.status() if self.residency else None,
            "config": self.config.to_dict(),
        }


class H3FL2VAPipeline(H3Pipeline):
    """The fl2va (first/last keyframe) convenience pipeline.

    A thin subclass that only pins the workflow: identical components,
    checkpoint and denoise loop — the keyframe conditioning is what differs
    (see ``workflows.py``).
    """

    def __init__(self, *args, **kwargs) -> None:
        kwargs["workflow"] = "fl2va"
        super().__init__(*args, **kwargs)


class H3ReferenceToVideoPipeline(H3Pipeline):
    """The ref2va (omni-reference) convenience pipeline.

    A thin subclass that only pins the workflow: identical components,
    checkpoint and denoise loop — the reference conditioning is what differs
    (see ``workflows.py``). Its ``run``/``encode_*`` stages take the
    ``ref_images`` / ``ref_videos`` / ``ref_video_audios`` / ``ref_audios``
    arguments (the same mix ``MiniMaxH3ReferenceToVideo`` consumes).
    """

    def __init__(self, *args, **kwargs) -> None:
        kwargs["workflow"] = "ref2va"
        super().__init__(*args, **kwargs)


# The plan's original name for the thin diffusers-style pipeline.
MiniMaxH3ComfyPipeline = H3Pipeline
