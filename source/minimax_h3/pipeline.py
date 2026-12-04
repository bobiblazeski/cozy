"""Imperative MiniMax-H3 pipeline built from standalone components.

The pipeline is a thin demonstration of how the components chain:

    encode_conditioning(prompt)  -> Conditioning  (.npz save/load boundary)
    denoise(conditioning, ...)   -> latents       (per-step .npz checkpoints)
    decode(latents)              -> video + audio
    mux(decoded, path)           -> mp4

Every stage loads only the component(s) it needs onto the accelerator and
releases them afterwards, so the four large components never coexist on an
8 GB GPU. ``ComponentsManager`` is the registry that resolves them by name.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import torch
from diffusers import ComponentsManager

from .config import (
    DEFAULT_MODEL_ROOT,
    H3RunConfig,
    H3_AUDIO_SAMPLE_RATE,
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

    # -- stage 1: conditioning ----------------------------------------------

    @torch.inference_mode()
    def encode_conditioning(
        self,
        prompt: str | None = None,
        *,
        save_to: str | Path | None = None,
    ) -> Conditioning:
        """Run the text encoder and detach its hidden state to host memory."""
        prompt = prompt if prompt is not None else self.config.prompt
        with self.stage("text_encoder") as (encoder,):
            encoded = encoder.encode(prompt)
        embeddings = encoded["embeddings"]
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3:
            raise ValueError("The text encoder must return [1, tokens, width] embeddings")
        conditioning = Conditioning(
            prompt=prompt,
            embeddings=embeddings.detach().cpu(),
            token_tags=encoded.get("token_tags"),
            payload={
                key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for key, value in encoded.items()
                if key not in {"embeddings", "token_tags"}
            },
            metadata={
                "width": self.config.width,
                "height": self.config.height,
                "length": self.config.frame_count,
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
        checkpoint_dir: str | Path | None = None,
        artifact_dir: str | Path | None = None,
        on_step=None,
        resume_from: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run the joint video/audio Euler loop, checkpointing every boundary."""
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
                    video, audio, sigma, prepared, residency, prefetch=self.prefetch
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
                    video, audio, sigma, prepared, residency, prefetch=self.prefetch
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
        conditioning_file: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        artifact_dir: str | Path | None = None,
        output_path: str | Path | None = None,
        on_step=None,
    ) -> dict[str, Any]:
        """Encode -> denoise -> decode -> mux in one call (the demo path)."""
        if conditioning_file and Path(conditioning_file).is_file():
            conditioning = Conditioning.load(conditioning_file, self.device)
        else:
            conditioning = self.encode_conditioning(prompt, save_to=conditioning_file)
        latents = self.denoise(
            conditioning,
            steps=steps,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
            artifact_dir=artifact_dir,
            on_step=on_step,
        )
        decoded = self.decode(latents)
        output = self.mux(decoded, output_path)
        return {
            "conditioning": conditioning,
            "latents": latents,
            "decoded": decoded,
            "output_path": output,
        }

    def status(self) -> dict[str, Any]:
        """Report component placement and the active config (no side effects)."""

        def device_of(component):
            device = getattr(component, "device", None) or getattr(component, "global_device", None)
            return str(device) if device is not None else "n/a"

        return {
            "device": str(self.device),
            "components": {name: device_of(component) for name, component in self.components.items()},
            "resident_blocks": self.residency.status() if self.residency else None,
            "config": self.config.to_dict(),
        }


# The plan's original name for the thin diffusers-style pipeline.
MiniMaxH3ComfyPipeline = H3Pipeline
