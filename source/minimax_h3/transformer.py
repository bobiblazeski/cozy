"""The pruned, W4A8-quantized H3 transformer: packed layout, streaming blocks.

Architecture ported from the donor runtime (`source/native_model.py`) with
diffusers-style structure: one class per module, the checkpoint stays packed,
blocks stream through `BlockResidency`, and the dense global modules (token
refiner, AdaLN-t table, rope buffer, input/output heads) load once.

The model consumes raw Qwen3-VL conditioning and raw latent tensors and does
its own geometry: patchify/pack, the (`t`, `h`, `w`) position grid, per-row
AdaLN modality tags, and the two-sigma video/audio streams.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .block_store import H3BlockStore
from .config import H3Config, H3_SIGMA_SHIFT_AUDIO, H3_SIGMA_SHIFT_VIDEO
from .quantization import W4A8Linear


# Modality tags: the AdaLN modulation table is spent as row = time_row * 3 + tag.
VIDEO_TAG, TEXT_TAG, AUDIO_TAG = 0, 1, 2
SEG_TAG = {
    "text": TEXT_TAG,
    "video": VIDEO_TAG,
    "audio": AUDIO_TAG,
    "cond": VIDEO_TAG,
    "cond_audio": AUDIO_TAG,
    # ref2va: reference image/video rows are pinned video-condition rows and
    # reference (soundtrack / standalone) audio rows are pinned audio ones.
    "ref_img": VIDEO_TAG,
    "ref_audio": AUDIO_TAG,
}

# The video VAE's token clock: 5/3 rescale over a (1, 4, 4, 4, 4) frame pattern.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0

# Condition rows are pinned, not denoised: ComfyUI's VISUAL_COND_TIMESTEP
# holds a keyframe anchor just short of clean (t = 0.999), every step.
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0


def time_shift_sigma(sigma: torch.Tensor, shift_source: float, shift_target: float) -> torch.Tensor:
    """Invert one flow shift and apply another (video schedule -> audio schedule)."""
    base = sigma / (shift_source + sigma * (1.0 - shift_source))
    return shift_target * base / (1.0 + (shift_target - 1.0) * base)


def _pop(state: dict[str, torch.Tensor], key: str) -> torch.Tensor:
    try:
        return state.pop(key)
    except KeyError as exc:
        raise ValueError(f"Checkpoint is missing required tensor {key!r}") from exc


# ---------------------------------------------------------------------------
# Dense modules (checkpoint globals; cast to the activation dtype on call)
# ---------------------------------------------------------------------------


class DenseLinear(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.register_buffer("weight", weight.contiguous(), persistent=False)
        self.register_buffer("bias", bias.contiguous() if bias is not None else None, persistent=False)

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(dtype=inputs.dtype)
        bias = self.bias.to(dtype=inputs.dtype) if self.bias is not None else None
        return F.linear(inputs, weight, bias)


class RMSNorm(nn.Module):
    """RMSNorm in the checkpoint's (x * rsqrt(mean(x^2)+eps) * weight) layout."""

    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.register_buffer("weight", weight.contiguous(), persistent=False)
        self.eps = eps

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(inputs, (inputs.shape[-1],), self.weight.to(inputs.dtype), self.eps)


class DenseAttention(nn.Module):
    """The token refiner's unfused attention (dense qkv, optional fused rope)."""

    def __init__(self, state: dict[str, torch.Tensor], prefix: str, config: H3Config) -> None:
        super().__init__()
        prefix = prefix.rstrip(".")
        self.heads = config.attention_heads
        self.head_dim = config.head_dim
        self.inner_dim = self.heads * self.head_dim
        self.eps = config.norm_eps
        self.qkv_proj = DenseLinear(_pop(state, f"{prefix}.qkv_proj.weight"), None)
        self.out_proj = DenseLinear(_pop(state, f"{prefix}.out_proj.weight"), None)
        self.q_norm = RMSNorm(_pop(state, f"{prefix}.q_norm.weight"), config.norm_eps)
        self.k_norm = RMSNorm(_pop(state, f"{prefix}.k_norm.weight"), config.norm_eps)

    def forward(self, inputs: torch.Tensor, rope: torch.Tensor | None = None) -> torch.Tensor:
        import comfy_kitchen

        sequence = inputs.shape[0]
        q, k, v = self.qkv_proj(inputs).split(self.inner_dim, dim=-1)
        q = q.view(sequence, self.heads, self.head_dim)
        k = k.view(sequence, self.heads, self.head_dim)
        v = v.view(sequence, self.heads, self.head_dim)
        if rope is not None:
            q, k = q.unsqueeze(0), k.unsqueeze(0)
            q, k = comfy_kitchen.rms_rope_split_half_(
                q,
                k,
                rope,
                self.q_norm.weight,
                self.k_norm.weight,
                epsilon=self.eps,
                rot_dim=rope.shape[-3] * 2,
            )
            q, k = q[0], k[0]
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
        attended = comfy_kitchen.int8_attention(q, k, v).squeeze(0).transpose(0, 1)
        return self.out_proj(attended.reshape(sequence, self.inner_dim))


class DenseMLP(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str, config: H3Config) -> None:
        super().__init__()
        prefix = prefix.rstrip(".")
        self.fc1 = DenseLinear(_pop(state, f"{prefix}.fc1.weight"), None)
        self.fc2 = DenseLinear(_pop(state, f"{prefix}.fc2.weight"), None)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc1(inputs).chunk(2, dim=-1)
        return self.fc2(F.silu(gate).mul_(value))


class TokenRefinerBlock(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str, config: H3Config) -> None:
        super().__init__()
        prefix = prefix.rstrip(".")
        self.norm1 = RMSNorm(_pop(state, f"{prefix}.norm1.weight"), config.norm_eps)
        self.attn = DenseAttention(state, f"{prefix}.attn", config)
        self.norm2 = RMSNorm(_pop(state, f"{prefix}.norm2.weight"), config.norm_eps)
        self.mlp = DenseMLP(state, f"{prefix}.mlp", config)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden_states = inputs + self.attn(self.norm1(inputs))
        return hidden_states + self.mlp(self.norm2(hidden_states))


class TokenRefiner(nn.Module):
    """Two dense attention blocks + final norm applied to the projected context."""

    def __init__(self, state: dict[str, torch.Tensor], config: H3Config) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            TokenRefinerBlock(state, f"token_refiner.blocks.{i}", config)
            for i in range(config.token_refiner_layers)
        )
        self.final_norm = RMSNorm(_pop(state, "token_refiner.final_norm.weight"), config.norm_eps)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden_states = inputs
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


# ---------------------------------------------------------------------------
# Quantized transformer blocks (streamed per block)
# ---------------------------------------------------------------------------


class H3Attention(nn.Module):
    """The block's fused-qkv attention: one W4A8 qkv, one W4A8 out, fused rope."""

    def __init__(self, state: dict[str, torch.Tensor], prefix: str, config: H3Config) -> None:
        super().__init__()
        self.heads = config.attention_heads
        self.head_dim = config.head_dim
        self.inner_dim = self.heads * self.head_dim
        self.eps = config.norm_eps
        self.qkv_proj = W4A8Linear.from_state_dict(state, f"{prefix}.qkv_proj", in_features=config.hidden_size)
        self.out_proj = W4A8Linear.from_state_dict(state, f"{prefix}.out_proj", in_features=self.inner_dim)
        self.q_norm = RMSNorm(_pop(state, f"{prefix}.q_norm.weight"), config.norm_eps)
        self.k_norm = RMSNorm(_pop(state, f"{prefix}.k_norm.weight"), config.norm_eps)

    def forward(self, inputs: torch.Tensor, rope: torch.Tensor | None = None) -> torch.Tensor:
        import comfy_kitchen

        sequence = inputs.shape[0]
        q, k, v = self.qkv_proj(inputs).split(self.inner_dim, dim=-1)
        q = q.view(sequence, self.heads, self.head_dim)
        k = k.view(sequence, self.heads, self.head_dim)
        v = v.view(sequence, self.heads, self.head_dim)
        if rope is not None:
            q, k = q.unsqueeze(0), k.unsqueeze(0)
            q, k = comfy_kitchen.rms_rope_split_half_(
                q,
                k,
                rope,
                self.q_norm.weight,
                self.k_norm.weight,
                epsilon=self.eps,
                rot_dim=rope.shape[-3] * 2,
            )
            q, k = q[0], k[0]
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
        attended = comfy_kitchen.int8_attention(q, k, v).squeeze(0).transpose(0, 1)
        return self.out_proj(attended.reshape(sequence, self.inner_dim))


class H3MLP(nn.Module):
    """The block's SwiGLU MLP with fused-gate fc1 (gate rows first in the checkpoint)."""

    def __init__(self, state: dict[str, torch.Tensor], prefix: str, config: H3Config) -> None:
        super().__init__()
        self.fc1 = W4A8Linear.from_state_dict(state, f"{prefix}.fc1", in_features=config.hidden_size)
        self.fc2 = W4A8Linear.from_state_dict(state, f"{prefix}.fc2", in_features=config.ffn_hidden_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc1(inputs).chunk(2, dim=-1)
        activated = F.silu(gate, inplace=True)
        activated.mul_(value)
        return self.fc2(activated)


class H3Block(nn.Module):
    """One streamed transformer block: norm/attn/norm/mlp with per-row AdaLN."""

    def __init__(self, state: dict[str, torch.Tensor], config: H3Config) -> None:
        super().__init__()
        self.norm1 = RMSNorm(_pop(state, "norm1.weight"), config.norm_eps)
        self.norm2 = RMSNorm(_pop(state, "norm2.weight"), config.norm_eps)
        self.attn = H3Attention(state, "attn", config)
        self.mlp = H3MLP(state, "mlp", config)
        self.adaln_proj = DenseLinear(
            _pop(state, "adaln_proj.linear.weight"), state.pop("adaln_proj.linear.bias", None)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        t_emb: torch.Tensor,
        rope: torch.Tensor | None,
        mod_segments: Sequence[tuple[int, int, int]],
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaln_proj(t_emb).view(t_emb.shape[0] * 3, 6, -1).unbind(dim=1)
        )
        normed = self.norm1(hidden_states)
        for start, stop, row in mod_segments:
            normed[start:stop].mul_(1.0 + scale_msa[row].to(normed.dtype)).add_(
                shift_msa[row].to(normed.dtype)
            )
        attn_output = self.attn(normed, rope)
        del normed
        for start, stop, row in mod_segments:
            hidden_states[start:stop].addcmul_(attn_output[start:stop], gate_msa[row].to(hidden_states.dtype))
        del attn_output

        normed = self.norm2(hidden_states)
        for start, stop, row in mod_segments:
            normed[start:stop].mul_(1.0 + scale_mlp[row].to(normed.dtype)).add_(
                shift_mlp[row].to(normed.dtype)
            )
        ff_output = self.mlp(normed)
        del normed
        for start, stop, row in mod_segments:
            hidden_states[start:stop].addcmul_(ff_output[start:stop], gate_mlp[row].to(hidden_states.dtype))
        return hidden_states


class H3BlockSlot(nn.Module):
    """A checkpoint-backed block: tensors materialize on stage, release on evict."""

    def __init__(self, store: H3BlockStore, index: int, config: H3Config) -> None:
        super().__init__()
        self.store = store
        self.index = index
        self.config = config
        self._native: H3Block | None = None

    def load_native_state(self) -> None:
        if self._native is not None:
            return
        state = self.store.block_state(self.index)
        prefix = f"blocks.{self.index}."
        block_state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        if len(block_state) != len(state):
            raise ValueError(f"Block {self.index} contains an unexpected checkpoint key")
        self._native = H3Block(block_state, self.config)
        if block_state:
            raise ValueError(f"Unexpected tensors in H3 block {self.index}: {sorted(block_state)}")

    def release_native_state(self) -> None:
        self._native = None

    def forward(self, *args, **kwargs) -> torch.Tensor:
        if self._native is None:
            raise RuntimeError(f"Block {self.index} is not resident")
        return self._native(*args, **kwargs)

    def get_memory_footprint(self) -> int:
        if self._native is None:
            return 0
        return sum(t.numel() * t.element_size() for t in self._native.parameters()) + sum(
            t.numel() * t.element_size() for t in self._native.buffers() if t is not None
        )


# ---------------------------------------------------------------------------
# Packed layout: position grid, modality segments, rope table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    kind: str
    start: int
    stop: int


@dataclass(frozen=True)
class PackedLayout:
    """The packed sequence for one request, in ComfyUI's order.

    t2va:   ``[text | target audio | target video]``
    fl2va:  ``[text | keyframe cond rows | target audio | target video]``
    ref2va: ``[text | reference blocks (ref_img / ref_audio) | target audio |
    target video]``

    ``img_update`` / ``audio_update`` mark, per video/audio row, whether the
    sampler writes it (generated rows, ``True``) or the row is pinned
    conditioning (keyframe/ref rows, ``False``). Both are ``None`` for the
    plain t2va layout, where every row is generated.
    """

    text_len: int
    latent_t: int
    latent_h: int
    latent_w: int
    audio_t: int
    position_ids: torch.Tensor
    segments: tuple[Segment, ...]
    img_update: torch.Tensor | None = None
    audio_update: torch.Tensor | None = None
    img_pos: torch.Tensor | None = None
    audio_pos: torch.Tensor | None = None

    @property
    def sequence_length(self) -> int:
        return self.position_ids.shape[0]

    @property
    def num_condition_video_rows(self) -> int:
        if self.img_update is None:
            return 0
        return int((~self.img_update).sum())

    def segment(self, kind: str) -> Segment:
        for segment in self.segments:
            if segment.kind == kind:
                return segment
        raise KeyError(f"Packed layout has no {kind!r} segment")


def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    """Axis coordinates centred on the square root of the latent area."""
    ratio = dim / sqrt_area
    count = dim // patch
    return (torch.arange(count, dtype=torch.float64) * (ratio / count) + (1.0 - ratio) / 2.0) * 32.0


def _video_t_grid(count: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [FRAME_RESCALE * FRAME_PER_TOKEN[i % len(FRAME_PER_TOKEN)] for i in range(count)],
        dtype=torch.float64,
    )
    return float(origin) + torch.cat((torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)))


def _video_t_spans(count: int) -> list[float]:
    """The temporal span of each of ``count`` video latent frames."""
    return [FRAME_RESCALE * FRAME_PER_TOKEN[i % len(FRAME_PER_TOKEN)] for i in range(count)]


def _frame_grid(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    area = math.sqrt(height * width)
    h_grid, w_grid = torch.meshgrid(
        _axis_from_sqrt_area(height, 2, area),
        _axis_from_sqrt_area(width, 2, area),
        indexing="ij",
    )
    return torch.stack((h_grid.reshape(-1), w_grid.reshape(-1)), dim=-1), _axis_from_sqrt_area(width, 2, area)


def _audio_grid(cursor: float, count: int, w_low: float, w_high: float) -> torch.Tensor:
    grid = torch.zeros(count * 2, 3, dtype=torch.float64)
    grid[:, 0] = (cursor + torch.arange(count, dtype=torch.float64)).repeat(2)
    grid[:count, 2] = w_low
    grid[count:, 2] = w_high
    return grid


def _video_grid(count: int, frame: torch.Tensor, cursor: float) -> torch.Tensor:
    grid = torch.empty(count, frame.shape[0], 3, dtype=torch.float64)
    grid[:, :, 0] = _video_t_grid(count, cursor)[:, None]
    grid[:, :, 1:] = frame[None]
    return grid.reshape(-1, 3)


def _rope_rotation_table(angles: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    half = angles.shape[-1] // 2
    cos = torch.cos(angles[:, :half])
    sin = torch.sin(angles[:, :half])
    return torch.stack((cos, -sin, sin, cos), dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2).to(dtype)


@dataclass(frozen=True)
class Keyframe:
    """One anchored keyframe: its encoded latent and where it sits on the timeline."""

    latent: torch.Tensor  # [1, C, vt, latent_h, latent_w] normalized video latent
    resolved_frame_index: int  # pixel frame the keyframe anchors at (0 = first)


class KeyframeConditioning:
    """The denoise payload of a keyframe-conditioned (fl2va) request.

    Mirrors the fields ComfyUI carries in ``minimax_payload``: the condition
    latents in packed order, the per-token text tags of the presentation, and
    the noise-augmentation level + generator seed the condition rows are
    pinned at. The sampler's latents stay pure generated rows; the condition
    rows are rebuilt from this payload on every model call.
    """

    def __init__(
        self,
        latents: Sequence[torch.Tensor] | None = None,
        resolved_frame_indices: Sequence[int] | None = None,
        *,
        token_tags: torch.Tensor | None = None,
        visual_cond_noise_aug: float = VISUAL_COND_TIMESTEP,
        seed: int = 0,
    ) -> None:
        latents = list(latents or [])
        indices = list(resolved_frame_indices or [])
        if len(latents) != len(indices):
            raise ValueError("Every keyframe latent needs its resolved frame index")
        self.latents = latents
        self.resolved_frame_indices = indices
        self.token_tags = token_tags
        self.visual_cond_noise_aug = float(visual_cond_noise_aug)
        self.seed = int(seed)

    @property
    def keyframes(self) -> tuple[Keyframe, ...]:
        return tuple(
            Keyframe(latent=latent, resolved_frame_index=int(index))
            for latent, index in zip(self.latents, self.resolved_frame_indices)
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "keyframe_latents": [latent.detach().cpu() for latent in self.latents],
            "resolved_frame_indices": list(self.resolved_frame_indices),
            "visual_cond_noise_aug": self.visual_cond_noise_aug,
            "seed": self.seed,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], token_tags: torch.Tensor | None = None) -> "KeyframeConditioning":
        return cls(
            latents=list(payload.get("keyframe_latents") or []),
            resolved_frame_indices=list(payload.get("resolved_frame_indices") or []),
            token_tags=token_tags,
            visual_cond_noise_aug=float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP)),
            seed=int(payload.get("seed", 0)),
        )


@dataclass(frozen=True)
class ReferenceBlock:
    """One ref2va reference block: its VAE latents and its kind.

    ``kind`` mirrors the node's payload block: ``"image"`` / ``"audio"`` /
    ``"video"`` / ``"video_audio"``. The geometry the layout needs is read off
    the latents — ``latent_h``/``latent_w`` from the video latent's spatial
    shape, ``latent_t`` from its temporal one and ``ref_audio_t`` from the
    audio latent's — so a block is just the encoded references.
    """

    kind: str
    latent: torch.Tensor | None = None  # [1, 24, T, h, w] normalized video latent
    audio_latent: torch.Tensor | None = None  # [1, 32, 2, T] normalized audio latent

    @property
    def latent_t(self) -> int:
        return int(self.latent.shape[2]) if self.latent is not None else 0

    @property
    def latent_h(self) -> int:
        return int(self.latent.shape[3]) if self.latent is not None else 0

    @property
    def latent_w(self) -> int:
        return int(self.latent.shape[4]) if self.latent is not None else 0

    @property
    def ref_audio_t(self) -> int:
        return int(self.audio_latent.shape[-1]) if self.audio_latent is not None else 0

    def t_span(self) -> float:
        """The block's advance of the target timeline (ComfyUI's ``_ref_t_span``)."""
        if self.kind == "image":
            return 1.0
        if self.kind == "audio":
            return float(self.ref_audio_t)
        if self.kind in ("video", "video_audio"):
            return max(float(self.ref_audio_t), float(sum(_video_t_spans(self.latent_t))))
        raise ValueError(f"Unknown reference block kind {self.kind!r}")

    def to_payload(self) -> dict[str, Any]:
        latent = self.latent
        audio_latent = self.audio_latent
        return {
            "kind": self.kind,
            "latent": latent.detach().cpu() if isinstance(latent, torch.Tensor) else None,
            "audio_latent": (
                audio_latent.detach().cpu() if isinstance(audio_latent, torch.Tensor) else None
            ),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ReferenceBlock":
        return cls(
            kind=payload["kind"],
            latent=payload.get("latent"),
            audio_latent=payload.get("audio_latent"),
        )


class ReferenceConditioning:
    """The denoise payload of a ref2va request: the ordered reference blocks.

    Mirrors ComfyUI's ``minimax_refs`` conditioning value plus the payload
    fields it feeds: the blocks in request order (their latents concatenate
    into ``cond_video_latents`` / ``cond_audio_latents``), the presentation's
    per-token tags, and the noise-augmentation levels + seeds the pinned rows
    are rebuilt with every step.
    """

    def __init__(
        self,
        blocks: Sequence[ReferenceBlock] | None = None,
        *,
        token_tags: torch.Tensor | None = None,
        visual_cond_noise_aug: float = VISUAL_COND_TIMESTEP,
        audio_cond_noise_aug: float = AUDIO_COND_TIMESTEP,
        seed: int = 0,
    ) -> None:
        self.blocks = list(blocks or [])
        self.token_tags = token_tags
        self.visual_cond_noise_aug = float(visual_cond_noise_aug)
        self.audio_cond_noise_aug = float(audio_cond_noise_aug)
        self.seed = int(seed)

    @property
    def video_latents(self) -> list[torch.Tensor]:
        return [block.latent for block in self.blocks if block.latent is not None]

    @property
    def audio_latents(self) -> list[torch.Tensor]:
        return [block.audio_latent for block in self.blocks if block.audio_latent is not None]

    def to_payload(self) -> dict[str, Any]:
        return {
            "blocks": [block.to_payload() for block in self.blocks],
            "visual_cond_noise_aug": self.visual_cond_noise_aug,
            "audio_cond_noise_aug": self.audio_cond_noise_aug,
            "seed": self.seed,
        }

    @classmethod
    def from_payload(
        cls, payload: dict[str, Any], token_tags: torch.Tensor | None = None
    ) -> "ReferenceConditioning":
        return cls(
            blocks=[ReferenceBlock.from_payload(block) for block in payload.get("blocks") or []],
            token_tags=token_tags,
            visual_cond_noise_aug=float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP)),
            audio_cond_noise_aug=float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP)),
            seed=int(payload.get("seed", 0)),
        )


def _tag_runs(start: int, stop: int, row_base: int, tags: Sequence[int]) -> list[tuple[int, int, int]]:
    """One AdaLN segment per run of equal modality tags over ``[start, stop)``.

    The text span of a fl2va/ref2va presentation mixes tags (the vision pads
    carry the video modality), so the modulation rows split where the tag
    changes.
    """
    runs: list[tuple[int, int, int]] = []
    run_start = 0
    for index in range(1, stop - start + 1):
        if index == stop - start or tags[index] != tags[run_start]:
            runs.append((start + run_start, start + index, row_base + int(tags[run_start])))
            run_start = index
    return runs


class PackedLayoutBuilder:
    """Materialize the packed sequence layout for one request."""

    def __init__(self, config: H3Config) -> None:
        self.config = config

    def build(
        self,
        *,
        text_len: int,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
        keyframes: Sequence[Keyframe] = (),
        refs: Sequence[ReferenceBlock] = (),
    ) -> PackedLayout:
        if min(text_len, latent_t, latent_h, latent_w, audio_t) < 1:
            raise ValueError("Packed layout needs positive text, video and audio extents")
        if latent_h % 2 or latent_w % 2:
            raise ValueError("H3 video latents must have even height and width")
        frame, w_grid = _frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]

        # t2va: [text | target audio | target video]; fl2va inserts the pinned
        # keyframe condition rows (and their audio, if any) right after text.
        # ref2va packs the reference blocks between text and the targets, and
        # they advance the target-timeline cursor (`cursor` starts at text_len);
        # the target audio and target video always come last, sharing it. With
        # both keyframes and refs (ComfyUI's AddGuide on a ref2va run) the
        # keyframe rows pack first but anchor past the refs' time spans.
        positions: list[torch.Tensor] = [
            torch.stack(
                (
                    torch.arange(text_len, dtype=torch.float64),
                    torch.zeros(text_len, dtype=torch.float64),
                    torch.zeros(text_len, dtype=torch.float64),
                ),
                dim=-1,
            )
        ]
        segments: list[tuple[str, int]] = [("text", text_len)]
        img_pos: list[torch.Tensor] = []
        img_update: list[torch.Tensor] = []
        audio_pos: list[torch.Tensor] = [torch.zeros(0, dtype=torch.long)]
        audio_update: list[torch.Tensor] = [torch.zeros(0, dtype=torch.bool)]
        row = text_len
        # The target timeline starts after every reference block's time span.
        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))
        cursor = float(text_len)
        for block in refs:
            cursor += block.t_span()

        for keyframe in keyframes:
            cond_t = cursor + FRAME_RESCALE * keyframe.resolved_frame_index
            latent = keyframe.latent
            if latent.ndim != 5 or latent.shape[0] != 1:
                raise ValueError("A keyframe latent must have shape [1, C, T, H, W]")
            vt, kh, kw = latent.shape[2:]
            if (kh, kw) != (latent_h, latent_w):
                raise ValueError(
                    f"Keyframe latent is {kh}x{kw}, but the canvas packs {latent_h}x{latent_w}"
                )
            rows = vt * frame_rows
            segments.append(("cond", rows))
            positions.append(_video_grid(vt, frame, cond_t))
            img_pos.append(torch.arange(row, row + rows))
            img_update.append(torch.zeros(rows, dtype=torch.bool))
            row += rows

        # ComfyUI resets the cursor for the packing pass: the keyframes above
        # anchored past the refs' spans, the blocks themselves start at text.
        cursor = float(text_len)
        for block in refs:
            kind = block.kind
            if kind == "image":
                # A still reference sits at the cursor on its own spatial grid.
                r_frame, _ = _frame_grid(block.latent_h, block.latent_w)
                n = r_frame.shape[0]
                g = torch.empty(n, 3, dtype=torch.float64)
                g[:, 0] = cursor
                g[:, 1:] = r_frame
                segments.append(("ref_img", n))
                positions.append(g)
                img_pos.append(torch.arange(row, row + n))
                img_update.append(torch.zeros(n, dtype=torch.bool))
                row += n
                cursor += 1.0
            elif kind == "audio":
                rt = block.ref_audio_t
                if rt > 0:
                    segments.append(("ref_audio", rt * 2))
                    positions.append(_audio_grid(cursor, rt, *target_audio_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2
                cursor += float(rt)
            elif kind in ("video", "video_audio"):
                # The block's audio rows pack immediately before its video
                # rows, both sharing the cursor origin.
                rt, vt = block.ref_audio_t, block.latent_t
                r_frame, r_w_grid = _frame_grid(block.latent_h, block.latent_w)
                if rt > 0:
                    segments.append(("ref_audio", rt * 2))
                    positions.append(_audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2
                n = vt * r_frame.shape[0]
                segments.append(("ref_img", n))
                positions.append(_video_grid(vt, r_frame, cursor))
                img_pos.append(torch.arange(row, row + n))
                img_update.append(torch.zeros(n, dtype=torch.bool))
                row += n
                cursor += max(float(rt), float(sum(_video_t_spans(vt))))
            else:
                raise ValueError(f"Unknown reference block kind {kind!r}")

        audio_rows = audio_t * 2
        segments.append(("audio", audio_rows))
        # The target audio and target video always come last, sharing the
        # final cursor the reference blocks advanced the timeline to.
        positions.append(_audio_grid(cursor, audio_t, float(w_grid[0]), float(w_grid[-1])))
        audio_pos.append(torch.arange(row, row + audio_rows))
        audio_update.append(torch.ones(audio_rows, dtype=torch.bool))
        row += audio_rows

        video_rows = latent_t * frame_rows
        segments.append(("video", video_rows))
        positions.append(_video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + video_rows))
        img_update.append(torch.ones(video_rows, dtype=torch.bool))
        row += video_rows

        absolute: list[Segment] = []
        offset = 0
        for kind, count in segments:
            absolute.append(Segment(kind, offset, offset + count))
            offset += count
        if keyframes or refs:
            return PackedLayout(
                text_len,
                latent_t,
                latent_h,
                latent_w,
                audio_t,
                torch.cat(positions),
                tuple(absolute),
                torch.cat(img_update),
                torch.cat(audio_update),
                torch.cat(img_pos),
                torch.cat(audio_pos),
            )
        return PackedLayout(
            text_len, latent_t, latent_h, latent_w, audio_t, torch.cat(positions), tuple(absolute)
        )


def build_rope_table(
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    dtype: torch.dtype,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Split-half rotary table: 48 base angles per row, duplicated to 96."""
    position = position_ids.to(device=device, dtype=torch.float32)
    per_axis = position.unsqueeze(-1) * inv_freq.to(device=device, dtype=torch.float32).view(1, 1, -1)
    t_freq, h_freq, w_freq = per_axis.unbind(dim=1)
    half = torch.cat((t_freq, h_freq, w_freq), dim=-1)
    angles = torch.cat((half, half), dim=-1)
    return _rope_rotation_table(angles, dtype)


# ---------------------------------------------------------------------------
# Latent packing helpers (donor `model.py` semantics)
# ---------------------------------------------------------------------------


def patchify_video(latent: torch.Tensor, patch_size: tuple[int, int, int] = (1, 2, 2)) -> torch.Tensor:
    """[B,C,T,H,W] -> [B*T*(H/2)*(W/2), C*pt*ph*pw]."""
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    if t_full % pt or h_full % ph or w_full % pw:
        raise ValueError("Video latent dimensions must be divisible by the patch size")
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    return torch.einsum("nctrhpwq->nthwcrpq", x).reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(
    rows: torch.Tensor,
    t: int,
    h: int,
    w: int,
    channels: int = 24,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, channels, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, channels, t * pt, h * ph, w * pw)


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    """Pack [1,32,2,T] in H3 channel-major stereo order."""
    if latent.ndim != 4 or latent.shape[0] != 1 or latent.shape[2] != 2:
        raise ValueError("H3 audio latent must have shape [1,32,2,T]")
    return latent[0].permute(1, 2, 0).reshape(latent.shape[2] * latent.shape[3], latent.shape[1])


def unpack_audio(rows: torch.Tensor, channels: int = 2) -> torch.Tensor:
    if rows.shape[0] % channels:
        raise ValueError("Packed audio row count must be divisible by stereo channel count")
    frames = rows.shape[0] // channels
    return rows.reshape(channels, frames, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def _condition_video_rows(latents, aug: float, seed: int, device: torch.device) -> torch.Tensor | None:
    """Concatenated visual condition rows (patchified, noise-augmented).

    Mirrors ComfyUI's ``_cond_video_rows``: each condition latent is
    patchified on its own and mixed toward its noise-augmentation level with a
    fresh CPU generator restarted from the request seed, so the same seed
    reproduces the same conditioning on any device. The row order is the
    payload's: keyframes first, then references in block order.
    """
    rows = []
    for latent in latents:
        row = patchify_video(latent.to(torch.float32), (1, 2, 2))
        if aug < 1.0:
            generator = torch.Generator("cpu").manual_seed(seed)
            noise = torch.randn(row.shape, generator=generator, dtype=torch.float32)
            row = aug * row + (1.0 - aug) * noise.to(row.device)
        rows.append(row.to(device))
    return torch.cat(rows, dim=0) if rows else None


def _condition_audio_rows(latents, aug: float, seed: int, device: torch.device) -> torch.Tensor | None:
    """Concatenated audio condition rows, the stereo twin of the video path."""
    rows = []
    for latent in latents:
        row = pack_audio(latent.to(torch.float32))
        if aug < 1.0:
            generator = torch.Generator("cpu").manual_seed(seed)
            noise = torch.randn(row.shape, generator=generator, dtype=torch.float32)
            row = aug * row + (1.0 - aug) * noise.to(row.device)
        rows.append(row.to(device))
    return torch.cat(rows, dim=0) if rows else None


# ---------------------------------------------------------------------------
# The transformer component
# ---------------------------------------------------------------------------


class H3Transformer(nn.Module):
    """Pruned H3 transformer: dense globals resident, 50 blocks streamed.

    This is the standalone component the pipeline and `ComponentsManager` see:
    `load_globals(device)` places the dense weights, `denoise` runs one model
    evaluation over a `BlockResidency`, and `unload_globals()` gives the device
    back. The latents and conditioning are explicit arguments, so a caller can
    save/load either side of a step.
    """

    def __init__(
        self,
        store: H3BlockStore,
        config: H3Config | None = None,
        global_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.config = config or H3Config()
        self.checkpoint = store
        state = global_state if global_state is not None else store.global_state()

        self.video_patch_proj = DenseLinear(_pop(state, "video_patch_proj.weight"), _pop(state, "video_patch_proj.bias"))
        self.audio_patch_proj = DenseLinear(_pop(state, "audio_patch_proj.weight"), _pop(state, "audio_patch_proj.bias"))
        self.condition_proj = DenseLinear(_pop(state, "condition_proj.weight"), state.pop("condition_proj.bias", None))
        self.token_refiner = TokenRefiner(state, self.config)
        self.register_buffer("adaln_t_table", _pop(state, "adaln_t_table"), persistent=False)
        self.register_buffer("rope_inv_freq", _pop(state, "rope.inv_freq"), persistent=False)
        self.final_norm = RMSNorm(_pop(state, "final_layer.norm.weight"), self.config.norm_eps)
        self.final_adaln = DenseLinear(
            _pop(state, "final_layer.adaln_proj.linear.weight"),
            _pop(state, "final_layer.adaln_proj.linear.bias"),
        )
        self.video_out = DenseLinear(_pop(state, "final_layer.video_out.weight"), _pop(state, "final_layer.video_out.bias"))
        self.audio_out = DenseLinear(_pop(state, "final_layer.audio_out.weight"), _pop(state, "final_layer.audio_out.bias"))
        if state:
            raise ValueError(f"Unexpected global H3 tensors: {sorted(state)}")

        self.blocks = nn.ModuleList(
            H3BlockSlot(store, index, self.config) for index in range(self.config.num_layers)
        )
        self.layout_builder = PackedLayoutBuilder(self.config)
        self.sigma_shift_video = H3_SIGMA_SHIFT_VIDEO
        self.sigma_shift_audio = H3_SIGMA_SHIFT_AUDIO
        self.global_device = torch.device("cpu")

    @classmethod
    def from_checkpoint(cls, path, config: H3Config | None = None) -> "H3Transformer":
        config = config or H3Config()
        store = H3BlockStore(path)
        if len(store.block_keys) != config.num_layers:
            raise ValueError(
                f"Checkpoint contains {len(store.block_keys)} H3 blocks, expected {config.num_layers}"
            )
        return cls(store, config)

    # -- placement ---------------------------------------------------------

    def load_globals(self, device: str | torch.device) -> None:
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        for module in (
            self.video_patch_proj,
            self.audio_patch_proj,
            self.condition_proj,
            self.final_norm,
            self.final_adaln,
            self.video_out,
            self.audio_out,
        ):
            module.to(target)
        self.adaln_t_table = self.adaln_t_table.to(target)
        self.rope_inv_freq = self.rope_inv_freq.to(target)
        self.global_device = target

    def unload_globals(self) -> None:
        self.load_globals("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @property
    def device(self) -> torch.device:
        """The device holding the dense globals (blocks are streamed separately)."""
        return self.global_device

    def load(self, device: str | torch.device) -> "H3Transformer":
        self.load_globals(device)
        return self

    def unload(self) -> None:
        self.unload_globals()

    def get_memory_footprint(self) -> int:
        total = sum(t.numel() * t.element_size() for t in self.parameters())
        total += sum(t.numel() * t.element_size() for t in self.buffers() if t is not None)
        return total

    # -- conditioning ------------------------------------------------------

    @torch.inference_mode()
    def prepare_conditioning(self, conditioning: torch.Tensor) -> torch.Tensor:
        if conditioning.ndim != 3 or conditioning.shape[0] != 1:
            raise ValueError("H3 conditioning must have shape [1, sequence, features]")
        target_dtype = torch.bfloat16 if conditioning.dtype == torch.float16 else conditioning.dtype
        if conditioning.shape[-1] == self.config.hidden_size:
            return conditioning.to(device=self.global_device, dtype=target_dtype)
        if conditioning.shape[-1] != self.config.text_dim:
            raise ValueError(
                f"Expected {self.config.text_dim}-wide Qwen conditioning, got {conditioning.shape[-1]} features"
            )
        self.token_refiner.to(self.global_device)
        try:
            refined = self.token_refiner(
                self.condition_proj(conditioning[0].to(device=self.global_device, dtype=target_dtype))
            ).unsqueeze(0)
        finally:
            self.token_refiner.to("cpu")
            if self.global_device.type == "cuda":
                torch.cuda.empty_cache()
        return refined

    @property
    def audio_scale(self) -> float:
        return self.sigma_shift_video / self.sigma_shift_audio

    # -- forward -----------------------------------------------------------

    @staticmethod
    def _cond_audio_rows(
        latents: Sequence[torch.Tensor], aug: float, seed: int, device: torch.device
    ) -> torch.Tensor | None:
        """The audio condition rows (see ``_condition_audio_rows``)."""
        return _condition_audio_rows(latents, aug, seed, device)

    @torch.inference_mode()
    def _cond_video_rows(self, keyframes: KeyframeConditioning | None, device: torch.device) -> torch.Tensor | None:
        """The keyframe path's condition rows (see ``_condition_video_rows``)."""
        if keyframes is None or not keyframes.latents:
            return None
        return _condition_video_rows(
            keyframes.latents, keyframes.visual_cond_noise_aug, keyframes.seed, device
        )

    def _embed(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        context: torch.Tensor,
        layout: PackedLayout,
        keyframes: KeyframeConditioning | None = None,
        refs: ReferenceConditioning | None = None,
    ) -> torch.Tensor:
        dtype = context.dtype
        video_rows = patchify_video(video.to(torch.float32), self.config.patch_size)
        # The payload lists concatenate keyframes then refs in block order; the
        # layout's update masks decide which packed rows those latents fill.
        video_latents = list(keyframes.latents) if keyframes is not None else []
        audio_latents: list[torch.Tensor] = []
        if refs is not None:
            video_latents = video_latents + refs.video_latents
            audio_latents = list(refs.audio_latents)
        video_aug = (
            keyframes.visual_cond_noise_aug if keyframes is not None
            else refs.visual_cond_noise_aug if refs is not None else VISUAL_COND_TIMESTEP
        )
        video_seed = keyframes.seed if keyframes is not None else (refs.seed if refs is not None else 0)
        cond_video_rows = (
            _condition_video_rows(video_latents, video_aug, video_seed, video.device)
            if video_latents else None
        )
        if cond_video_rows is not None:
            # The packed video block is [cond rows | generated rows]; the
            # rows-only sampler lives in the generated half of it.
            if layout.img_update is None:
                raise RuntimeError("Conditioning latents need a layout with condition rows")
            img_update = layout.img_update.to(video.device)
            if cond_video_rows.shape[0] != int((~img_update).sum()):
                raise ValueError(
                    f"Keyframe conditioning packs into {cond_video_rows.shape[0]} rows, but the "
                    f"layout reserved {int((~img_update).sum())}"
                )
            all_video_rows = torch.empty(
                img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=video.device
            )
            all_video_rows[~img_update] = cond_video_rows
            all_video_rows[img_update] = video_rows
        else:
            all_video_rows = video_rows
        video_rows = self.video_patch_proj(all_video_rows).to(dtype)
        audio_rows = pack_audio(audio.to(torch.float32))
        if audio_latents:
            # The packed audio block is [cond audio rows | generated rows].
            audio_aug = refs.audio_cond_noise_aug if refs is not None else AUDIO_COND_TIMESTEP
            audio_seed = (refs.seed + 1) if refs is not None else 1
            cond_audio_rows = _condition_audio_rows(audio_latents, audio_aug, audio_seed, video.device)
            if cond_audio_rows is None:  # pragma: no cover - audio_latents is non-empty here
                raise RuntimeError("Reference audio conditioning produced no rows")
            if layout.audio_update is None:
                raise RuntimeError("Reference audio conditioning needs a layout with audio rows")
            audio_update = layout.audio_update.to(video.device)
            if cond_audio_rows.shape[0] != int((~audio_update).sum()):
                raise ValueError(
                    f"Reference audio conditioning packs into {cond_audio_rows.shape[0]} rows, but the "
                    f"layout reserved {int((~audio_update).sum())}"
                )
            all_audio_rows = torch.empty(
                audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=video.device
            )
            all_audio_rows[~audio_update] = cond_audio_rows
            all_audio_rows[audio_update] = audio_rows
            audio_rows = all_audio_rows
        audio_rows = self.audio_patch_proj(audio_rows).to(dtype)
        text = context[0]
        if text.shape[-1] != self.config.hidden_size:
            text = self.token_refiner(self.condition_proj(text))
        hidden = torch.empty(
            layout.sequence_length,
            self.config.hidden_size,
            device=video.device,
            dtype=dtype,
        )
        video_cursor = audio_cursor = 0
        for segment in layout.segments:
            count = segment.stop - segment.start
            if segment.kind == "text":
                hidden[segment.start:segment.stop] = text
            elif segment.kind in ("cond", "ref_img", "video"):
                hidden[segment.start:segment.stop] = video_rows[video_cursor : video_cursor + count]
                video_cursor += count
            else:  # audio / cond_audio / ref_audio
                hidden[segment.start:segment.stop] = audio_rows[audio_cursor : audio_cursor + count]
                audio_cursor += count
        return hidden

    def _time_embedding(self, times: Sequence[float]) -> torch.Tensor:
        table = self.adaln_t_table
        positions = torch.tensor(times, dtype=torch.float32, device=table.device).clamp(0, 1)
        positions = positions * (table.shape[0] - 1)
        low = positions.floor().long().clamp(max=table.shape[0] - 2)
        return torch.lerp(table[low], table[low + 1], (positions - low).unsqueeze(1))

    def _final_layer(
        self,
        hidden: torch.Tensor,
        t_emb: torch.Tensor,
        video_seg: tuple[int, int, int],
        audio_seg: tuple[int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shift, scale = self.final_adaln(t_emb).view(t_emb.shape[0], 2, -1).unbind(dim=1)

        def output(segment: tuple[int, int, int], head: DenseLinear) -> torch.Tensor:
            start, stop, row = segment
            value = self.final_norm(hidden[start:stop])
            value = (value * (1.0 + scale[row].to(value.dtype)) + shift[row].to(value.dtype)).float()
            return head(value)

        return output(video_seg, self.video_out), output(audio_seg, self.audio_out)

    @torch.inference_mode()
    def denoise(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        sigma: float | torch.Tensor,
        conditioning: torch.Tensor,
        residency,
        *,
        prefetch: bool = True,
        keyframes: KeyframeConditioning | None = None,
        refs: ReferenceConditioning | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One model evaluation at `sigma`; returns `(video_velocity, audio_velocity)`.

        With `keyframes` (fl2va) the packed sequence grows the pinned condition
        rows right after the text span; with `refs` (ref2va) it grows the
        reference blocks between text and the targets, and the target timeline
        moves past their time spans. In both cases the stream timesteps gain
        the condition rows' own pinned levels; the sampler's latents stay pure
        generated rows, so the returned velocities slice straight off the
        target segments.
        """
        if self.global_device != video.device:
            raise RuntimeError(
                f"H3 global weights are on {self.global_device}, but latents are on {video.device}"
            )
        if video.shape[0] != 1 or audio.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        if video.shape[2] % self.config.patch_size[0] or video.shape[3] % 2 or video.shape[4] % 2:
            raise ValueError("Video latent dimensions must align to the H3 patch size")
        latent_t, latent_h, latent_w = video.shape[2:]
        audio_t = audio.shape[-1]
        text_len = conditioning.shape[1]
        layout = self.layout_builder.build(
            text_len=text_len,
            latent_t=latent_t,
            latent_h=latent_h,
            latent_w=latent_w,
            audio_t=audio_t,
            keyframes=keyframes.keyframes if keyframes is not None else (),
            refs=refs.blocks if refs is not None else (),
        )
        video_sigma = torch.as_tensor(float(sigma), dtype=torch.float32, device=video.device)
        audio_sigma = time_shift_sigma(video_sigma, self.sigma_shift_video, self.sigma_shift_audio)
        # ComfyUI carries the audio latent scaled onto the video schedule
        # (ModelSamplingAV): the model divides it back, so it only ever sees the
        # audio stream's own latent and velocity.
        audio_carry = audio_sigma / video_sigma.clamp(min=1e-6)
        audio_for_model = audio * audio_carry.to(audio.dtype)
        video_t = float(1.0 - video_sigma)
        audio_timestep = float(1.0 - audio_sigma)
        # Distinct timesteps are known analytically: text follows video, the
        # audio stream runs its own shifted schedule, and the condition rows
        # (keyframes and references alike) stay pinned at their own
        # noise-augmentation level (ComfyUI's 0.999 / 1.0).
        if keyframes is not None:
            visual_aug, audio_aug = keyframes.visual_cond_noise_aug, AUDIO_COND_TIMESTEP
        elif refs is not None:
            visual_aug, audio_aug = refs.visual_cond_noise_aug, refs.audio_cond_noise_aug
        else:
            visual_aug, audio_aug = VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP
        kind_time = {
            "text": video_t,
            "video": video_t,
            "audio": audio_timestep,
            "cond": max(video_t, visual_aug),
            "cond_audio": max(audio_timestep, audio_aug),
            "ref_img": max(video_t, visual_aug),
            "ref_audio": max(audio_timestep, audio_aug),
        }
        times = sorted({video_t, audio_timestep} | {kind_time[segment.kind] for segment in layout.segments})
        time_rows = {value: index for index, value in enumerate(times)}
        # The presentation's per-token tags ride on the conditioning payload;
        # the text span then splits into tag runs (ComfyUI's _tag_runs).
        if keyframes is not None:
            token_tags = keyframes.token_tags
        elif refs is not None:
            token_tags = refs.token_tags
        else:
            token_tags = None
        mod_segments: list[tuple[int, int, int]] = []
        for segment in layout.segments:
            row_base = time_rows[kind_time[segment.kind]] * 3
            if segment.kind == "text" and token_tags is not None:
                mod_segments.extend(
                    _tag_runs(segment.start, segment.stop, row_base, token_tags.tolist())
                )
            else:
                mod_segments.append((segment.start, segment.stop, row_base + SEG_TAG[segment.kind]))

        hidden = self._embed(video, audio_for_model, conditioning, layout, keyframes, refs)
        t_emb = self._time_embedding(times)
        rope = build_rope_table(layout.position_ids, self.rope_inv_freq, hidden.dtype, video.device)
        for index in range(len(self.blocks)):
            with residency.use(index) as block:
                if prefetch and index + 1 < len(self.blocks):
                    residency.prefetch(index + 1)
                hidden = block(hidden, t_emb, rope, mod_segments)

        audio_segment = layout.segment("audio")
        video_segment = layout.segment("video")
        audio_seg = (audio_segment.start, audio_segment.stop, time_rows[audio_timestep])
        video_seg = (video_segment.start, video_segment.stop, time_rows[video_t])
        video_rows, audio_rows = self._final_layer(hidden, t_emb, video_seg, audio_seg)
        video_out = unpatchify_video(
            video_rows,
            latent_t,
            latent_h // 2,
            latent_w // 2,
            self.config.video_channels,
            self.config.patch_size,
        )
        audio_out = unpack_audio(audio_rows, channels=audio.shape[2])
        # ComfyUI's model converts the head output back to the d/d(sigma_v) of
        # the carried variable; the runtime divides the final carried latent by
        # audio_scale (ModelSamplingAV.process_latent_out).
        audio_velocity = -audio_out.to(audio.dtype)
        audio_velocity = (
            (1.0 - self.audio_scale) * audio_for_model
            + (1.0 + (self.audio_scale - 1.0) * audio_sigma).to(audio.dtype) * audio_velocity
        )
        return -video_out.to(video.dtype), audio_velocity

    def forward(self, *args, **kwargs):
        return self.denoise(*args, **kwargs)

    # -- inspection --------------------------------------------------------

    def checkpoint_report(self) -> dict:
        return {
            "loaded": True,
            "path": str(self.checkpoint.path),
            "file_bytes": self.checkpoint.path.stat().st_size,
            "metadata": self.checkpoint.metadata,
            "block_count": len(self.checkpoint.block_keys),
            "block_tensor_counts": {i: len(k) for i, k in sorted(self.checkpoint.block_keys.items())},
            "global_device": str(self.global_device),
            "native_quantization_preserved": True,
        }
