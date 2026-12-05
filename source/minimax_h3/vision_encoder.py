"""Qwen3-VL vision tower for MiniMax-H3 keyframe conditioning (fl2va).

The text-encoder checkpoint stores the vision tower as dense BF16 tensors under
``visual.*`` (27 blocks, hidden 1152, 16 heads, merge size 2, DeepStack at layers
8/16/24).  This module is a standalone component: it streams the tower's state
out of the same safetensors file the text encoder uses, runs one or more canvas
images through the Qwen3-VL processor's arithmetic and returns

* ``merged``   -- ``[num_tokens, 5120]`` features that replace the ``<|image_pad|>``
  rows of the conditioner's embedding sequence, and
* ``deepstack`` -- three lists of the same length (one per DeepStack merger) that
  are added to the visual positions after decoder layers 8, 16 and 24.

Everything stays in float32 on the execution device; the tower is small (~120 MB)
and is only alive while a keyframe presentation is being encoded.  The LLM itself
remains the NVFP4-streaming ``H3TextEncoder``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from .config import DEFAULT_MODEL_ROOT, H3Config

TEXT_ENCODER_NAME = H3Config().text_encoder

VISION_HIDDEN = 1152
VISION_INTERMEDIATE = 4304
VISION_HEADS = 16
VISION_DEPTH = 27
VISION_LAYERS = (8, 16, 24)
VISION_PATCH_SIZE = 16
VISION_TEMPORAL_PATCH = 2
VISION_MERGE_SIZE = 2
VISION_NUM_POSITIONS = 2304
VISION_EPS = 1e-6
VISION_ROPE_THETA = 10000.0
OUT_HIDDEN = 5120
IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)
MIN_PIXELS = 3136
MAX_PIXELS = 12845056


def smart_resize(
    height: int, width: int, factor: int = VISION_PATCH_SIZE * VISION_MERGE_SIZE,
    min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Qwen3-VL processor target size: multiple of `factor`, within the pixel budget."""
    h_bar, w_bar = round(height / factor) * factor, round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return max(factor, h_bar), max(factor, w_bar)


def preprocess_image(
    image: torch.Tensor,
    *,
    patch_size: int = VISION_PATCH_SIZE,
    temporal_patch: int = VISION_TEMPORAL_PATCH,
    merge_size: int = VISION_MERGE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[H, W, 3] float image in [0,1] -> (patches, grid_thw `[1,3]`).

    Mirrors ``Qwen3VLProcessor.image_processor``: smart resize, bilinear rescale,
    mean/std 0.5 normalization, the single image is duplicated into the 2-frame
    temporal patch, then patches are flattened in the processor's order.
    """
    if image.ndim == 3:
        image = image[..., :3]
        images = image.unsqueeze(0)
    elif image.ndim == 4 and image.shape[0] == 1:
        images = image[..., :3]
    else:
        raise ValueError("A Qwen3-VL keyframe must be [H,W,3] or [1,H,W,3]")
    height, width = images.shape[1:3]
    h_bar, w_bar = smart_resize(height, width, patch_size * merge_size)
    resized = F.interpolate(
        images[0].permute(2, 0, 1).unsqueeze(0),
        size=(h_bar, w_bar), mode="bilinear", align_corners=False,
    ).squeeze(0)
    mean = torch.tensor(IMAGE_MEAN, device=resized.device, dtype=resized.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=resized.device, dtype=resized.dtype).view(3, 1, 1)
    normalized = ((resized - mean) / std).unsqueeze(0).repeat(temporal_patch, 1, 1, 1)

    grid_t = temporal_patch // temporal_patch
    grid_h, grid_w = h_bar // patch_size, w_bar // patch_size
    patches = normalized.reshape(
        grid_t, temporal_patch, 3,
        grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size,
    ).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return (
        patches.reshape(grid_t * grid_h * grid_w, 3 * temporal_patch * patch_size * patch_size),
        torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long, device=image.device),
    )


def process_video_block(
    frames: torch.Tensor,
    *,
    patch_size: int = VISION_PATCH_SIZE,
    temporal_patch: int = VISION_TEMPORAL_PATCH,
    merge_size: int = VISION_MERGE_SIZE,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, H, W, 3] frame pair -> (patches, grid_thw `[1, 3]`).

    Mirrors ComfyUI's ``process_video_block`` (minimax text encoder, Research #3):
    same smart resize / bilinear / normalize policy as ``preprocess_image``, but
    the ``T`` frames fill the temporal patch instead of repeating one frame, so
    ``grid_t`` stays 1 and the row width is ``3 * temporal_patch * patch^2`` =
    1536.  ``T`` must be a multiple of ``temporal_patch`` (the tokenizer
    repeat-pads an odd frame count before it pairs frames up).
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("A Qwen3-VL video block must be [T, H, W, 3]")
    if frames.shape[0] % temporal_patch:
        raise ValueError(
            f"A video block needs a multiple of {temporal_patch} frames, got {frames.shape[0]}"
        )
    blocks = frames.shape[0] // temporal_patch
    images = frames.permute(0, 3, 1, 2)  # [T, 3, H, W]
    height, width = images.shape[2:]
    h_bar, w_bar = smart_resize(height, width, patch_size * merge_size, min_pixels, max_pixels)
    resized = F.interpolate(
        images, size=(h_bar, w_bar), mode="bilinear", align_corners=False
    )
    mean = torch.tensor(IMAGE_MEAN, device=resized.device, dtype=resized.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=resized.device, dtype=resized.dtype).view(1, 3, 1, 1)
    normalized = (resized - mean) / std

    grid_h, grid_w = h_bar // patch_size, w_bar // patch_size
    patches = normalized.reshape(
        blocks, temporal_patch, 3,
        grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size,
    ).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return (
        patches.reshape(blocks * grid_h * grid_w, 3 * temporal_patch * patch_size * patch_size),
        torch.tensor(
            [[1, grid_h, grid_w]] * blocks, dtype=torch.long, device=frames.device
        ),
    )


def num_image_tokens(grid_thw: torch.Tensor, merge_size: int = VISION_MERGE_SIZE) -> int:
    t, h, w = (int(v) for v in grid_thw.flatten().tolist())
    return t * h * w // (merge_size * merge_size)


class _DenseLinear(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str) -> None:
        super().__init__()
        self.register_buffer("weight", state.pop(f"{prefix}.weight").contiguous(), persistent=False)
        self.register_buffer("bias", state.pop(f"{prefix}.bias").contiguous(), persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(
            inputs,
            self.weight.to(device=inputs.device, dtype=inputs.dtype),
            self.bias.to(device=inputs.device, dtype=inputs.dtype),
        )


class _LayerNorm(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str, eps: float = VISION_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", state.pop(f"{prefix}.weight").contiguous(), persistent=False)
        self.register_buffer("bias", state.pop(f"{prefix}.bias").contiguous(), persistent=False)
        self.normalized_shape = tuple(self.weight.shape)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            inputs, self.normalized_shape,
            self.weight.to(device=inputs.device, dtype=inputs.dtype),
            self.bias.to(device=inputs.device, dtype=inputs.dtype),
            self.eps,
        )


class _PatchMerger(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str, *, postshuffle: bool = False) -> None:
        super().__init__()
        self.postshuffle = postshuffle
        dim = VISION_HIDDEN
        self.norm = _LayerNorm(state, f"{prefix}.norm")
        self.fc1 = _DenseLinear(state, f"{prefix}.linear_fc1")
        self.fc2 = _DenseLinear(state, f"{prefix}.linear_fc2")
        self.merge_dim = dim * VISION_MERGE_SIZE**2

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.postshuffle:
            hidden = self.norm(inputs.reshape(-1, self.merge_dim))
        else:
            hidden = self.norm(inputs).reshape(-1, self.merge_dim)
        return self.fc2(F.gelu(self.fc1(hidden)))


class _VisionAttention(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str) -> None:
        super().__init__()
        self.heads = VISION_HEADS
        self.head_dim = VISION_HIDDEN // VISION_HEADS
        def key(name: str) -> str:
            return f"{prefix}.{name}" if prefix else name
        self.qkv = _DenseLinear(state, key("qkv"))
        self.proj = _DenseLinear(state, key("proj"))

    def forward(self, inputs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        sequence = inputs.shape[0]
        # [S, heads, dim] per stream, then transposed to [heads, S, dim].
        q, k, v = (
            part.transpose(0, 1)
            for part in self.qkv(inputs).reshape(sequence, 3, self.heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        )
        q, k = self._apply_rope(q, k, cos, sin)
        outputs = []
        cursor = 0
        for length in lengths:
            # [1, heads, length, dim] per image: attention stays within one image.
            q_part = q[:, cursor:cursor + length].unsqueeze(0)
            k_part = k[:, cursor:cursor + length].unsqueeze(0)
            v_part = v[:, cursor:cursor + length].unsqueeze(0)
            outputs.append(
                F.scaled_dot_product_attention(q_part, k_part, v_part).squeeze(0).transpose(0, 1)
            )
            cursor += length
        attended = torch.cat(outputs, dim=0).reshape(sequence, VISION_HIDDEN)
        return self.proj(attended)

    @staticmethod
    def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        def rotate(x: torch.Tensor) -> torch.Tensor:
            x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
            return torch.cat((-x2, x1), dim=-1)
        return q * cos + rotate(q) * sin, k * cos + rotate(k) * sin


class _VisionBlock(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str) -> None:
        super().__init__()
        def key(name: str) -> str:
            return f"{prefix}.{name}" if prefix else name
        self.norm1 = _LayerNorm(state, key("norm1"))
        self.norm2 = _LayerNorm(state, key("norm2"))
        self.attn = _VisionAttention(state, key("attn"))
        self.fc1 = _DenseLinear(state, key("mlp.linear_fc1"))
        self.fc2 = _DenseLinear(state, key("mlp.linear_fc2"))

    def forward(self, inputs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        hidden = inputs + self.attn(self.norm1(inputs), cos, sin, lengths)
        activated = F.gelu(self.fc1(self.norm2(hidden)), approximate="tanh")
        return hidden + self.fc2(activated)


class H3VisionEncoder(nn.Module):
    """Dense Qwen3-VL vision tower, streamed from the text-encoder checkpoint.

    ``encode(images)`` returns ``(merged, deepstack, grids)``: one ``[N_i, 5120]``
    feature tensor per image, one triple of DeepStack feature lists, and the
    ``[1,3]`` processor grids used to build the conditioner's MRoPE positions.
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.checkpoint = Path(checkpoint) if checkpoint else (
            Path(DEFAULT_MODEL_ROOT) / "text_encoders" / TEXT_ENCODER_NAME
        )
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Qwen3-VL checkpoint not found: {self.checkpoint}")
        self.device = torch.device(device)
        self.dtype = dtype
        self.layer_keys: list[list[str]] = [[] for _ in range(VISION_DEPTH)]
        with safe_open(str(self.checkpoint), framework="pt", device="cpu") as handle:
            keys = [key for key in handle.keys() if key.startswith("visual.")]
            for key in keys:
                if key.startswith("visual.blocks."):
                    index = int(key.split(".", 3)[2])
                    if index >= VISION_DEPTH:
                        raise ValueError(f"Unexpected Qwen3-VL vision block index {index}")
                    self.layer_keys[index].append(key)
            if any(not keys for keys in self.layer_keys):
                raise ValueError("Qwen3-VL checkpoint is missing visual blocks")
            # Strip the leading `visual.` once; blocks are read lazily per call.
            state = {key[7:]: handle.get_tensor(key) for key in keys if not key.startswith("visual.blocks.")}
        self.register_buffer("_pos_embed_weight", state.pop("pos_embed.weight").contiguous(), persistent=False)

        prefix = "patch_embed.proj"
        self.register_buffer("_patch_weight", state.pop(f"{prefix}.weight").contiguous(), persistent=False)
        self.register_buffer("_patch_bias", state.pop(f"{prefix}.bias").contiguous(), persistent=False)
        self.merger = _PatchMerger(state, "merger")
        self.deepstack = nn.ModuleList(
            [_PatchMerger(state, f"deepstack_merger_list.{i}", postshuffle=True) for i in range(len(VISION_LAYERS))]
        )
        if state:
            leftover = sorted(set(key.split(".")[0] for key in state))
            raise ValueError(f"Unexpected tensors in Qwen3-VL vision tower: {leftover}")
        rotary_dim = VISION_HIDDEN // VISION_HEADS // 2
        inv_freq = 1.0 / VISION_ROPE_THETA ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim
        )
        self.register_buffer("_inv_freq", inv_freq, persistent=False)
        self.num_grid_per_side = int(VISION_NUM_POSITIONS**0.5)
        self._loaded = True

    # -- ComponentsManager surface -----------------------------------------

    def to(self, *args, **kwargs) -> "H3VisionEncoder":
        device = args[0] if args else kwargs.get("device", self.device)
        self.device = torch.device(device)
        return self

    def load(self, device: str | torch.device) -> "H3VisionEncoder":
        self.device = torch.device(device)
        self._loaded = True
        return self

    def unload(self) -> None:
        self._loaded = False
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_memory_footprint(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.buffers() if t is not None)

    # -- position handling --------------------------------------------------

    def _rotary(self, grids: Sequence[torch.Tensor], device: torch.device, dtype: torch.dtype):
        max_hw = max(int(grid.max()) for grid in grids)
        seq = torch.arange(max_hw, device=device, dtype=torch.float32)
        freq_table = torch.outer(seq, self._inv_freq.to(device))
        pos_ids = []
        for grid in grids:
            t, h, w = (int(v) for v in grid.flatten().tolist())
            merged_h, merged_w = h // VISION_MERGE_SIZE, w // VISION_MERGE_SIZE
            rows = torch.arange(merged_h, device=device)
            cols = torch.arange(merged_w, device=device)
            intra = torch.arange(VISION_MERGE_SIZE, device=device)
            row_idx = (rows[:, None, None, None] * VISION_MERGE_SIZE + intra[None, None, :, None]).expand(
                merged_h, merged_w, VISION_MERGE_SIZE, VISION_MERGE_SIZE
            ).reshape(-1)
            col_idx = (cols[None, :, None, None] * VISION_MERGE_SIZE + intra[None, None, None, :]).expand(
                merged_h, merged_w, VISION_MERGE_SIZE, VISION_MERGE_SIZE
            ).reshape(-1)
            coords = torch.stack((row_idx, col_idx), dim=-1)
            if t > 1:
                coords = coords.repeat(t, 1)
            pos_ids.append(coords)
        positions = torch.cat(pos_ids, dim=0)
        angles = freq_table[positions].flatten(1)
        emb = torch.cat((angles, angles), dim=-1).to(dtype)
        return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)

    def _pos_embed(self, grids: Sequence[torch.Tensor], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ids: list[list[torch.Tensor]] = [[] for _ in range(4)]
        weights: list[list[torch.Tensor]] = [[] for _ in range(4)]
        side = self.num_grid_per_side
        for grid in grids:
            _, h, w = (int(v) for v in grid.flatten().tolist())
            h_idx = torch.linspace(0, side - 1, h, device=device)
            w_idx = torch.linspace(0, side - 1, w, device=device)
            h0, w0 = h_idx.int(), w_idx.int()
            h1, w1 = (h0 + 1).clamp(max=side - 1), (w0 + 1).clamp(max=side - 1)
            dh, dw = h_idx - h0, w_idx - w0
            base_h, base_h1 = h0 * side, h1 * side
            corners = [
                (base_h[:, None] + w0[None]), (base_h[:, None] + w1[None]),
                (base_h1[:, None] + w0[None]), (base_h1[:, None] + w1[None]),
            ]
            corner_weights = [
                (1 - dh)[:, None] * (1 - dw)[None], (1 - dh)[:, None] * dw[None],
                dh[:, None] * (1 - dw)[None], dh[:, None] * dw[None],
            ]
            for j in range(4):
                ids[j].append(corners[j].flatten())
                weights[j].append(corner_weights[j].flatten())
        idx = torch.stack([torch.cat(parts) for parts in ids]).long()       # [4, total_hw]
        weight = torch.stack([torch.cat(parts) for parts in weights]).to(dtype)
        embedded = self._buffers["_pos_embed_weight"].to(device)[idx].to(dtype) * weight[:, :, None]
        patches = embedded.sum(dim=0)
        chunks: list[torch.Tensor] = []
        cursor = 0
        for grid in grids:
            t, h, w = (int(v) for v in grid.flatten().tolist())
            count = h * w
            part = patches[cursor:cursor + count].repeat(t, 1)
            part = part.view(
                t, h // VISION_MERGE_SIZE, VISION_MERGE_SIZE,
                w // VISION_MERGE_SIZE, VISION_MERGE_SIZE, -1,
            ).permute(0, 1, 3, 2, 4, 5).reshape(-1, VISION_HIDDEN)
            chunks.append(part)
            cursor += count
        return torch.cat(chunks, dim=0)

    # -- forward -----------------------------------------------------------

    @torch.inference_mode()
    def encode(
        self, images: Sequence[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]], list[torch.Tensor]]:
        """Run the tower over a batch of vision inputs.

        Each input is one visual unit: a ``[H, W, 3]`` (or ``[1, H, W, 3]``)
        image, or a ``[2, H, W, 3]`` frame pair (a ref2va video block). Both
        share the same forward path — ``grid_t = 1`` either way — so a ref2va
        presentation mixes them freely in one ``encode`` call.
        """
        if not images:
            return [], [[] for _ in VISION_LAYERS], []
        if not self._loaded:
            raise RuntimeError("Qwen3-VL vision encoder has been unloaded")
        device, dtype = self.device, self.dtype
        patches, grids = [], []
        for image in images:
            if image.ndim == 3 and image.shape[-1] == 3:
                x, grid = preprocess_image(image.to(device))
            elif image.ndim == 4 and image.shape[0] == 1 and image.shape[-1] == 3:
                x, grid = preprocess_image(image[0].to(device))
            elif image.ndim == 4 and image.shape[0] == VISION_TEMPORAL_PATCH and image.shape[-1] == 3:
                x, grid = process_video_block(image.to(device))
            else:
                raise ValueError(
                    "A Qwen3-VL vision input must be [H,W,3], [1,H,W,3] or [2,H,W,3], "
                    f"got {tuple(image.shape)}"
                )
            patches.append(x.to(dtype))
            grids.append(grid.to(device))
        flat = torch.cat(patches, dim=0)
        hidden = F.conv3d(
            flat.view(-1, 3, VISION_TEMPORAL_PATCH, VISION_PATCH_SIZE, VISION_PATCH_SIZE),
            self._patch_weight.to(device=device, dtype=dtype),
            self._patch_bias.to(device=device, dtype=dtype),
        ).reshape(-1, VISION_HIDDEN)
        hidden = hidden + self._pos_embed(grids, device, dtype).to(hidden.dtype)
        cos, sin = self._rotary(grids, device, dtype)
        lengths = [int(grid[0, 0] * grid[0, 1] * grid[0, 2]) for grid in grids]
        deepstack_lists: list[list[torch.Tensor]] = [[] for _ in VISION_LAYERS]
        for index in range(VISION_DEPTH):
            keys = self.layer_keys[index]
            with safe_open(str(self.checkpoint), framework="pt", device="cpu") as handle:
                state = {key: handle.get_tensor(key) for key in keys}
            prefix = f"visual.blocks.{index}."
            block = _VisionBlock(
                {key[len(prefix):]: value for key, value in state.items()},
                "",
            ).to(device)
            del state
            hidden = block(hidden, cos, sin, lengths)
            del block
            if index in VISION_LAYERS:
                merger_index = VISION_LAYERS.index(index)
                deepstack_lists[merger_index].append(
                    self.deepstack[merger_index](hidden)
                )
        merged = self.merger(hidden)
        sizes = [num_image_tokens(grid) for grid in grids]
        merged = list(merged.split(sizes, dim=0))
        deepstack = [list(torch.cat(parts, dim=0).split(sizes, dim=0)) for parts in deepstack_lists]
        return merged, deepstack, grids
