"""INT8-convrot MiniMax-H3 video VAE decoder.

Ported from the donor workflow (which itself adapts ComfyUI's
``comfy/ldm/minimax/vae.py``) into a standalone component. The packed checkpoint
stays packed: every quantized projection dispatches through ``comfy_kitchen``.
Decoding is spatially tiled and temporally chunked so it fits a consumer GPU.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from safetensors import safe_open

from .config import DEFAULT_MODEL_ROOT, H3Config
from .quantization import Int8ConvRotLinear


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_VIDEO_VAE_NAME = H3Config().video_vae


def _pop(state: dict[str, torch.Tensor], key: str) -> torch.Tensor:
    try:
        return state.pop(key)
    except KeyError as exc:
        raise ValueError(f"Video VAE checkpoint is missing tensor {key!r}") from exc


def _unpatchify(
    output: torch.Tensor,
    batch: int,
    t: int,
    h: int,
    w: int,
    out_channels: int,
    patch_size_t: int,
    patch_size: int,
) -> torch.Tensor:
    output = output.view(batch, t, h, w, out_channels, patch_size_t, patch_size, patch_size)
    return output.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
        batch, out_channels, t * patch_size_t, h * patch_size, w * patch_size
    )


def _create_token_ids(
    patch_dims: tuple[int, ...], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    coords_list = []
    for dim_size in patch_dims:
        coords = torch.arange(0.5, dim_size, dtype=dtype, device=device)
        coords = 2.0 * (coords / dim_size) - 1.0
        coords_list.append(coords)
    coords = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
    return coords.flatten(0, len(patch_dims) - 1).unsqueeze(0)


def video_temporal_config(clip_length: int, token_drop: int, vae_ratio_t: int) -> dict[str, int]:
    """Temporal chunking constants, mirroring ComfyUI's MiniMaxH3VideoVAE."""
    frame_pre_padding = (-clip_length) % vae_ratio_t
    tokens_chunk_size = math.ceil(clip_length / vae_ratio_t)
    token_overlap = (-token_drop) % tokens_chunk_size
    frame_overlap = max(token_overlap * vae_ratio_t - frame_pre_padding, 0)
    return {
        "frame_pre_padding": frame_pre_padding,
        "tokens_chunk_size": tokens_chunk_size,
        "token_overlap": token_overlap,
        "frame_overlap": frame_overlap,
    }


class _DenseLinear(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str):
        super().__init__()
        self.register_buffer("weight", _pop(state, f"{prefix}.weight").contiguous(), persistent=False)
        bias = state.pop(f"{prefix}.bias", None)
        self.register_buffer(
            "bias", bias.contiguous() if bias is not None else None, persistent=False
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(device=inputs.device, dtype=inputs.dtype)
        bias = (
            self.bias.to(device=inputs.device, dtype=inputs.dtype)
            if self.bias is not None
            else None
        )
        return F.linear(inputs, weight, bias)


class _DenseConv3d(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str):
        super().__init__()
        self.register_buffer("weight", _pop(state, f"{prefix}.weight").contiguous(), persistent=False)
        bias = state.pop(f"{prefix}.bias", None)
        self.register_buffer(
            "bias", bias.contiguous() if bias is not None else None, persistent=False
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(device=inputs.device, dtype=inputs.dtype)
        bias = (
            self.bias.to(device=inputs.device, dtype=inputs.dtype)
            if self.bias is not None
            else None
        )
        return F.conv3d(inputs, weight, bias)


class _RMSNorm(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", _pop(state, f"{prefix}.weight").contiguous(), persistent=False)


class _LayerNorm(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", _pop(state, f"{prefix}.weight").contiguous(), persistent=False)
        bias = state.pop(f"{prefix}.bias", None)
        self.register_buffer(
            "bias", bias.contiguous() if bias is not None else None, persistent=False
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(device=inputs.device, dtype=inputs.dtype)
        bias = (
            self.bias.to(device=inputs.device, dtype=inputs.dtype)
            if self.bias is not None
            else None
        )
        return F.layer_norm(inputs, (inputs.shape[-1],), weight, bias, self.eps)


def _linear_from_state(
    state: dict[str, torch.Tensor], prefix: str, *, in_features: int
) -> nn.Module:
    if f"{prefix}.comfy_quant" in state:
        return Int8ConvRotLinear.from_state_dict(state, prefix, in_features=in_features)
    return _DenseLinear(state, prefix)


class RotaryEmbeddingND(nn.Module):
    def __init__(self, dim: int, rotary_base: float = 100.0, n_dim: int = 3):
        super().__init__()
        self.n_dim = n_dim
        self.angle_scale = 2.0 * math.pi
        inv_freq = 1.0 / rotary_base ** torch.arange(0, 1, 2 * n_dim / dim, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, img_ids: torch.Tensor) -> torch.Tensor:
        angles = (
            self.angle_scale
            * img_ids[:, :, :, None].float()
            * self.inv_freq.to(img_ids.device)[None, None, None, :]
        )
        angles = angles.flatten(2, 3)
        cos, sin = torch.cos(angles), torch.sin(angles)
        table = torch.stack((cos, -sin, sin, cos), dim=-1).reshape(
            *angles.shape[:2], 1, angles.shape[-1], 2, 2
        )
        return table.to(img_ids.dtype)


class _VAEAttention(nn.Module):
    def __init__(
        self,
        state: dict[str, torch.Tensor],
        prefix: str,
        heads: int,
        dim_head: int,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.heads, self.dim_head, self.eps = heads, dim_head, eps
        inner_dim = heads * dim_head
        self.register_buffer(
            "qk_norm_scale",
            torch.ones(dim_head, dtype=torch.float32),
            persistent=False,
        )
        self.to_qkv = _linear_from_state(state, f"{prefix}.to_qkv", in_features=inner_dim)
        self.to_out = _linear_from_state(state, f"{prefix}.to_out", in_features=inner_dim)

    def attend(
        self,
        inputs: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        pre_norm: _RMSNorm,
    ) -> torch.Tensor:
        import comfy_kitchen

        batch_size, seq_len, _ = inputs.shape
        if isinstance(self.to_qkv, Int8ConvRotLinear):
            qkv = self.to_qkv(
                inputs,
                input_act="rms_norm",
                input_act_weight=pre_norm.weight,
                input_act_eps=pre_norm.eps,
            )
        else:
            normed = F.rms_norm(
                inputs,
                (inputs.shape[-1],),
                pre_norm.weight.to(device=inputs.device, dtype=inputs.dtype),
                pre_norm.eps,
            )
            qkv = self.to_qkv(normed)
        qkv = qkv.view(batch_size, seq_len, -1, 3 * self.dim_head)
        query, key, value = torch.chunk(qkv, 3, dim=-1)
        comfy_kitchen.rms_rope_split_half_(
            query,
            key,
            rotary_pos_emb,
            self.qk_norm_scale.to(device=query.device, dtype=query.dtype),
            epsilon=self.eps,
            rot_dim=rotary_pos_emb.shape[-3] * 2,
        )
        out = comfy_kitchen.int8_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        del qkv, query, key, value
        out = out.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return torch.nan_to_num(out)


class _VAEFeedForward(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], prefix: str, dim: int, mult: int = 4):
        super().__init__()
        inner_dim = dim * mult
        self.w1 = _linear_from_state(state, f"{prefix}.w1", in_features=dim)
        self.w2 = _linear_from_state(state, f"{prefix}.w2", in_features=inner_dim)

    def forward(
        self,
        inputs: torch.Tensor,
        pre_norm: _RMSNorm,
        residual: torch.Tensor,
        residual_scale: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(self.w1, Int8ConvRotLinear):
            hidden = self.w1(
                inputs,
                input_act="rms_norm",
                input_act_weight=pre_norm.weight,
                input_act_eps=pre_norm.eps,
            )
        else:
            normed = F.rms_norm(
                inputs,
                (inputs.shape[-1],),
                pre_norm.weight.to(device=inputs.device, dtype=inputs.dtype),
                pre_norm.eps,
            )
            hidden = self.w1(normed)
        if isinstance(self.w2, Int8ConvRotLinear):
            return self.w2(
                hidden,
                input_act="swiglu",
                residual=residual,
                residual_scale=residual_scale,
            )
        gate, value = hidden.chunk(2, dim=-1)
        return residual + self.w2(F.silu(gate) * value) * residual_scale.to(
            device=residual.device, dtype=residual.dtype
        )


class _VAETransformerBlock(nn.Module):
    def __init__(
        self,
        state: dict[str, torch.Tensor],
        prefix: str,
        heads: int,
        dim_head: int,
        eps: float = 1e-5,
    ):
        super().__init__()
        dim = heads * dim_head
        self.norm1 = _RMSNorm(state, f"{prefix}.norm1", eps=eps)
        self.attn = _VAEAttention(state, f"{prefix}.attn", heads, dim_head, eps=eps)
        self.register_buffer("scale1", _pop(state, f"{prefix}.scale1").contiguous(), persistent=False)
        self.norm2 = _RMSNorm(state, f"{prefix}.norm2", eps=eps)
        self.ff = _VAEFeedForward(state, f"{prefix}.ff", dim=dim)
        self.register_buffer("scale2", _pop(state, f"{prefix}.scale2").contiguous(), persistent=False)

    def forward(self, inputs: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
        attn_out = self.attn.attend(inputs, rotary_pos_emb, self.norm1)
        if isinstance(self.attn.to_out, Int8ConvRotLinear):
            hidden = self.attn.to_out(attn_out, residual=inputs, residual_scale=self.scale1)
        else:
            hidden = inputs + self.attn.to_out(attn_out) * self.scale1.to(
                device=inputs.device, dtype=inputs.dtype
            )
        del attn_out
        return self.ff(hidden, pre_norm=self.norm2, residual=hidden, residual_scale=self.scale2)


class ViT3DDecoder(nn.Module):
    def __init__(
        self,
        state: dict[str, torch.Tensor],
        *,
        patch_size: int = 16,
        patch_size_t: int = 4,
        out_channels: int = 3,
        num_layers: int = 36,
        heads: int = 32,
        dim_head: int = 64,
        rope_theta: float = 100.0,
        rope_dim_ratio: float = 0.75,
        rope_dims: int = 3,
        eps: float = 1e-5,
        num_register_tokens: int = 4,
    ):
        super().__init__()
        self.patch_size, self.patch_size_t = patch_size, patch_size_t
        self.out_channels = out_channels
        self.num_register_tokens = num_register_tokens

        self.pos_embed = RotaryEmbeddingND(
            int(dim_head * rope_dim_ratio), rope_theta, n_dim=rope_dims
        )
        self.x_embedder = _DenseLinear(state, "decoder.x_embedder")
        self.register_buffer(
            "register_tokens",
            _pop(state, "decoder.register_tokens").contiguous(),
            persistent=False,
        )
        mask_token = state.pop("decoder.mask_token", None)
        self.register_buffer(
            "mask_token",
            mask_token.contiguous() if mask_token is not None else None,
            persistent=False,
        )
        self.transformer_blocks = nn.ModuleList(
            [
                _VAETransformerBlock(
                    state,
                    f"decoder.transformer_blocks.{i}",
                    heads=heads,
                    dim_head=dim_head,
                    eps=eps,
                )
                for i in range(num_layers)
            ]
        )
        self.norm_out = _LayerNorm(state, "decoder.norm_out", eps=eps)
        self.proj_out = _DenseLinear(state, "decoder.proj_out")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, latent_t, latent_h, latent_w = x.shape
        hidden = self.x_embedder(x.flatten(2).transpose(1, 2))
        num_patches = hidden.shape[1]
        num_suffix = 1 + self.num_register_tokens

        reg = self.register_tokens.to(device=hidden.device, dtype=hidden.dtype).expand(batch, -1, -1)
        hidden = torch.cat((hidden, reg, torch.zeros_like(hidden[:, 0:1, :])), dim=1)

        img_ids = _create_token_ids(
            (latent_t, latent_h, latent_w), hidden.device, hidden.dtype
        ).expand(batch, -1, -1)
        suffix_ids = torch.zeros(
            (batch, num_suffix, self.pos_embed.n_dim),
            device=hidden.device,
            dtype=img_ids.dtype,
        )
        rotary_pos_emb = self.pos_embed(torch.cat((img_ids, suffix_ids), dim=1))

        for block in self.transformer_blocks:
            hidden = block(hidden, rotary_pos_emb)

        output = self.proj_out(self.norm_out(hidden))
        return _unpatchify(
            output[:, :num_patches, :],
            batch,
            latent_t,
            latent_h,
            latent_w,
            self.out_channels,
            self.patch_size_t,
            self.patch_size,
        )


class H3VideoVAE(nn.Module):
    """Checkpoint-native INT8-convrot video VAE with its own tiling strategy."""

    handles_tiling = True

    def __init__(
        self,
        state: dict[str, torch.Tensor],
        metadata: dict[str, Any] | None = None,
        *,
        device: str | torch.device = "cuda",
        compute_dtype: torch.dtype = torch.float16,
        tile_size: int = 256,
        tile_overlap_min: int = 64,
    ):
        super().__init__()
        meta_json: dict[str, Any] = {}
        if metadata and "minimax_h3_video_vae" in metadata:
            meta_json = json.loads(metadata["minimax_h3_video_vae"])
        source_cfg = meta_json.get("source_config", {})
        vit_cfg = source_cfg.get("vit_decoder_kwargs", {})

        self.vae_ratio = int(source_cfg.get("vae_ratio", 16))
        self.vae_ratio_t = int(source_cfg.get("vae_ratio_t", 4))
        self.clip_length = int(meta_json.get("vae_clip_length", 17))
        self.token_drop = int(meta_json.get("vae_token_drop", 3))
        for name, value in video_temporal_config(
            self.clip_length, self.token_drop, self.vae_ratio_t
        ).items():
            setattr(self, name, value)

        self.tile_size, self.tile_overlap_min = tile_size, tile_overlap_min
        self.tiling = True
        self.device = torch.device(device)
        self.compute_dtype = compute_dtype

        # Encoder weights are unused on the generation path; keep only the decoder.
        decoder_state = {
            key: value
            for key, value in state.items()
            if not key.startswith("encoder.") and not key.startswith("quant_conv.")
        }
        latents_mean = decoder_state.pop("latents_mean", None)
        latents_std = decoder_state.pop("latents_std", None)
        if latents_mean is None:
            latents_mean = torch.tensor(meta_json["latents_mean"], dtype=torch.float32)
        if latents_std is None:
            latents_std = torch.tensor(meta_json["latents_std"], dtype=torch.float32)
        self.register_buffer("latents_mean", latents_mean.float().contiguous())
        self.register_buffer("latents_std", latents_std.float().contiguous())
        self.register_buffer(
            "pixel_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )

        num_layers = sum(
            key.startswith("decoder.transformer_blocks.") and key.endswith(".scale1")
            for key in decoder_state
        )
        if num_layers <= 0:
            raise ValueError("Video VAE checkpoint contains no decoder transformer blocks")

        self.post_quant_conv = _DenseConv3d(decoder_state, "post_quant_conv")
        self.decoder = ViT3DDecoder(
            decoder_state,
            patch_size=self.vae_ratio,
            patch_size_t=self.vae_ratio_t,
            out_channels=int(source_cfg.get("out_ch", 3)),
            num_layers=num_layers,
            heads=int(vit_cfg.get("heads", 32)),
            dim_head=int(vit_cfg.get("dim_head", 64)),
            rope_theta=float(vit_cfg.get("rope_theta", 100.0)),
            rope_dim_ratio=float(vit_cfg.get("rope_dim_ratio", 0.75)),
            eps=1e-5,
        )
        if decoder_state:
            raise ValueError(f"Unexpected tensors in video VAE decoder: {sorted(decoder_state)[:10]}")
        self.to(self.device)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path | None = None,
        *,
        device: str | torch.device = "cuda",
        compute_dtype: torch.dtype = torch.float16,
        tile_size: int = 256,
        tile_overlap_min: int = 64,
    ) -> "H3VideoVAE":
        checkpoint = Path(path) if path else (DEFAULT_MODEL_ROOT / "vae" / DEFAULT_VIDEO_VAE_NAME)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Video VAE checkpoint not found: {checkpoint}")
        target = torch.device(device)
        if target.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("The INT8-convrot MiniMax H3 video VAE requires CUDA")
        with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            state = {
                key: handle.get_tensor(key)
                for key in handle.keys()
                if not key.startswith("encoder.") and not key.startswith("quant_conv.")
            }
        return cls(
            state,
            metadata,
            device=target,
            compute_dtype=compute_dtype,
            tile_size=tile_size,
            tile_overlap_min=tile_overlap_min,
        )

    # -- lifecycle / ComponentsManager surface ------------------------------

    def get_memory_footprint(self) -> int:
        total = sum(t.numel() * t.element_size() for t in self.parameters())
        total += sum(
            t.numel() * t.element_size() for t in self.buffers(recurse=True) if t is not None
        )
        return total

    def load(self, device: str | torch.device) -> "H3VideoVAE":
        self.device = torch.device(device)
        return self.to(self.device)

    def unload(self) -> None:
        previous = self.device
        self.to("cpu")
        self.device = torch.device("cpu")
        if previous.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(previous)
            torch.cuda.empty_cache()

    # -- decoding -----------------------------------------------------------

    def _decode_pixels(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z))

    def _finalize_pixels(self, part: torch.Tensor) -> torch.Tensor:
        part = part.float() * self.pixel_std.to(device=part.device, dtype=torch.float32)
        return part.add_(
            self.pixel_mean.to(device=part.device, dtype=torch.float32)
        ).clamp_(0.0, 1.0)

    def split_tiles(self, input_len: int) -> tuple[list[int], list[int], list[int]]:
        tile_size = self.tile_size
        if tile_size >= input_len:
            return [0], [input_len], []
        count = math.ceil(input_len / tile_size)
        while True:
            overlaps = [self.tile_overlap_min] * (count - 1)
            remaining = tile_size * count - sum(overlaps) - input_len
            if remaining < 0:
                count += 1
            else:
                break
        remaining_units = remaining // self.vae_ratio
        for i in range(remaining_units):
            overlaps[i % (count - 1)] += self.vae_ratio
        starts = [0]
        for i in range(count - 1):
            starts.append(starts[-1] + tile_size - overlaps[i])
        return starts, [tile_size] * count, overlaps

    def blend(
        self, a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int
    ) -> torch.Tensor:
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
        weight_a = 1.0 - positions / blend_extent
        weight_b = positions / blend_extent
        shape = [1] * a.ndim
        shape[dim] = blend_extent
        weight_a, weight_b = weight_a.view(shape), weight_b.view(shape)
        slice_a = [slice(None)] * a.ndim
        slice_a[dim] = slice(-blend_extent, None)
        slice_b = [slice(None)] * b.ndim
        slice_b[dim] = slice(0, blend_extent)
        blended = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b
        if blend_extent < b.shape[dim]:
            slice_b_rest = [slice(None)] * b.ndim
            slice_b_rest[dim] = slice(blend_extent, None)
            return torch.cat((blended, b[tuple(slice_b_rest)]), dim=dim)
        return blended

    def _decode_tile_row(self, z_row: torch.Tensor, x_idx: list[int], x_len: list[int]):
        if z_row.device.type == "cuda":
            free = torch.cuda.mem_get_info(z_row.device)[0]
        else:
            free = 1 << 30
        batch = int(max(1, min(4, free // (128 * 2**20 * max(1, z_row.shape[0])))))
        slices = [
            z_row[..., pos // self.vae_ratio : (pos + length) // self.vae_ratio]
            for pos, length in zip(x_idx, x_len)
        ]
        for k in range(0, len(slices), batch):
            group = slices[k : k + batch]
            yield from self._decode_pixels(torch.cat(group, dim=0)).chunk(len(group))

    def tiled_decode(self, z: torch.Tensor, frames: slice = slice(None)) -> torch.Tensor:
        height, width = z.shape[-2] * self.vae_ratio, z.shape[-1] * self.vae_ratio
        y_idx, y_len, y_overlap = self.split_tiles(height)
        x_idx, x_len, x_overlap = self.split_tiles(width)

        canvas = None
        strip = None
        out_y = 0
        for i, (i_pos, i_len) in enumerate(zip(y_idx, y_len)):
            zi, zl = i_pos // self.vae_ratio, i_len // self.vae_ratio
            tiles = self._decode_tile_row(z[..., zi : zi + zl, :], x_idx, x_len)
            new_strip = None
            left_tail = None
            out_x = 0
            tile_height = 0
            for j in range(len(x_idx)):
                tile = next(tiles)[:, :, frames]
                if i > 0:
                    tile = self.blend(
                        strip[..., :, x_idx[j] : x_idx[j] + x_len[j]],
                        tile,
                        y_overlap[i - 1],
                        dim=-2,
                    )
                if j > 0:
                    tile = self.blend(left_tail, tile, x_overlap[j - 1], dim=-1)
                left_tail = (
                    tile[..., :, -x_overlap[j] :].clone() if j < len(x_idx) - 1 else None
                )
                if j < len(x_idx) - 1:
                    tile = tile[..., :, : -x_overlap[j]]
                if canvas is None:
                    canvas = torch.empty(
                        *tile.shape[:-2], height, width, dtype=tile.dtype, device=tile.device
                    )
                if i < len(y_idx) - 1:
                    if new_strip is None:
                        new_strip = torch.empty(
                            *tile.shape[:-2], y_overlap[i], width, dtype=tile.dtype, device=tile.device
                        )
                    new_strip[..., :, out_x : out_x + tile.shape[-1]] = tile[..., -y_overlap[i] :, :]
                    tile = tile[..., : -y_overlap[i], :]
                canvas[..., out_y : out_y + tile.shape[-2], out_x : out_x + tile.shape[-1]].copy_(tile)
                tile_height = tile.shape[-2]
                out_x += tile.shape[-1]
                del tile
            strip = new_strip
            out_y += tile_height
        assert canvas is not None
        return canvas

    def _adaptive_decode(self, z: torch.Tensor, frames: slice = slice(None)) -> torch.Tensor:
        if self.tiling:
            return self.tiled_decode(z, frames)
        return self._decode_pixels(z)[:, :, frames]

    def _decode_temporal_pad_frames(self, z_len: int, pad_tokens: int) -> int:
        if pad_tokens <= 0:
            return 0
        intra_tail = self.clip_length % self.vae_ratio_t
        if intra_tail == 0:
            return pad_tokens * self.vae_ratio_t
        z_len_before_pad = z_len - pad_tokens
        return sum(
            (
                intra_tail
                if (z_len_before_pad + k) % self.tokens_chunk_size == 0
                else self.vae_ratio_t
            )
            for k in range(pad_tokens)
        )

    def _decode_temporal_frame_plan(self, z_len: int, num_chunks: int, pad_tokens: int) -> int:
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        total_frames = 0
        final_overlap_frames = 0
        for i in range(num_chunks):
            t_start_idx = i * self.tokens_chunk_size
            t_end_idx = t_start_idx + self.tokens_chunk_size + self.token_overlap
            clip_token_len = max(0, min(t_end_idx, z_len) - min(t_start_idx, z_len))
            clip_frame_len = clip_token_len * self.vae_ratio_t
            for j in range(split_count):
                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_frame_len)
                chunk_frames = max(0, f_end_idx - f_start_idx - self.frame_pre_padding)
                if j == 0:
                    total_frames += chunk_frames
                else:
                    final_overlap_frames = chunk_frames
        total_frames += final_overlap_frames
        return total_frames - self._decode_temporal_pad_frames(z_len, pad_tokens)

    def _decode_temporal_chunks(self, z_len: int) -> tuple[int, int]:
        pseudo_total_tokens = z_len + self.token_drop
        pad_tokens = (-pseudo_total_tokens) % self.tokens_chunk_size
        pseudo_total_tokens += pad_tokens
        num_chunks = pseudo_total_tokens // self.tokens_chunk_size - int(self.token_drop > 0)
        if num_chunks < 1:
            pad_tokens += self.tokens_chunk_size
            num_chunks += 1
        return pad_tokens, num_chunks

    def decode_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        batch, _, t, h, w = input_shape
        if t == 1:
            frames = 1
        else:
            pad_tokens, num_chunks = self._decode_temporal_chunks(t)
            frames = self._decode_temporal_frame_plan(t + pad_tokens, num_chunks, pad_tokens)
        return (batch, self.decoder.out_channels, frames, h * self.vae_ratio, w * self.vae_ratio)

    def decode_temporal(self, z: torch.Tensor) -> torch.Tensor:
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        dec = torch.empty(self.decode_output_shape(tuple(z.shape)), dtype=torch.float32, device="cpu")
        pad_tokens, num_chunks = self._decode_temporal_chunks(z.shape[2])
        if pad_tokens > 0:
            pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
            z = torch.cat((z, pad_z), dim=2)

        dec_overlap = None
        write_pos = 0

        def write_part(part: torch.Tensor) -> None:
            nonlocal write_pos
            part_frames = part.shape[2]
            if part_frames <= 0:
                return
            part = self._finalize_pixels(part)
            copy_frames = min(part_frames, max(0, dec.shape[2] - write_pos))
            if copy_frames > 0:
                dec[:, :, write_pos : write_pos + copy_frames, :, :].copy_(
                    part[:, :, :copy_frames, :, :].cpu()
                )
                write_pos += copy_frames

        for i in range(num_chunks):
            t_start_idx = i * self.tokens_chunk_size
            t_end_idx = t_start_idx + self.tokens_chunk_size + self.token_overlap
            clip_z = z[:, :, t_start_idx:t_end_idx, :, :]
            clip_dec = self._adaptive_decode(clip_z)
            for j in range(split_count):
                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                clip_dec_chunk = clip_dec[:, :, f_start_idx + self.frame_pre_padding : f_end_idx, :, :]
                if j == 0:
                    if dec_overlap is not None:
                        clip_dec_chunk = self.blend(
                            dec_overlap, clip_dec_chunk, self.frame_overlap, dim=-3
                        )
                        dec_overlap = None
                    write_part(clip_dec_chunk)
                else:
                    dec_overlap = clip_dec_chunk.contiguous()
            if i == num_chunks - 1 and dec_overlap is not None:
                write_part(dec_overlap)
                dec_overlap = None
            del clip_dec, clip_z
        return dec

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 5 or z.shape[1] != 24:
            raise ValueError(f"Expected H3 video latent [B,24,T,H,W], got {tuple(z.shape)}")
        z = z.to(device=self.device, dtype=torch.float32)
        latents_mean = self.latents_mean.view(1, -1, 1, 1, 1).to(z)
        latents_std = self.latents_std.view(1, -1, 1, 1, 1).to(z)
        z = (z * latents_std + latents_mean).to(dtype=self.compute_dtype)
        if z.shape[2] == 1:
            first = slice(self.frame_pre_padding, self.frame_pre_padding + 1)
            dec = self._adaptive_decode(z.repeat(1, 1, self.tokens_chunk_size, 1, 1), first)
            return self._finalize_pixels(dec).cpu()
        return self.decode_temporal(z)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decode(z)
