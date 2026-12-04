"""Checkpoint entry points, quantization census, and component registration.

Every component is built from a fixed ComfyUI checkpoint and returned as a
standalone object. ``build_components`` additionally registers them in a
``diffusers.ComponentsManager`` (collection ``minimax_h3``) so a caller can
resolve them by name; stage placement is explicit (see ``H3Pipeline``) because
the transformer streams its blocks with its own residency manager.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from diffusers import ComponentsManager
from safetensors import safe_open

from .audio_vae import H3AudioVAE
from .config import (
    DEFAULT_MODEL_ROOT,
    H3Config,
    H3_SIGMA_SHIFT_AUDIO,
    H3_SIGMA_SHIFT_VIDEO,
    audio_vae_path,
    diffusion_model_path,
    text_encoder_path,
    video_vae_path,
)
from .quantization import parse_quant_marker
from .scheduler import BetaScheduler
from .text_encoder import H3TextEncoder
from .transformer import H3Transformer
from .video_vae import H3VideoVAE


def quantization_metadata(path: str | Path) -> dict[str, Any]:
    """Header-only census of the packed quantization formats in a checkpoint."""
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        formats: dict[str, int] = {}
        for key in handle.keys():
            if key.endswith(".comfy_quant"):
                info = parse_quant_marker(handle.get_tensor(key))
                name = str(info.get("format", "unknown"))
                formats[name] = formats.get(name, 0) + 1
    return {
        "path": str(checkpoint),
        "file_bytes": checkpoint.stat().st_size,
        "metadata": metadata,
        "quantized_layers": formats,
        "total_quantized_tensors": sum(formats.values()),
    }


def load_transformer(
    path: str | Path | None = None,
    *,
    model_root: str | Path = DEFAULT_MODEL_ROOT,
    config: H3Config | None = None,
) -> H3Transformer:
    checkpoint = Path(path) if path else diffusion_model_path(model_root)
    return H3Transformer.from_checkpoint(checkpoint, config)


def load_text_encoder(
    path: str | Path | None = None,
    *,
    model_root: str | Path = DEFAULT_MODEL_ROOT,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> H3TextEncoder:
    checkpoint = Path(path) if path else text_encoder_path(model_root)
    return H3TextEncoder(checkpoint, device=device, dtype=dtype)


def load_video_vae(
    path: str | Path | None = None,
    *,
    model_root: str | Path = DEFAULT_MODEL_ROOT,
    device: str | torch.device = "cpu",
    tile_size: int = 512,
    tile_overlap_min: int = 64,
) -> H3VideoVAE:
    checkpoint = Path(path) if path else video_vae_path(model_root)
    return H3VideoVAE.from_checkpoint(
        checkpoint,
        device=device,
        tile_size=tile_size,
        tile_overlap_min=tile_overlap_min,
    )


def load_audio_vae(
    path: str | Path | None = None,
    *,
    model_root: str | Path = DEFAULT_MODEL_ROOT,
    device: str | torch.device = "cpu",
) -> H3AudioVAE:
    checkpoint = Path(path) if path else audio_vae_path(model_root)
    return H3AudioVAE.from_checkpoint(checkpoint, device=device)


def build_components(
    *,
    model_root: str | Path = DEFAULT_MODEL_ROOT,
    device: str | torch.device = "cuda",
    components_manager: ComponentsManager | None = None,
    dtype: torch.dtype = torch.bfloat16,
    steps: int = 8,
    video_shift: float = H3_SIGMA_SHIFT_VIDEO,
    audio_shift: float = H3_SIGMA_SHIFT_AUDIO,
    video_tile_size: int = 512,
    video_tile_overlap: int = 64,
) -> tuple[dict[str, Any], ComponentsManager]:
    """Construct every component from the fixed checkpoints and register them.

    Heavy weights are held on host RAM at construction; each stage moves only
    what it needs to ``device``. The two schedulers are lightweight objects and
    are registered alongside the four neural components.
    """
    manager = components_manager or ComponentsManager()
    components: dict[str, Any] = {
        "transformer": load_transformer(model_root=model_root),
        "text_encoder": load_text_encoder(model_root=model_root, device=device, dtype=dtype),
        "video_vae": load_video_vae(
            model_root=model_root,
            tile_size=video_tile_size,
            tile_overlap_min=video_tile_overlap,
        ),
        "audio_vae": load_audio_vae(model_root=model_root),
        "video_scheduler": BetaScheduler.from_recipe(steps=steps, video_shift=video_shift),
        "audio_scheduler": BetaScheduler.from_recipe(steps=steps, video_shift=audio_shift),
    }
    for name, component in components.items():
        manager.add(name, component, collection="minimax_h3")
    return components, manager
