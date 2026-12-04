"""Architecture configuration, fixed checkpoint locations and latent geometry.

The engine runs the fixed ComfyUI checkpoints (distilled, pruned, W4A8-quantized)
under the ComfyUI models root, overridable with `COMFY_MODEL_ROOT`.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


DEFAULT_MODEL_ROOT = Path(os.environ.get("COMFY_MODEL_ROOT", "/home/bobi/comfy/ComfyUI/models"))


@dataclass(frozen=True)
class H3Config:
    """The pruned, distilled H3 topology the fixed checkpoints implement."""

    hidden_size: int = 5376
    num_layers: int = 50
    token_refiner_layers: int = 2
    attention_heads: int = 56
    head_dim: int = 128
    ffn_hidden_size: int = 14336
    video_channels: int = 24
    audio_channels: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    rope_inv_freq_len: int = 16
    norm_eps: float = 1e-5

    # Pruned checkpoints replace the timestep MLP with the rank-8 AdaLN table.
    adaln_rank: int = 8
    adaln_table_size: int = 1025

    diffusion_model: str = (
        "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w4a8_mixed.safetensors"
    )
    text_encoder: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    video_vae: str = "minimax_h3_video_vae_int8_convrot.safetensors"
    audio_vae: str = "minimax_h3_audio_vae_fp32.safetensors"

    @property
    def inner_dim(self) -> int:
        return self.attention_heads * self.head_dim


# MiniMax-H3 runs a fixed 24 fps. The audio VAE hops 800 samples at 32 kHz, i.e.
# 40 latents per second, and stereo is carried as two channel-major blocks.
H3_FPS = 24
H3_AUDIO_LATENTS_PER_SECOND = 40
H3_AUDIO_CHANNELS = 2
H3_AUDIO_SAMPLE_RATE = 32000

# The distilled recipe: LightX2V Turbo-Fusion 8 steps, Euler, beta schedule.
H3_SIGMA_SHIFT_VIDEO = 12.0
H3_SIGMA_SHIFT_AUDIO = 3.0

# The video VAE's frame grid: snap to 17*n + 5, latent frames 5*n + 2.
FRAMES_PER_CHUNK = 17
LATENTS_PER_CHUNK = 5


# Byte-identical to the reference workflow's prompt: the tokenizer counts every
# whitespace character, so changing it silently changes the conditioning.
H3_PROMPT = (
    "integrated_multimodal_description: [Shot 1] Live-action, epic cinematic, a slow push-in through a dim, dusty server room overgrown with thick cobwebs, a single ancient computer monitor glowing at the center of the frame showing a progress bar stuck at \"99%\", a skeleton in an office chair slumped in front of it with one bony finger still on the mouse, dust drifting through a shaft of cold light.\n\noverall_soundscape: A low electrical hum, the slow creak of the office chair, and a single cooling fan rattling and winding down. The entire soundtrack contains only these sounds and nothing else. No spoken words in any language, no narration, no voice-over, no singing."
)


@dataclass(frozen=True)
class H3RunConfig:
    """A request's generation settings (workflow widgets + the small test canvas)."""

    prompt: str = H3_PROMPT
    width: int = 256
    height: int = 256
    length: int = 39
    video_shift: float = H3_SIGMA_SHIFT_VIDEO
    audio_shift: float = H3_SIGMA_SHIFT_AUDIO
    scheduler: str = "beta"
    steps: int = 8
    denoise: float = 1.0
    sampler: str = "euler"
    seed: int = 1109878060250510
    video_tile_size: int = 512
    video_tile_overlap: int = 64
    temporal_tile_size: int = 64
    temporal_tile_overlap: int = 8
    fps: int = H3_FPS
    color_space: str = "sRGB"
    extras: dict[str, object] = field(default_factory=dict, compare=False)

    @classmethod
    def from_seconds(cls, seconds: float, **overrides) -> "H3RunConfig":
        """Build a config whose frame count is the VAE-aligned count for `seconds`."""
        if not 0 < seconds < float("inf"):
            raise ValueError("seconds must be a finite positive number")
        requested = max(5, round(seconds * H3_FPS))
        return cls(length=align_frame_count(requested), **overrides)

    @property
    def frame_count(self) -> int:
        return align_frame_count(self.length)

    @property
    def latent_shape(self) -> dict[str, tuple[int, ...]]:
        return latent_shapes(self.width, self.height, self.length)

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["latent_shape"] = {key: list(shape) for key, shape in self.latent_shape.items()}
        value["frame_count"] = self.frame_count
        return value


def diffusion_model_path(model_root: Path = DEFAULT_MODEL_ROOT) -> Path:
    return Path(model_root) / "diffusion_models" / H3Config().diffusion_model


def text_encoder_path(model_root: Path = DEFAULT_MODEL_ROOT) -> Path:
    return Path(model_root) / "text_encoders" / H3Config().text_encoder


def video_vae_path(model_root: Path = DEFAULT_MODEL_ROOT) -> Path:
    return Path(model_root) / "vae" / H3Config().video_vae


def audio_vae_path(model_root: Path = DEFAULT_MODEL_ROOT) -> Path:
    return Path(model_root) / "vae" / H3Config().audio_vae


def align_frame_count(length: int) -> int:
    """Snap a frame count up to the next `17 * n + 5` the video VAE can decode."""
    if length < 5:
        raise ValueError("MiniMax H3 generation requires at least 5 frames")
    return length + ((5 - length) % FRAMES_PER_CHUNK)


def video_latent_frames(frame_count: int) -> int:
    if frame_count < 5 or frame_count % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK:
        raise ValueError("H3 frame count must be of the form 17*k + 5")
    return 2 if frame_count == 5 else ((frame_count - 5) // FRAMES_PER_CHUNK) * LATENTS_PER_CHUNK + 2


def audio_latent_frames(frame_count: int) -> int:
    return int(round(frame_count / H3_FPS * H3_AUDIO_LATENTS_PER_SECOND))


def latent_shapes(width: int, height: int, length: int, config: H3Config | None = None) -> dict[str, tuple[int, ...]]:
    """The `(video, audio)` latent shapes a request at this resolution maps to."""
    config = config or H3Config()
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("width and height must be positive multiples of 32")
    frame_count = align_frame_count(length)
    return {
        "video": (1, config.video_channels, video_latent_frames(frame_count), height // 16, width // 16),
        "audio": (1, config.audio_channels, H3_AUDIO_CHANNELS, audio_latent_frames(frame_count)),
    }