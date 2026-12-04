"""Video/audio decode results and the final MP4 mux (ffmpeg)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Callable

import numpy as np
import torch


@dataclass
class VideoOutput:
    frames: torch.Tensor
    fps: int
    color_space: str = "sRGB"


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if tile <= overlap or overlap < 0:
        raise ValueError("tile size must exceed non-negative overlap")
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _axis_weight(
    length: int, overlap_before: int, overlap_after: int, device: torch.device
) -> torch.Tensor:
    weight = torch.ones(length, device=device, dtype=torch.float32)
    if overlap_before:
        weight[:overlap_before] = torch.linspace(
            1 / (overlap_before + 1), 1, overlap_before, device=device
        )
    if overlap_after:
        weight[-overlap_after:] = torch.linspace(
            1, 1 / (overlap_after + 1), overlap_after, device=device
        )
    return weight


def decode_video_tiled(
    latent: torch.Tensor,
    decoder: Callable[[torch.Tensor], torch.Tensor],
    *,
    tile_size: int = 512,
    overlap: int = 64,
    temporal_size: int = 64,
    temporal_overlap: int = 8,
    spatial_compression: int = 16,
) -> VideoOutput:
    """Decode a 5D latent in overlapping tiles and feather the seams.

    Used only for a decoder that does not implement its own tiling. The bundled
    ``H3VideoVAE`` sets ``handles_tiling = True`` and tiles internally.
    """
    if latent.ndim != 5:
        raise ValueError("Video latent must be [B,C,T,H,W]")
    if spatial_compression <= 0:
        raise ValueError("spatial_compression must be positive")
    spatial_tile = max(1, tile_size // spatial_compression)
    spatial_overlap = min(max(overlap // spatial_compression, 0), spatial_tile - 1)
    starts_t = _tile_starts(latent.shape[2], temporal_size, temporal_overlap)
    starts_y = _tile_starts(latent.shape[3], spatial_tile, spatial_overlap)
    starts_x = _tile_starts(latent.shape[4], spatial_tile, spatial_overlap)

    patches = []
    out_shape = None
    for t0 in starts_t:
        t1 = min(t0 + temporal_size, latent.shape[2])
        for y0 in starts_y:
            y1 = min(y0 + spatial_tile, latent.shape[3])
            for x0 in starts_x:
                x1 = min(x0 + spatial_tile, latent.shape[4])
                decoded = decoder(latent[:, :, t0:t1, y0:y1, x0:x1])
                if decoded.ndim != 5:
                    raise ValueError("Video VAE decoder must return [B,C,T,H,W]")
                patches.append((t0, t1, y0, y1, x0, x1, decoded))
                if out_shape is None:
                    out_shape = (
                        latent.shape[0],
                        decoded.shape[1],
                        round(latent.shape[2] * decoded.shape[2] / (t1 - t0)),
                        round(latent.shape[3] * decoded.shape[3] / (y1 - y0)),
                        round(latent.shape[4] * decoded.shape[4] / (x1 - x0)),
                    )

    assert out_shape is not None
    output = torch.zeros(out_shape, dtype=patches[0][-1].dtype, device=patches[0][-1].device)
    weights = torch.zeros((1, 1, *out_shape[2:]), dtype=torch.float32, device=output.device)
    scale_t = out_shape[2] / latent.shape[2]
    scale_y = out_shape[3] / latent.shape[3]
    scale_x = out_shape[4] / latent.shape[4]
    for t0, t1, y0, y1, x0, x1, decoded in patches:
        ot0, oy0, ox0 = round(t0 * scale_t), round(y0 * scale_y), round(x0 * scale_x)
        ot1 = ot0 + decoded.shape[2]
        oy1 = oy0 + decoded.shape[3]
        ox1 = ox0 + decoded.shape[4]
        before_t = min(round(temporal_overlap * scale_t), decoded.shape[2]) if t0 else 0
        after_t = (
            min(round(temporal_overlap * scale_t), decoded.shape[2])
            if t1 < latent.shape[2]
            else 0
        )
        before_y = min(round(spatial_overlap * scale_y), decoded.shape[3]) if y0 else 0
        after_y = (
            min(round(spatial_overlap * scale_y), decoded.shape[3]) if y1 < latent.shape[3] else 0
        )
        before_x = min(round(spatial_overlap * scale_x), decoded.shape[4]) if x0 else 0
        after_x = (
            min(round(spatial_overlap * scale_x), decoded.shape[4]) if x1 < latent.shape[4] else 0
        )
        wt = _axis_weight(decoded.shape[2], before_t, after_t, output.device)
        wy = _axis_weight(decoded.shape[3], before_y, after_y, output.device)
        wx = _axis_weight(decoded.shape[4], before_x, after_x, output.device)
        weight = (wt[:, None, None] * wy[None, :, None] * wx[None, None, :])[None, None]
        output[:, :, ot0:ot1, oy0:oy1, ox0:ox1] += decoded * weight
        weights[:, :, ot0:ot1, oy0:oy1, ox0:ox1] += weight
    if (weights == 0).any():
        raise RuntimeError("Tiled VAE decoder left uncovered output voxels")
    return VideoOutput(output / weights, fps=24)


def create_video(video: VideoOutput, audio: torch.Tensor | None = None, *, sample_rate: int = 32000):
    """Assemble the pipeline's video/audio results into one inspectable object."""
    return {
        "frames": video.frames,
        "audio": audio,
        "fps": video.fps,
        "color_space": video.color_space,
        "sample_rate": int(sample_rate),
    }


def _color_flags(color_space: str) -> list[str]:
    if color_space == "sRGB":
        return [
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "iec61966-2-1",
            "-color_range", "tv",
        ]
    if color_space == "HDR":
        return [
            "-colorspace", "bt2020nc",
            "-color_primaries", "bt2020",
            "-color_trc", "arib-std-b67",
            "-color_range", "tv",
        ]
    if color_space == "HDR PQ":
        return [
            "-colorspace", "bt2020nc",
            "-color_primaries", "bt2020",
            "-color_trc", "smpte2084",
            "-color_range", "tv",
        ]
    raise ValueError(f"Unsupported video color space: {color_space!r}")


def _frames_to_uint8_rgb(frames: torch.Tensor) -> np.ndarray:
    if not torch.isfinite(frames).all():
        raise ValueError("Decoded video frames contain NaN or Inf values")
    if frames.ndim == 5:
        if frames.shape[1] != 3:
            raise ValueError(f"Expected [B,3,T,H,W] video frames, got {tuple(frames.shape)}")
        rgb = frames[0].permute(1, 2, 3, 0)
    elif frames.ndim == 4 and frames.shape[-1] == 3:
        rgb = frames
    else:
        raise ValueError(f"Expected [B,3,T,H,W] or [T,H,W,3] frames, got {tuple(frames.shape)}")
    return rgb.detach().float().mul(255.0).clamp(0.0, 255.0).byte().cpu().contiguous().numpy()


def save_video(
    video_output,
    output_path: str | Path,
    *,
    audio: torch.Tensor | None = None,
    sample_rate: int | None = None,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Encode decoded frames and optional stereo audio to an MP4 file."""
    if isinstance(video_output, VideoOutput):
        frames, fps = video_output.frames, int(video_output.fps)
        color_space = str(video_output.color_space)
        resolved_audio = audio
        resolved_sr = int(sample_rate or 32000)
    else:
        frames = video_output["frames"]
        fps = int(video_output["fps"])
        color_space = str(video_output.get("color_space", "sRGB"))
        resolved_audio = audio if audio is not None else video_output.get("audio")
        resolved_sr = int(sample_rate or video_output.get("sample_rate", 32000))

    if not isinstance(frames, torch.Tensor):
        raise TypeError("Video frames must be a torch.Tensor")
    rgb_u8 = _frames_to_uint8_rgb(frames)
    num_frames, height, width, _ = rgb_u8.shape
    if fps <= 0:
        raise ValueError("fps must be positive")

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable not found; cannot mux video output")
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    color_flags = _color_flags(color_space)

    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        ]
        if resolved_audio is not None:
            if not isinstance(resolved_audio, torch.Tensor):
                raise TypeError("Audio waveform must be a torch.Tensor")
            if not torch.isfinite(resolved_audio).all():
                raise ValueError("Decoded audio waveform contains NaN or Inf values")
            wave = resolved_audio.detach().float().cpu()
            if wave.ndim == 3:
                wave = wave[0]
            if wave.ndim != 2:
                raise ValueError(
                    f"Expected [B,C,L] or [C,L] audio waveform, got {tuple(resolved_audio.shape)}"
                )
            max_samples = math.ceil((resolved_sr / fps) * num_frames)
            wave = wave[:, :max_samples].clamp(-1.0, 1.0)
            channels = int(wave.shape[0])
            audio_pcm = wave.transpose(0, 1).contiguous().numpy().astype("<f4", copy=False)
            audio_path = Path(tmpdir) / "audio.f32"
            audio_path.write_bytes(audio_pcm.tobytes())
            cmd.extend([
                "-f", "f32le", "-ar", str(resolved_sr), "-ac", str(channels), "-i", str(audio_path)
            ])
        cmd.extend([
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            *color_flags,
        ])
        if resolved_audio is not None:
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        cmd.extend(["-movflags", "+faststart", str(target_path)])
        proc = subprocess.run(cmd, input=rgb_u8.tobytes(), capture_output=True)
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {stderr}")
    return target_path
