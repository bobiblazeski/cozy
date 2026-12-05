"""End-to-end ref2va example: 320x320, ~4 s, 8 distilled Euler steps.

Run from the repository root:

    .venv/bin/python doc/ref2va_example.py            # one reference image
    .venv/bin/python doc/ref2va_example.py --video    # a reference clip + soundtrack
    .venv/bin/python doc/ref2va_example.py --mixed    # image + soundtracked clip + audio
    .venv/bin/python doc/ref2va_example.py --max      # the 2048px reference sizing

Set COMFY_MODEL_ROOT to override the checkpoint root. The script prints each
stage as it completes and writes intermediate artifacts under ``output/``.

ref2va uses the same checkpoint, components and denoise loop as t2va/fl2va:
only the conditioning differs. Reference images, video clips and audio enter
the Qwen3-VL presentation as ``<Picture i>`` / ``<Video k>`` / ``<Audio j>``
and — with the video/audio VAEs — ride the packed sequence as pinned reference
blocks between the text and the targets, rebuilt from their latents every
sampling step. The prompt must name the references by tag (the released model
is prompt-dominant), and the prompt below follows the six-section rewrite of
``skills/h3-prompt-writing/references/ref-en.txt``.

The image mode uses the story panel next to this file (``assets/panel_1.png``,
the girl) as ``<Subject 1>`` walking through a swamp at night. The video and
audio references stay synthetic (a drifting clip, a soft tone), so those modes
still run without assets; real PNG frames under ``assets/ref_image_N.png``,
MP4-ish frame stacks and WAV files can replace them.

"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from minimax_h3 import H3ReferenceToVideoPipeline, H3RunConfig, align_frame_count
from minimax_h3.config import H3_FPS

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
REFERENCE_IMAGE_PATH = ASSETS_DIR / "panel_1.png"  # the girl, as <Subject 1>

# ~4 seconds: the video VAE snaps the frame count up to the next 17*n + 5.
DURATION_SECONDS = 4.0
FRAME_COUNT = align_frame_count(round(DURATION_SECONDS * H3_FPS))
DURATION_TEXT = f"{FRAME_COUNT / H3_FPS:.2f}"

PROMPT = (
    "subject_definitions:\n"
    "<Subject 1> is the young woman in <Picture 1>, with long wavy blonde hair, "
    "a grey one-shoulder cut-out crop top, an oversized dark-red jacket slipping "
    "off both shoulders, frayed denim shorts and a thin silver necklace.\n"
    "\n"
    "summary:\n"
    "[reference generation] The target video is a single continuous shot of "
    "<Subject 1> walking through a swamp at night toward the camera, rendered in "
    "the cinematic, photorealistic style of <Picture 1>, with short cuts holding "
    "her appearance from the reference image.\n"
    "\n"
    "retention_analysis:\n"
    "<Subject 1> (appears in [Shot 1], [Shot 2], [Shot 3]): fully_preserved - "
    "her face, long wavy blonde hair, grey one-shoulder crop top, dark-red jacket "
    "and frayed denim shorts match <Picture 1> exactly.\n"
    "\n"
    "detailed_description:\n"
    "The target video is in a cinematic, photorealistic style with cool night "
    "lighting, a desaturated palette and shallow depth of field.\n"
    "[Shot 1] A wide shot frames <Subject 1>, the young woman from <Picture 1> with "
    "long wavy blonde hair, a grey one-shoulder cut-out crop top, an oversized "
    "dark-red jacket slipping off one shoulder, frayed denim shorts and a thin "
    "silver necklace, wading through a night swamp from mid-distance toward the "
    "camera. Dark reeds line the stagnant water, their reflections trembling on "
    "the surface, while gnarled roots and low mist cover the ground behind her. "
    "The camera pushes in with small amplitude at slow speed as she lifts one "
    "boot free of the mud and sets it down again, sending slow ripples across "
    "the water. Her dark-red jacket hangs off one shoulder and her hair catches "
    "the faint moonlight.\n"
    "[Shot 2] At 02.00, the shot cuts to a "
    "tracking side view as <Subject 1> walks onward along a narrow muddy path "
    "between the pools. Reeds brush her thighs and droplets fall from the frayed "
    "denim hems. A few pale fireflies drift above the water beside her, and her "
    "breath shows faintly in the cold air. The camera keeps pace with her at a "
    "steady distance.\n"
    "[Shot 3] At 03.20, the shot cuts to a close follow from behind as "
    "<Subject 1> steps out of the shallow water onto the path. Her boots squeeze "
    "wet mud with each step and the dark-red jacket swings against her arm. She "
    "keeps walking forward into the mist until the final frame.\n"
    "\n"
    "overall_soundscape: Wet boots drag through mud and splash in shallow water "
    "while reeds rustle against her legs. A chorus of crickets and distant frogs "
    "fills the night air, with occasional plops of bubbles in the stagnant pools.\n"
    "\n"
    "non_diegetic_music: N/A"
)


def make_image(width: int, height: int, hue: float) -> torch.Tensor:
    """A synthetic reference image (a hue ramp) as [H, W, 3] in [0, 1]."""
    rows = np.linspace(0.35, 0.9, height, dtype=np.float32)[:, None].repeat(width, axis=1)
    cols = np.linspace(0.1, 0.9, width, dtype=np.float32)[None].repeat(height, axis=0)
    blue = np.full((height, width), hue, dtype=np.float32)
    return torch.from_numpy(np.clip(np.stack([rows, cols, blue], axis=-1), 0.0, 1.0))


def make_clip(frames: int, width: int, height: int, hue: float) -> torch.Tensor:
    """A synthetic reference clip: the ramp drifting over time, [T, H, W, 3]."""
    shift = np.linspace(0.0, 0.35, frames, dtype=np.float32)[:, None, None]
    base = make_image(width, height, hue).numpy()[None]
    drift = np.clip(base + shift, 0.0, 1.0)
    return torch.from_numpy(np.ascontiguousarray(drift))


def make_audio(seconds: float, sample_rate: int = 32000) -> dict[str, Any]:
    """A synthetic reference soundtrack (a soft tone) as a ComfyUI audio dict."""
    t = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    left = 0.4 * np.sin(2 * np.pi * 220.0 * t)
    right = 0.4 * np.sin(2 * np.pi * 277.0 * t)
    return {"waveform": torch.from_numpy(np.stack([left, right]))[None], "sample_rate": sample_rate}


def load_reference(path: Path) -> torch.Tensor:
    """A real reference panel as an [H, W, 3] float image in [0, 1]."""
    from PIL import Image

    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array)


def main() -> int:
    mode = "image"
    if "--video" in sys.argv:
        mode = "video"
    elif "--mixed" in sys.argv:
        mode = "mixed"
    ref_image_size = "max" if "--max" in sys.argv else "match"

    config = H3RunConfig.from_seconds(
        DURATION_SECONDS,
        prompt=PROMPT,
        width=320,
        height=320,
        seed=42,
    )
    print(
        f"MiniMax-H3 ref2va ({mode}): {config.width}x{config.height}, "
        f"{config.frame_count} frames @ {config.fps} fps ({config.frame_count / config.fps:.2f} s), "
        f"{config.steps} steps, seed {config.seed}, ref_image_size={ref_image_size}"
    )
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    requests: dict[str, object] = {"ref_image_size": ref_image_size}
    if mode in ("image", "mixed"):
        if REFERENCE_IMAGE_PATH.is_file():
            requests["ref_images"] = [load_reference(REFERENCE_IMAGE_PATH)]
        else:
            requests["ref_images"] = [make_image(512, 512, 0.55)]
    if mode in ("video", "mixed"):
        requests["ref_videos"] = [make_clip(22, 128, 128, 0.35)]
        requests["ref_video_audios"] = [make_audio(1.0)]
    if mode == "mixed":
        requests["ref_audios"] = [make_audio(1.0)]

    output_dir = Path("_output")
    pipeline = H3ReferenceToVideoPipeline(
        config=config,
        device="cuda" if torch.cuda.is_available() else "cpu",
        output_dir=output_dir,
        resident_blocks=1,
    )
    print("workflow:", pipeline.status()["workflow"])

    # What the pipeline resolved the references to (the node's sizing rules).
    resolved = pipeline.encode_references(**requests)
    for reference in resolved:
        print(f"  reference {reference.kind:6s} {reference.describe()['geometry']}")

    result = pipeline.run(
        **requests,
        conditioning_file=output_dir / "ref2va-conditioning.npz",
        checkpoint_dir=output_dir / "checkpoints",
        artifact_dir=output_dir / "artifacts",
        output_path=output_dir / "minimax_h3_ref2va.mp4",
        on_step=lambda state: print(
            f"  step {state['next_step']}/{config.steps} "
            f"sigma {state['sigma']:.6f} -> {state['sigma_next']:.6f}"
        ),
    )
    print("references:", [reference.describe() for reference in result["references"]])
    frames = result["decoded"]["video"].frames
    print(
        f"Saved {result['output_path']} "
        f"({frames.shape[2]} frames, {frames.shape[4]}x{frames.shape[3]}, "
        f"{config.fps} fps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())