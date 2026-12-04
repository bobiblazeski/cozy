"""End-to-end fl2va example: 256x256, ~1.6 s, 8 distilled Euler steps.

Run from the repository root:

    .venv/bin/python doc/fl2va_example.py            # first frame only
    .venv/bin/python doc/fl2va_example.py --last     # first + last frame

Set COMFY_MODEL_ROOT to override the checkpoint root. The script prints each
stage as it completes and writes intermediate artifacts under ``output/``.

fl2va uses the same checkpoint, components and denoise loop as t2va: only the
conditioning differs. Each keyframe is put on the canvas (first frame
stretched, last frame cover-cropped), shown to the Qwen3-VL conditioner as a
"<Picture i>:" vision block and encoded by the video VAE into a pinned
condition row that rides through every denoising step.
"""

from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from minimax_h3 import H3FL2VAPipeline, H3RunConfig, prepare_keyframe_image


def load_frame(path: Path) -> torch.Tensor:
    """A keyframe as an [H, W, 3] float image in [0, 1]."""
    from PIL import Image
    import numpy as np

    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array)


def make_frame(width: int, height: int, hue: float) -> torch.Tensor:
    """A synthetic keyframe (a hue ramp) so the example needs no assets."""
    import numpy as np

    rows = np.linspace(0.35, 0.9, height, dtype=np.float32)[:, None].repeat(width, axis=1)
    cols = np.linspace(0.1, 0.9, width, dtype=np.float32)[None].repeat(height, axis=0)
    blue = np.full((height, width), hue, dtype=np.float32)
    base = np.stack([rows, cols, blue], axis=-1)
    return torch.from_numpy(np.clip(base, 0.0, 1.0))


def main() -> int:
    use_last = "--last" in sys.argv
    config = H3RunConfig.from_seconds(
        1.0,
        prompt=(
            "integrated_multimodal_description: [Shot 1] A calm ocean horizon at dawn, "
            "gentle waves rolling toward the shore, warm light spreading over the water.\n\n"
            "overall_soundscape: Soft rolling waves and a distant gull. No speech, no music."
        ),
        seed=42,
    )
    print(
        f"MiniMax-H3 fl2va: {config.width}x{config.height}, {config.frame_count} frames "
        f"@ {config.fps} fps, {config.steps} steps, seed {config.seed}"
    )
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    # Real PNGs under assets/ win; otherwise synthetic ramps stand in, so the
    # example runs anywhere. Only the first image of each input is used.
    frame_dir = Path("assets")
    first_path = frame_dir / "first_frame.png"
    last_path = frame_dir / "last_frame.png"
    first_frame = load_frame(first_path) if first_path.is_file() else make_frame(256, 256, 0.5)
    if use_last:
        last_frame = load_frame(last_path) if last_path.is_file() else make_frame(256, 256, 0.25)
    else:
        last_frame = None

    # What the pipeline will put on the canvas (the first frame is stretched,
    # the last one cover-cropped) — printed for inspection.
    print(
        "first frame:",
        tuple(first_frame.shape),
        "->",
        tuple(prepare_keyframe_image(first_frame, config.width, config.height, "disabled").shape),
    )
    if last_frame is not None:
        print(
            "last frame:",
            tuple(last_frame.shape),
            "->",
            tuple(prepare_keyframe_image(last_frame, config.width, config.height, "center").shape),
        )

    output_dir = Path("output")
    pipeline = H3FL2VAPipeline(
        config=config,
        device="cuda" if torch.cuda.is_available() else "cpu",
        output_dir=output_dir,
        resident_blocks=1,
    )
    result = pipeline.run(
        first_frame=first_frame,
        last_frame=last_frame,
        conditioning_file=output_dir / "fl2va-conditioning.npz",
        checkpoint_dir=output_dir / "checkpoints",
        artifact_dir=output_dir / "artifacts",
        output_path=output_dir / "minimax_h3_fl2va.mp4",
        on_step=lambda state: print(
            f"  step {state['next_step']}/{config.steps} "
            f"sigma {state['sigma']:.6f} -> {state['sigma_next']:.6f}"
        ),
    )
    keyframes = result["keyframes"]
    print(
        "anchors:",
        [(k.anchor, k.resolved_frame_index) for k in keyframes],
    )
    frames = result["decoded"]["video"].frames
    print(
        f"Saved {result['output_path']} "
        f"({frames.shape[2]} frames, {frames.shape[4]}x{frames.shape[3]}, "
        f"{config.fps} fps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())