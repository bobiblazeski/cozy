"""End-to-end example: 256x256, ~1.6 s, 8 distilled Euler steps.

Run from the repository root:

    .venv/bin/python doc/fl2va_example.py

Set COMFY_MODEL_ROOT to override the checkpoint root. The script prints each
stage as it completes and writes intermediate artifacts under ``output/``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "source"))

from minimax_h3 import H3Pipeline, H3RunConfig


def main() -> int:
    config = H3RunConfig.from_seconds(
        1.0,
        prompt=(
            "A red fox trotting through a snowy pine forest, snow crunching underfoot, "
            "a light breeze rustling the branches. No speech, no music."
        ),
        seed=42,
    )
    print(
        f"MiniMax-H3: {config.width}x{config.height}, {config.frame_count} frames "
        f"@ {config.fps} fps, {config.steps} steps, seed {config.seed}"
    )
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    output_dir = Path("_output")
    pipeline = H3Pipeline(
        config=config,
        device="cuda" if torch.cuda.is_available() else "cpu",
        output_dir=output_dir,
        resident_blocks=1,
    )
    result = pipeline.run(
        conditioning_file=output_dir / "prompt-conditioning.npz",
        checkpoint_dir=output_dir / "checkpoints",
        artifact_dir=output_dir / "artifacts",
        on_step=lambda state: print(
            f"  step {state['next_step']}/{config.steps} "
            f"sigma {state['sigma']:.6f} -> {state['sigma_next']:.6f}"
        ),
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
