"""End-to-end fl2va example: 320x320, ~4 s, 8 distilled Euler steps.

Run from the repository root:

    .venv/bin/python doc/fl2va_example.py            # first + last keyframe

Set COMFY_MODEL_ROOT to override the checkpoint root. The script prints each
stage as it completes and writes intermediate artifacts under ``output/``.

fl2va uses the same checkpoint, components and denoise loop as t2va: only the
conditioning differs. Each keyframe is put on the canvas (first frame
stretched, last frame cover-cropped), shown to the Qwen3-VL conditioner as a
``<Picture i>:`` vision block and encoded by the video VAE into a pinned
condition row that rides through every denoising step.

The keyframes are the story panels next to this file (``assets/panel_1.png``
the girl facing the camera, ``assets/panel_3.png`` the girl looking out of
the window), and the prompt follows the fl2va guide in
``skills/h3-prompt-writing/references/base-en.txt``: the alignment
instruction first, then the multimodal description, soundscape and music.

"""

from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from minimax_h3 import H3FL2VAPipeline, H3RunConfig, align_frame_count, prepare_keyframe_image
from minimax_h3.config import H3_FPS

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FIRST_FRAME_PATH = ASSETS_DIR / "panel_1.png"  # the girl facing the camera
LAST_FRAME_PATH = ASSETS_DIR / "panel_3.png"   # the girl looking outside

# ~4 seconds: the video VAE snaps the frame count up to the next 17*n + 5.
DURATION_SECONDS = 4.0
FRAME_COUNT = align_frame_count(round(DURATION_SECONDS * H3_FPS))
DURATION_TEXT = f"{FRAME_COUNT / H3_FPS:.2f}"

PROMPT = (
    "How the reference pictures align with the target video — "
    "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
    f"Picture 2 (from Shot 1) aligns with the {DURATION_TEXT}-second mark of the target video.\n"
    "\n"
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium "
    "shot frames a young woman with long wavy blonde hair standing in a steampunk "
    "workshop: brass pipes and large rotating gears line the wall, a small fire "
    "burns in a stove, and a tall arched window looks out over a city of clock "
    "towers and drifting airships. She begins in the pose, clothing and framing of "
    "Picture 1, facing the camera: long wavy blonde hair, a grey one-shoulder "
    "cut-out crop top, an oversized dark-red jacket slipping off both shoulders, "
    "frayed denim shorts and a thin necklace. The camera holds a static shot as "
    "she turns toward the window: the dark-red jacket slides from her shoulders "
    "and swings behind her, her blonde hair turns with her head, and her shadow "
    "rotates slowly across the wooden floor. She keeps turning until she stands "
    "in the pose, spacing and composition established by Picture 2, looking out "
    "of the window at the city.\n"
    "\n"
    "overall_soundscape: The small fire in the stove crackles softly while the "
    "large brass gears outside the window turn with a slow mechanical grinding. "
    "Fabric rustles as the jacket slides from her shoulders, and her shoes scrape "
    "lightly on the wooden floorboards as she turns.\n"
    "\n"
    "non_diegetic_music: N/A"
)


def load_frame(path: Path) -> torch.Tensor:
    """A keyframe as an [H, W, 3] float image in [0, 1]."""
    from PIL import Image
    import numpy as np

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing keyframe panel {path}; the fl2va example expects "
            "assets/panel_1.png and assets/panel_3.png next to this file"
        )
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array)


def main() -> int:
    config = H3RunConfig.from_seconds(
        DURATION_SECONDS,
        width=320,
        height=320,
        prompt=PROMPT,
        seed=42,
    )
    print(
        f"MiniMax-H3 fl2va: {config.width}x{config.height}, {config.frame_count} frames "
        f"@ {config.fps} fps ({config.frame_count / config.fps:.2f} s), "
        f"{config.steps} steps, seed {config.seed}"
    )
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    first_frame = load_frame(FIRST_FRAME_PATH)
    last_frame = load_frame(LAST_FRAME_PATH)

    # What the pipeline will put on the canvas (the first frame is stretched,
    # the last one cover-cropped) — printed for inspection.
    print(
        "first frame:",
        tuple(first_frame.shape),
        "->",
        tuple(prepare_keyframe_image(first_frame, config.width, config.height, "disabled").shape),
    )
    print(
        "last frame:",
        tuple(last_frame.shape),
        "->",
        tuple(prepare_keyframe_image(last_frame, config.width, config.height, "center").shape),
    )

    output_dir = Path("_output")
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