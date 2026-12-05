"""The workflow registry: one checkpoint, workflow-selectable conditioning.

MiniMax-H3 runs the same diffusion model, text encoder, VAEs, schedulers,
denoising loop and mux for **t2va** (text only), **fl2va** (first and/or last
keyframe) and **ref2va** (omni-reference). They differ only in the conditioning
that is built and packed, so a workflow is declared here as a small
``H3WorkflowSpec``: how the conditioning is built (text-only vs text+vision
keyframes), which packed layout results, the anchors the denoise payload
carries, and the inputs a request must supply.

Mirroring diffusers' ``ModularPipeline.from_pretrained(..., workflow=...)``,
selecting a workflow never swaps a checkpoint or a component: ``t2va`` and
``fl2va`` share every part of ``build_components()`` and only the
workflow-specific conditioning stages dispatch through the spec.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class H3WorkflowSpec:
    """What one workflow needs from a request and how it conditions the model.

    ``anchors`` lists the keyframe anchors a request may supply, in packed
    order: ``"first"`` stretches its keyframe onto the canvas and anchors it at
    frame 0, ``"last"`` cover-crops and anchors at the final frame. ``t2va``
    declares none, so a keyframe image attached to a ``t2va`` request is an
    error rather than a silent no-op. ``refs`` is the ref2va side: an ordered
    mix of reference images / videos / audio, which likewise is an error on a
    workflow that declares none.
    """

    name: str
    description: str
    keyframes: bool  # does the denoise payload carry keyframe condition latents?
    keyframe_required: bool  # must a request supply at least one keyframe?
    anchors: tuple[str, ...] = ()
    refs: bool = False  # does the conditioning carry reference blocks?

    def resolve_anchors(self, first_frame: Any, last_frame: Any) -> tuple[tuple[str, Any], ...]:
        """Pair the request's keyframes with their anchors, in packed order.

        Returns ``(anchor, image)`` pairs for the keyframes actually supplied;
        raises when the request does not fit this workflow.
        """
        supplied = [image for image in (first_frame, last_frame) if image is not None]
        if self.keyframe_required and not supplied:
            raise ValueError(
                f"The {self.name} workflow requires at least one keyframe "
                "(first_frame or last_frame); use workflow='t2va' for text-only requests"
            )
        if not self.keyframes and supplied:
            raise ValueError(
                f"The {self.name} workflow takes no keyframes; use workflow='fl2va' to anchor frames"
            )
        pairs: list[tuple[str, Any]] = []
        for anchor, image in zip(self.anchors, (first_frame, last_frame)):
            if image is not None:
                pairs.append((anchor, image))
        return tuple(pairs)

    def resolved_frame_index(self, anchor: str, frame_count: int) -> int:
        """The pixel frame an anchor sits at: ``0`` for ``"first"``, the last frame for ``"last"``."""
        if anchor == "first":
            return 0
        if anchor == "last":
            return frame_count - 1
        raise ValueError(f"Unknown keyframe anchor {anchor!r}")


WORKFLOWS: dict[str, H3WorkflowSpec] = {
    "t2va": H3WorkflowSpec(
        name="t2va",
        description="Text to video+audio: prompt only, no keyframes.",
        keyframes=False,
        keyframe_required=False,
        anchors=(),
    ),
    "fl2va": H3WorkflowSpec(
        name="fl2va",
        description=(
            "First/last frame to video+audio: the first keyframe is stretched onto the canvas and "
            "anchored at frame 0, the last keyframe is cover-cropped and anchored at the final frame."
        ),
        keyframes=True,
        keyframe_required=True,
        anchors=("first", "last"),
    ),
    "ref2va": H3WorkflowSpec(
        name="ref2va",
        description=(
            "Reference to video+audio: an ordered mix of reference images, video clips (with their "
            "soundtracks) and standalone audio. References condition the Qwen3-VL presentation as "
            "<Picture i> / <Video k> / <Audio j> and, with the VAEs, ride the packed sequence as "
            "pinned reference blocks between the text and the targets."
        ),
        keyframes=False,
        keyframe_required=False,
        anchors=(),
        refs=True,
    ),
}


def get_workflow(name: str) -> H3WorkflowSpec:
    """Look up a workflow by name (``t2va`` / ``fl2va`` / ``ref2va``)."""
    try:
        return WORKFLOWS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown MiniMax-H3 workflow {name!r}; expected one of {sorted(WORKFLOWS)}"
        ) from exc