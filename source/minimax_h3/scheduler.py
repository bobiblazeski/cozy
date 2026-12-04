"""ComfyUI's beta sigma grid and the Euler step used by the distilled recipe.

The official diffusers scheduler cannot reproduce the checkpoint's sampler: the
workflow selects sigma indices from a 999-step shifted flow grid through the
inverse beta CDF (alpha = beta = 0.6), then runs Euler in velocity form.  This
module ports that math directly so the fixed ComfyUI recipe is exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .tensor_io import load_tensor_bundle, save_tensor_bundle


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    max_iter, eps, tiny = 240, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if not 0 <= x <= 1 or a <= 0 or b <= 0:
        raise ValueError("Invalid regularized beta arguments")
    if x == 0 or x == 1:
        return x
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1 - front * _beta_continued_fraction(b, a, 1 - x) / b


def beta_quantile(probability: float, alpha: float = 0.6, beta: float = 0.6) -> float:
    """Inverse beta CDF by bisection (the workflow's SciPy ``ppf``)."""
    if probability <= 0:
        return 0.0
    if probability >= 1:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = (lo + hi) / 2
        if regularized_beta(mid, alpha, beta) < probability:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def flow_sigma_grid(video_shift: float, timesteps: int = 1000) -> torch.Tensor:
    """ModelSamplingAV.sigmas: shifted flow sigma at t = 1/timesteps .. 1."""
    if video_shift <= 0 or timesteps < 2:
        raise ValueError("video_shift must be positive and timesteps at least two")
    t = torch.arange(1, timesteps + 1, dtype=torch.float64) / timesteps
    sigma = video_shift * t / (1 + (video_shift - 1) * t)
    return sigma.float()


def beta_sigma_schedule(
    steps: int,
    video_shift: float = 12.0,
    alpha: float = 0.6,
    beta: float = 0.6,
    denoise: float = 1.0,
) -> torch.Tensor:
    """Mirror ``beta_scheduler(model_sampling, steps, alpha=.6, beta=.6)``."""
    if steps < 1:
        raise ValueError("steps must be positive")
    if denoise != 1.0:
        raise ValueError("Only denoise=1.0 is supported for the H3 recipe")
    total_timesteps = 999
    probabilities = 1 - np.linspace(0, 1, steps, endpoint=False)
    selected: list[int] = []
    last = -1
    for probability in probabilities:
        quantile = beta_quantile(float(probability), alpha, beta)
        index = int(np.rint(quantile * total_timesteps))
        if index != last:
            selected.append(index)
        last = index
    grid = flow_sigma_grid(video_shift)
    sigmas = [float(grid[index]) for index in selected] + [0.0]
    return torch.tensor(sigmas, dtype=torch.float32)


def euler_update(
    latent: torch.Tensor,
    model_output: torch.Tensor,
    sigma: float | torch.Tensor,
    sigma_next: float | torch.Tensor,
) -> torch.Tensor:
    """Euler step for flow velocity d(latent)/d(sigma)."""
    delta = torch.as_tensor(sigma_next, device=latent.device, dtype=latent.dtype) - torch.as_tensor(
        sigma, device=latent.device, dtype=latent.dtype
    )
    if latent.shape != model_output.shape:
        raise ValueError("Euler model output must have the same shape as its latent")
    return latent + delta * model_output


def make_initial_noise(
    shapes: dict[str, tuple[int, ...]],
    seed: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, torch.Tensor], torch.Generator]:
    """Draw the video and audio noise from one CPU generator, in order."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = {
        key: torch.randn(shape, generator=generator, dtype=dtype, device="cpu").to(device)
        for key, shape in shapes.items()
    }
    return noise, generator


def _model_outputs(model_fn, video: torch.Tensor, audio: torch.Tensor, sigma: float, conditioning: Any):
    """Read (video, audio) velocities from a callable or a dict-returning callable."""
    result = model_fn(video, audio, sigma, conditioning)
    if isinstance(result, dict):
        video_out, audio_out = result["video"], result["audio"]
    else:
        video_out, audio_out = result
    if not isinstance(video_out, torch.Tensor) or not isinstance(audio_out, torch.Tensor):
        raise TypeError("The H3 model_fn must return video and audio tensors")
    return video_out, audio_out


def euler_steps(
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    sigmas: torch.Tensor,
    model_fn,
    conditioning: Any,
    *,
    start_step: int = 0,
    checkpoint_dir: str | Path | None = None,
    generator: torch.Generator | None = None,
    model_identity: dict[str, Any] | None = None,
    flow_shifts: dict[str, float] | None = None,
    generation: dict[str, Any] | None = None,
    on_step=None,
):
    """Yield one visible state per completed Euler step, checkpointing each boundary.

    The checkpoint boundary is exact: `next_step == last_completed_step + 1`, so a
    later process can resume from the saved latent pair without redoing a step.
    """
    if sigmas.ndim != 1 or sigmas.numel() < 2:
        raise ValueError("Euler sampling needs a one-dimensional sigma schedule")
    if start_step < 0 or start_step >= sigmas.numel():
        raise ValueError("start_step is outside the sigma schedule")
    for step in range(start_step, sigmas.numel() - 1):
        sigma, sigma_next = float(sigmas[step]), float(sigmas[step + 1])
        video_output, audio_output = _model_outputs(model_fn, video_latent, audio_latent, sigma, conditioning)
        video_latent = euler_update(video_latent, video_output, sigma, sigma_next)
        audio_latent = euler_update(audio_latent, audio_output, sigma, sigma_next)
        state = {
            "step": step,
            "last_completed_step": step,
            "next_step": step + 1,
            "sigma": sigma,
            "sigma_next": sigma_next,
            "video_model_output": video_output,
            "audio_model_output": audio_output,
            "video_latent": video_latent,
            "audio_latent": audio_latent,
        }
        if checkpoint_dir is not None:
            path = Path(checkpoint_dir) / f"step-{step + 1:03d}.npz"
            payload = (
                conditioning.to_payload()
                if callable(getattr(conditioning, "to_payload", None))
                else conditioning
            )
            save_sampling_checkpoint(
                path,
                video_latent=video_latent,
                audio_latent=audio_latent,
                next_step=step + 1,
                last_completed_step=step,
                sigmas=sigmas,
                scheduler={
                    "name": "beta",
                    "sampler": "euler",
                    "alpha": 0.6,
                    "beta": 0.6,
                    "steps": sigmas.numel() - 1,
                },
                rng_state=generator.get_state() if generator else torch.get_rng_state(),
                conditioning=payload,
                model_identity=model_identity or {},
                flow_shifts=flow_shifts or {"video": 12.0, "audio": 3.0},
                generation=generation or {},
            )
            state["checkpoint_path"] = str(path)
        if on_step:
            on_step(state)
        yield state


def resume_euler(
    checkpoint_path: str | Path,
    model_fn,
    *,
    checkpoint_dir: str | Path | None = None,
    on_step=None,
    map_location: str | torch.device = "cpu",
):
    """Continue an interrupted denoising run from an exact-boundary checkpoint."""
    checkpoint = load_sampling_checkpoint(checkpoint_path, map_location)
    generator = torch.Generator(device="cpu")
    generator.set_state(checkpoint["rng_state"].cpu())
    conditioning = checkpoint["conditioning"]
    if isinstance(conditioning, dict) and "prompt" in conditioning and "embeddings" in conditioning:
        # Rehydration is done by the pipeline's Conditioning class; a plain dict
        # is still a valid conditioning for a simple model_fn.
        try:
            from .pipeline import Conditioning

            conditioning = Conditioning.from_payload(conditioning)
        except ImportError:  # pragma: no cover - defensive
            pass
    yield from euler_steps(
        checkpoint["video_latent"],
        checkpoint["audio_latent"],
        checkpoint["sigmas"],
        model_fn,
        conditioning,
        start_step=checkpoint["next_step"],
        checkpoint_dir=checkpoint_dir,
        generator=generator,
        model_identity=checkpoint["model_identity"],
        flow_shifts=checkpoint["flow_shifts"],
        generation=checkpoint["generation"],
        on_step=on_step,
    )


def save_latent_artifact(directory: str | Path, name: str, video: torch.Tensor, audio: torch.Tensor) -> Path:
    """Persist a named `(video, audio)` latent pair for inspection / stage reruns."""
    from .tensor_io import save_named_artifact

    return save_named_artifact(directory, name, video_latent=video, audio_latent=audio)


@dataclass(eq=False)
class BetaScheduler:
    """A concrete beta schedule with the Euler update bound to it.

    Identity comparison is deliberate: ``ComponentsManager`` checks ``==`` when
    registering components, and a tensor-valued dataclass would raise there.
    """

    sigmas: torch.Tensor
    steps: int = 0
    video_shift: float = 12.0
    alpha: float = 0.6
    beta: float = 0.6
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sigmas.ndim != 1 or self.sigmas.numel() < 2:
            raise ValueError("A scheduler needs a one-dimensional sigma schedule")
        if not self.steps:
            self.steps = self.sigmas.numel() - 1

    @classmethod
    def from_recipe(
        cls,
        steps: int = 8,
        video_shift: float = 12.0,
        alpha: float = 0.6,
        beta: float = 0.6,
    ) -> "BetaScheduler":
        return cls(
            beta_sigma_schedule(steps, video_shift, alpha, beta),
            steps=steps,
            video_shift=video_shift,
            alpha=alpha,
            beta=beta,
        )

    def sigma(self, index: int) -> float:
        return float(self.sigmas[index])

    def step(self, latent: torch.Tensor, model_output: torch.Tensor, index: int) -> torch.Tensor:
        if index < 0 or index >= self.sigmas.numel() - 1:
            raise IndexError("Euler step index is outside the sigma schedule")
        return euler_update(latent, model_output, self.sigmas[index], self.sigmas[index + 1])

    def to_payload(self) -> dict[str, Any]:
        return {
            "sigmas": self.sigmas,
            "steps": self.steps,
            "video_shift": self.video_shift,
            "alpha": self.alpha,
            "beta": self.beta,
            "metadata": self.metadata,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "BetaScheduler":
        return cls(
            payload["sigmas"],
            steps=int(payload.get("steps", 0)),
            video_shift=float(payload.get("video_shift", 12.0)),
            alpha=float(payload.get("alpha", 0.6)),
            beta=float(payload.get("beta", 0.6)),
            metadata=payload.get("metadata", {}),
        )


def save_sampling_checkpoint(
    path: str | Path,
    *,
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    next_step: int,
    sigmas: torch.Tensor,
    scheduler: dict[str, Any],
    rng_state: torch.Tensor,
    conditioning: Any,
    model_identity: dict[str, Any],
    flow_shifts: dict[str, float],
    generation: dict[str, Any],
    last_completed_step: int | None = None,
) -> Path:
    if next_step < 0 or next_step > len(sigmas) - 1:
        raise ValueError("next_step must index a sigma interval or the completed schedule")
    if last_completed_step is None:
        last_completed_step = next_step - 1
    if last_completed_step != next_step - 1:
        raise ValueError("Checkpoint boundary must satisfy next_step == last_completed_step + 1")
    return save_tensor_bundle(
        path,
        {
            "format": "minimax-h3-checkpoint-v1",
            "video_latent": video_latent,
            "audio_latent": audio_latent,
            "next_step": next_step,
            "last_completed_step": last_completed_step,
            "sigmas": sigmas,
            "scheduler": scheduler,
            "rng_state": rng_state,
            "conditioning": conditioning,
            "model_identity": model_identity,
            "flow_shifts": flow_shifts,
            "generation": generation,
        },
    )


def load_sampling_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    checkpoint = load_tensor_bundle(path, map_location)
    if checkpoint.get("format") != "minimax-h3-checkpoint-v1":
        raise ValueError("Not a MiniMax-H3 sampling checkpoint")
    if checkpoint["next_step"] != checkpoint["last_completed_step"] + 1:
        raise ValueError("Checkpoint has inconsistent step-boundary metadata")
    if checkpoint["next_step"] > len(checkpoint["sigmas"]) - 1:
        raise ValueError("Checkpoint step exceeds stored sigma schedule")
    return checkpoint
