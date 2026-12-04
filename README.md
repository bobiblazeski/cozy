# cozy — MiniMax-H3 Comfy Engine

An imperative, diffusers-style interface over the fixed **distilled / pruned / quantized**
ComfyUI MiniMax-H3 checkpoints. The official diffusers MiniMax-H3 integration targets the
full bfloat16 HF checkpoints, which need >120 GB of model memory; this package runs the
small packed ComfyUI checkpoints on a consumer GPU (verified on an RTX 2070 8 GB).

The deliverable is **imperative access**: every stage is a standalone object you can load,
run, save and unload yourself. A thin pipeline only demonstrates how the stages chain.

## Install

The repository carries a `uv` project and a `.venv` at its root:

```bash
uv sync                     # or use the existing .venv
.venv/bin/python -m unittest discover -s test -v
```

Key dependencies: `diffusers==0.43.0` (`ComponentsManager`), `torch`, `transformers`,
`safetensors`, `comfy-kitchen==0.2.42` (the packed W4A8 / NVFP4 / INT8-convrot kernels).
CUDA is required for the quantized kernels; no CPU dequantization fallback exists (it
would need ~50 GB of host RAM, the box has 32 GB).

## Components (`source/minimax_h3/`)

| component | file | interface |
|---|---|---|
| `H3TextEncoder` | `text_encoder.py` | `load(device)` · `encode(prompt)` → conditioning · `unload()` — streams 50 NVFP4 layers |
| `H3Transformer` | `transformer.py` | `load(device)` · `prepare_conditioning()` · `denoise(video, audio, sigma, cond, residency)` · `unload()` — 50 W4A8 blocks, `BlockResidency` window |
| `H3VideoVAE` | `video_vae.py` | `load(device)` · `decode(video_latent)` → frames · `unload()` — INT8-convrot ViT3D, own spatial/temporal tiling |
| `H3AudioVAE` | `audio_vae.py` | `load(device)` · `decode(audio_latent)` → waveform · `unload()` — FP32 BigVGAN |
| `BetaScheduler` | `scheduler.py` | exact ComfyUI beta sigma grid + Euler step, save/load |
| `H3Pipeline` | `pipeline.py` | `encode_conditioning` → `denoise` → `decode` → `mux` |

`loaders.py` builds each component from a fixed checkpoint and registers them in a
`diffusers.ComponentsManager` (collection `minimax_h3`). The manager is the registry and
stage-resolution API; placement is explicit because per-forward offload hooks would move
the transformer's whole module tree and fight its `BlockResidency` window.

All quantized weights stay packed: `quantization.py` registers them as non-persistent
buffers and dispatches `comfy_kitchen` kernels on forward. Nothing is dequantized at load.

## Quick start

```bash
# 256x256, ~1.6 s, 8 distilled Euler steps → output/minimax_h3_output.mp4
.venv/bin/python example.py
```

Or stage by stage (the imperative path):

```python
from minimax_h3 import H3Pipeline, H3RunConfig

pipe = H3Pipeline(config=H3RunConfig.from_seconds(1.0), device="cuda")
conditioning = pipe.encode_conditioning("a red fox in a snowy forest", save_to="output/cond.npz")
latents = pipe.denoise(conditioning, steps=8, checkpoint_dir="output/checkpoints")
decoded = pipe.decode(latents)
pipe.mux(decoded, "output/fox.mp4")
```

Checkpoints default to `/home/bobi/comfy/ComfyUI/models`; override with `COMFY_MODEL_ROOT`.

## Verification

```bash
.venv/bin/python -m unittest discover -s test -v     # 12 CPU/synthetic tests
.venv/bin/python scripts/smoke_transformer.py        # M1: one real W4A8 denoise step
.venv/bin/python scripts/smoke_text_encoder.py       # M3: conditioning vs donor
```

Measured on this box: M1 peak VRAM **2.56 GiB** with `resident_blocks=1`; beta sigma
grid bitwise equal to the donor for 2/8/16 steps.

## Scope

`t2va` (text → video + audio) first. The loader/config structure leaves room for
`fl2va` / `ref2va`, LoRA, the unpruned HF path, two-card splits and larger canvases —
none of those are implemented in this pass. The reference workflow is preserved in
`donor/h3` and the official diffusers files in `donor/official_minimax_h3`.
