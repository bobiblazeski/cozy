"""NVFP4/AWQ Qwen3-VL-32B text encoder, streamed one layer at a time.

The checkpoint stores 350 NVFP4 projections and one INT8 token embedding in a
single 18 GB safetensors file. Only the header is indexed up front; each layer's
packed tensors are read, run and released, so the encoder never needs more than
one layer of GPU memory plus the embedding table on host RAM.

This is the standalone component the pipeline drives: `encode(prompt)` returns
the final hidden state (the H3 conditioning), and `unload()` gives everything
back. It subclasses `nn.Module` only so `ComponentsManager` can place it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from .config import DEFAULT_MODEL_ROOT, H3Config
from .quantization import NVFP4Linear, parse_quant_marker
from .vision_encoder import H3VisionEncoder, num_image_tokens


TEXT_ENCODER_NAME = H3Config().text_encoder
# Vendored from the donor snapshot (ComfyUI comfy/text_encoders/qwen25_tokenizer).
TOKENIZER_PATH = Path(__file__).resolve().parents[1] / "qwen25_tokenizer"
MINIMAX_EXTRA_TOKENS = (
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
)

HIDDEN_SIZE = 5120
INTERMEDIATE_SIZE = 25600
NUM_LAYERS = 50
NUM_ATTENTION_HEADS = 64
NUM_KEY_VALUE_HEADS = 8
HEAD_DIM = 128
ATTENTION_INNER_SIZE = NUM_ATTENTION_HEADS * HEAD_DIM
ROPE_THETA = 5_000_000.0
RMS_NORM_EPS = 1e-6
VOCAB_SIZE = 151936
EXPECTED_QUANT_MARKERS = 351  # 350 NVFP4 linears + one INT8 token embedding

# Qwen3-VL's vision markers (already in the released tokenizer vocabulary).
VISION_START = 151652
VISION_END = 151653
IMAGE_PAD = 151655
VIDEO_TAG, TEXT_TAG = 0, 1
# The vision tower blocks whose merged features feed the decoder (DeepStack):
# the tower's own layers 8/16/24, injected into the *decoder's* first three
# layers (0/1/2), exactly as Qwen3-VL and ComfyUI's port do it.
VISION_DEEPSTACK_LAYERS = (8, 16, 24)
MROPE_DIMS = (24, 20, 20)


class _RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = RMS_NORM_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", weight.contiguous(), persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(inputs, (inputs.shape[-1],), self.weight.to(inputs.dtype), self.eps)


class Qwen3VLLayer(nn.Module):
    """One Qwen3-VL decoder layer: GQA attention + SwiGLU MLP, NVFP4 weights."""

    def __init__(self, index: int, state: dict[str, torch.Tensor]) -> None:
        super().__init__()
        prefix = f"model.layers.{index}."

        def take(name: str) -> torch.Tensor:
            try:
                return state.pop(name)
            except KeyError as exc:
                raise ValueError(f"Qwen checkpoint is missing {prefix}{name}") from exc

        self.input_norm = _RMSNorm(take("input_layernorm.weight"))
        self.post_attention_norm = _RMSNorm(take("post_attention_layernorm.weight"))
        self.q_norm = _RMSNorm(take("self_attn.q_norm.weight"))
        self.k_norm = _RMSNorm(take("self_attn.k_norm.weight"))

        self.q_proj = NVFP4Linear.from_state_dict(state, "self_attn.q_proj", in_features=HIDDEN_SIZE)
        self.k_proj = NVFP4Linear.from_state_dict(state, "self_attn.k_proj", in_features=HIDDEN_SIZE)
        self.v_proj = NVFP4Linear.from_state_dict(state, "self_attn.v_proj", in_features=HIDDEN_SIZE)
        self.o_proj = NVFP4Linear.from_state_dict(state, "self_attn.o_proj", in_features=ATTENTION_INNER_SIZE)
        self.gate_proj = NVFP4Linear.from_state_dict(state, "mlp.gate_proj", in_features=HIDDEN_SIZE)
        self.up_proj = NVFP4Linear.from_state_dict(state, "mlp.up_proj", in_features=HIDDEN_SIZE)
        self.down_proj = NVFP4Linear.from_state_dict(state, "mlp.down_proj", in_features=INTERMEDIATE_SIZE)
        if state:
            raise ValueError(f"Unexpected Qwen layer tensors for {prefix}: {', '.join(sorted(state))}")

    def forward(self, hidden: torch.Tensor, rope_matrix: torch.Tensor) -> torch.Tensor:
        import comfy_kitchen

        batch, sequence, _ = hidden.shape
        residual = hidden
        normalized = self.input_norm(hidden)
        q = self.q_proj(normalized).view(batch, sequence, NUM_ATTENTION_HEADS, HEAD_DIM).transpose(1, 2)
        k = self.k_proj(normalized).view(batch, sequence, NUM_KEY_VALUE_HEADS, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(normalized).view(batch, sequence, NUM_KEY_VALUE_HEADS, HEAD_DIM).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = comfy_kitchen.apply_rope_split_half(q, k, rope_matrix)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        attended = attended.transpose(1, 2).reshape(batch, sequence, ATTENTION_INNER_SIZE)
        hidden = residual + self.o_proj(attended)

        residual = hidden
        normalized = self.post_attention_norm(hidden)
        hidden = residual + self.down_proj(F.silu(self.gate_proj(normalized)) * self.up_proj(normalized))
        return hidden


class H3TextEncoder(nn.Module):
    """Streaming Qwen3-VL encoder component for the fixed MiniMax-H3 checkpoint."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        tokenizer_path: str | Path = TOKENIZER_PATH,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.checkpoint = Path(checkpoint) if checkpoint else (
            Path(DEFAULT_MODEL_ROOT) / "text_encoders" / TEXT_ENCODER_NAME
        )
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Qwen3-VL checkpoint not found: {self.checkpoint}")
        self.tokenizer_path = Path(tokenizer_path)
        if not self.tokenizer_path.is_dir():
            raise FileNotFoundError(f"Qwen tokenizer files not found: {self.tokenizer_path}")
        self.device = torch.device(device)
        self.dtype = dtype
        # Construction is device-agnostic; the NVFP4 kernels are only required
        # when encode() actually runs. This keeps the component inspectable (and
        # registerable in ComponentsManager) on a CPU-only host.
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA text encoder device requested but CUDA is unavailable")

        self._layer_keys: list[list[str]] = [[] for _ in range(NUM_LAYERS)]
        with safe_open(str(self.checkpoint), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            for key in keys:
                if key.startswith("model.layers."):
                    layer_index = int(key.split(".", 3)[2])
                    if layer_index >= NUM_LAYERS:
                        raise ValueError(f"Unexpected Qwen layer index in checkpoint: {layer_index}")
                    self._layer_keys[layer_index].append(key)
            if any(not layer_keys for layer_keys in self._layer_keys):
                raise ValueError("Qwen checkpoint must contain all 50 MiniMax H3 text layers")
            if "model.embed_tokens.comfy_quant" not in keys:
                raise ValueError("Qwen checkpoint is missing its quantized token embedding")
            embedding_format = parse_quant_marker(handle.get_tensor("model.embed_tokens.comfy_quant")).get("format")
            if embedding_format != "int8_tensorwise":
                raise ValueError("Unexpected Qwen token embedding quantization metadata")
            embedding = handle.get_slice("model.embed_tokens.weight")
            if tuple(embedding.get_shape()) != (VOCAB_SIZE, HIDDEN_SIZE):
                raise ValueError("Qwen token embedding shape does not match MiniMax H3")
            if len([key for key in keys if key.endswith(".comfy_quant")]) != EXPECTED_QUANT_MARKERS:
                raise ValueError("Expected 350 NVFP4 linears and one INT8 token embedding")
            self.register_buffer("_embedding_qdata", handle.get_tensor("model.embed_tokens.weight"), persistent=False)
            self.register_buffer(
                "_embedding_scales", handle.get_tensor("model.embed_tokens.weight_scale"), persistent=False
            )

        from transformers import Qwen2Tokenizer

        self.tokenizer: Any | None = Qwen2Tokenizer.from_pretrained(str(self.tokenizer_path), local_files_only=True)
        self.tokenizer.add_special_tokens({"additional_special_tokens": list(MINIMAX_EXTRA_TOKENS)})
        self.current_layer: int | None = None
        self._loaded = True
        self._vision: H3VisionEncoder | None = None

    @property
    def vision(self) -> H3VisionEncoder:
        """The Qwen3-VL vision tower, created lazily on the first keyframe request."""
        if self._vision is None:
            self._vision = H3VisionEncoder(self.checkpoint, device=self.device)
        return self._vision

    # -- ComponentsManager surface ----------------------------------------

    def to(self, *args, **kwargs) -> "H3TextEncoder":
        """Follow the requested device; quantized layers are staged per call."""
        device = args[0] if args else kwargs.get("device", self.device)
        self.device = torch.device(device)
        if self._vision is not None:
            self._vision.to(self.device)
        return self

    def get_memory_footprint(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.buffers() if t is not None)

    def load(self, device: str | torch.device) -> "H3TextEncoder":
        """Select the execution device; layers stream from CPU on each encode."""
        self.device = torch.device(device)
        if self._vision is not None:
            self._vision.load(self.device)
        self._loaded = True
        return self

    def forward(self, prompt: str) -> dict[str, Any]:
        return self.encode(prompt)

    # -- encoding ----------------------------------------------------------

    def tokenize(self, prompt: str) -> torch.Tensor:
        if self.tokenizer is None:
            raise RuntimeError("Qwen3-VL tokenizer has been unloaded")
        token_ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        if token_ids.numel() == 0:
            token_ids = torch.tensor([151643], dtype=torch.long)
        return token_ids

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        import comfy_kitchen

        # The token embedding stays on host RAM; the ids may arrive on either
        # device (the fl2va presentation builds them on the execution device).
        ids = input_ids.reshape(-1).to(self._embedding_qdata.device)
        qrows = self._embedding_qdata[ids].to(self.device)
        scales = self._embedding_scales[ids].to(self.device)
        return comfy_kitchen.dequantize_int8_simple(qrows, scales).to(self.dtype).unsqueeze(0)

    def _load_layer(self, index: int) -> Qwen3VLLayer:
        prefix = f"model.layers.{index}."
        with safe_open(str(self.checkpoint), framework="pt", device="cpu") as handle:
            state = {key[len(prefix):]: handle.get_tensor(key) for key in self._layer_keys[index]}
        layer = Qwen3VLLayer(index, state)
        state.clear()
        return layer.to(self.device)

    def _rope_matrix(self, sequence: int) -> torch.Tensor:
        positions = torch.arange(sequence, device=self.device, dtype=torch.float32)
        dimensions = torch.arange(0, HEAD_DIM, 2, device=self.device, dtype=torch.float32)
        inverse_frequency = ROPE_THETA ** (-dimensions / HEAD_DIM)
        frequencies = positions[:, None] * inverse_frequency[None]
        angles = torch.cat((frequencies, frequencies), dim=-1)[None, None]
        cosine = angles.cos()
        sine = angles.sin()
        half = sine.shape[-1] // 2
        return torch.stack(
            (cosine[..., :half], -sine[..., half:], sine[..., :half], cosine[..., half:]),
            dim=-1,
        ).reshape(1, 1, sequence, half, 2, 2)

    def build_presentation(self, prompt: str, images: Sequence[torch.Tensor]):
        """Tokenize MiniMax-H3's fl2va presentation and run the vision tower.

        Presentation: ``"<Picture i>: " <|vision_start|> <image_pad>*N
        <|vision_end|>`` per keyframe, then the prompt verbatim.  Vision rows
        (the pads and both flanking markers) carry modality tag 0; text rows
        carry tag 1 — the same widening ComfyUI applies to ``embeds_info``.
        """
        if self.tokenizer is None:
            raise RuntimeError("Qwen3-VL tokenizer has been unloaded")
        merged, deepstack, grids = self.vision.encode(images)
        ids: list[int] = []
        tags: list[int] = []
        spans: list[tuple[int, int]] = []
        for index, grid in enumerate(grids):
            label = self.tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
            count = num_image_tokens(grid)
            ids += label + [VISION_START] + [IMAGE_PAD] * count + [VISION_END]
            tags += [TEXT_TAG] * len(label) + [VIDEO_TAG] * (count + 2)
            # The mrope spans and the injected-embedding mask cover the image
            # pads only: the flanking markers are ordinary text rows whose
            # rotary positions stay sequential (as in Qwen3-VL and ComfyUI).
            # After this line len(ids) sits past <|vision_end|>, so the first
            # pad is len(ids) - count - 1.
            spans.append((len(ids) - count - 1, count))
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids += prompt_ids
        tags += [TEXT_TAG] * len(prompt_ids)
        mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        for start, count in spans:
            mask[start:start + count] = True
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long, device=self.device),
            "token_tags": torch.tensor(tags, dtype=torch.long, device="cpu"),
            "spans": spans,
            "grids": grids,
            "merged": merged,
            "deepstack": deepstack,
            "mask": mask,
            "workflow": "fl2va",
        }

    def build_ref_presentation(self, prompt: str, ref_items: Sequence[dict[str, Any]]):
        """Tokenize MiniMax-H3's ref2va presentation and run the vision tower.

        ``ref_items`` is the ordered mix of references, exactly the
        ``minimax_ref_items`` list the node builds: images in slot order, then
        videos (each soundtrack's ``<Audio j>`` label emitted immediately
        before its ``<Video k>``), then standalone audio. Ordinals are 1-based
        per type, so the prompt refers to them as ``<Picture i>``,
        ``<Video k>`` / ``<Audio j>``. Every item is one of::

            {"type": "image", "data": [H, W, 3]}                       # one vision block
            {"type": "video", "data": [T, H, W, 3], "timestamps": [t]} # T/2 vision blocks
            {"type": "audio"}                                          # label only

        A video's frames arrive sampled at 2 fps; an odd count is repeat-padded
        (last frame + last timestamp duplicated) so every temporal patch holds
        two frames, and each 2-frame block is preceded by its midpoint
        timestamp ``"<T.T seconds>"``. Then the prompt verbatim (raw token ids,
        no chat template). Vision rows (pads + both flanking markers) carry
        modality tag 0; every other row is text (tag 1), the widening ComfyUI's
        ``token_tags_from_embeds_info`` applies.
        """
        if self.tokenizer is None:
            raise RuntimeError("Qwen3-VL tokenizer has been unloaded")
        # First pass: pair every video's frames into temporal blocks and run
        # the tower over all vision inputs at once, in presentation order.
        video_blocks: list[tuple[list[torch.Tensor], list[float]]] = []
        vision_inputs: list[torch.Tensor] = []
        for item in ref_items:
            if item["type"] == "image":
                vision_inputs.append(item["data"])
            elif item["type"] == "video":
                frames = item["data"]
                timestamps = item.get("timestamps")
                if timestamps is None:
                    timestamps = [i / 2.0 for i in range(frames.shape[0])]
                if frames.shape[0] % 2 == 1:  # repeat-pad to a temporal patch of 2
                    frames = torch.cat([frames, frames[-1:]], dim=0)
                    timestamps = list(timestamps) + [timestamps[-1]]
                pairs = [frames[index : index + 2] for index in range(0, frames.shape[0], 2)]
                video_blocks.append((pairs, list(timestamps)))
                vision_inputs.extend(pairs)
        merged, deepstack, grids = self.vision.encode(vision_inputs)

        ids: list[int] = []
        tags: list[int] = []
        spans: list[tuple[int, int]] = []
        counters = {"image": 0, "audio": 0, "video": 0}
        grid_cursor = block_cursor = 0
        for item in ref_items:
            kind = item["type"]
            counters[kind] += 1
            if kind == "audio":
                label = self.tokenizer(
                    f"<Audio {counters['audio']}>: ", add_special_tokens=False
                )["input_ids"]
                ids += label
                tags += [TEXT_TAG] * len(label)
                continue
            if kind == "image":
                label = self.tokenizer(
                    f"<Picture {counters['image']}>: ", add_special_tokens=False
                )["input_ids"]
            elif kind == "video":
                label = self.tokenizer(
                    f"<Video {counters['video']}>: ", add_special_tokens=False
                )["input_ids"]
            else:
                raise ValueError(f"Unknown MiniMax-H3 reference type {kind!r}")
            ids += label
            tags += [TEXT_TAG] * len(label)
            if kind == "image":
                count = num_image_tokens(grids[grid_cursor])
                grid_cursor += 1
                ids += [VISION_START] + [IMAGE_PAD] * count + [VISION_END]
                tags += [VIDEO_TAG] * (count + 2)
                # the mrope spans and the deepstack/mask rows cover the pads only
                spans.append((len(ids) - count - 1, count))
            else:
                pairs, timestamps = video_blocks[block_cursor]
                block_cursor += 1
                for index in range(len(pairs)):
                    count = num_image_tokens(grids[grid_cursor])
                    grid_cursor += 1
                    block_ts = (timestamps[2 * index] + timestamps[2 * index + 1]) / 2.0
                    stamp = self.tokenizer(
                        f"<{block_ts:.1f} seconds>", add_special_tokens=False
                    )["input_ids"]
                    ids += stamp + [VISION_START] + [IMAGE_PAD] * count + [VISION_END]
                    tags += [TEXT_TAG] * len(stamp) + [VIDEO_TAG] * (count + 2)
                    spans.append((len(ids) - count - 1, count))
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids += prompt_ids
        tags += [TEXT_TAG] * len(prompt_ids)
        mask = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        for start, count in spans:
            mask[start : start + count] = True
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long, device=self.device),
            "token_tags": torch.tensor(tags, dtype=torch.long, device="cpu"),
            "spans": spans,
            "grids": grids,
            "merged": merged,
            "deepstack": deepstack,
            "mask": mask,
            "workflow": "ref2va",
        }

    def _mrope_matrix(self, sequence: int, spans, grids) -> torch.Tensor:
        """Qwen3-VL interleaved MRoPE matrix for a presentation with images."""
        device = self.device
        position_ids = torch.zeros((3, sequence), device=device)
        if spans and spans[0][0] > 0:
            position_ids[:, :spans[0][0]] = torch.arange(spans[0][0], device=device)
        offset = 0
        for (start, size), grid in zip(spans, grids):
            t, h, w = (int(v) for v in grid[0].tolist())
            len_max = max(t, h, w) // 2
            end = start + size
            next_start = len_max + start
            position_ids[:, end:] = torch.arange(
                next_start + offset, next_start + (sequence - end) + offset, device=device
            )
            position_ids[0, start:end] = start + offset
            max_h = h // 2
            rows = torch.arange(start + offset, start + offset + max_h, device=device)
            position_ids[1, start:end] = rows.unsqueeze(1).repeat(1, math.ceil(size / max_h)).flatten()[:size]
            max_w = w // 2
            cols = torch.arange(start + offset, start + offset + max_w, device=device)
            position_ids[2, start:end] = cols.unsqueeze(0).repeat(math.ceil(size / max_w), 1).flatten()[:size]
            offset += len_max - size

        dimensions = torch.arange(0, HEAD_DIM, 2, device=device, dtype=torch.float32)
        inverse_frequency = ROPE_THETA ** (-dimensions / HEAD_DIM)
        freqs = position_ids[:, :, None] * inverse_frequency[None, None, :]
        interleaved = freqs[0].clone()
        for axis, offset_dim in ((1, 1), (2, 2)):
            length = MROPE_DIMS[axis] * 3
            interleaved[:, offset_dim:length:3] = freqs[axis][:, offset_dim:length:3]
        angles = torch.cat((interleaved, interleaved), dim=-1)[None, None]
        cosine, sine = angles.cos(), angles.sin()
        half = sine.shape[-1] // 2
        return torch.stack(
            (cosine[..., :half], -sine[..., half:], sine[..., :half], cosine[..., half:]),
            dim=-1,
        ).reshape(1, 1, sequence, half, 2, 2)

    @torch.inference_mode()
    def encode(
        self,
        prompt: str,
        images: Sequence[torch.Tensor] | None = None,
        ref_items: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not self._loaded or self.tokenizer is None:
            raise RuntimeError("Qwen3-VL encoder has been unloaded")
        if ref_items:
            presentation = self.build_ref_presentation(prompt, ref_items)
            if presentation["spans"]:
                return self.encode_ids(presentation["input_ids"], visual=presentation)
            # Audio-only references: their labels ride the sequence but no
            # vision block exists, so the presentation stays plain text.
            return self.encode_ids(presentation["input_ids"], workflow="ref2va")
        if images:
            presentation = self.build_presentation(prompt, images)
            return self.encode_ids(presentation["input_ids"], visual=presentation)
        return self.encode_ids(self.tokenize(prompt))

    @torch.inference_mode()
    def encode_ids(
        self,
        token_ids: torch.Tensor,
        visual: dict[str, Any] | None = None,
        workflow: str | None = None,
    ) -> dict[str, Any]:
        if not self._loaded:
            raise RuntimeError("Qwen3-VL encoder has been unloaded")
        with torch.inference_mode():
            hidden = self._embed(token_ids)
            if visual is not None:
                hidden[0, visual["mask"]] = torch.cat(visual["merged"], dim=0).to(hidden.dtype)
                rope_matrix = self._mrope_matrix(hidden.shape[1], visual["spans"], visual["grids"])
            else:
                rope_matrix = self._rope_matrix(hidden.shape[1])
            for index in range(NUM_LAYERS):
                self.current_layer = index
                layer = self._load_layer(index)
                hidden = layer(hidden, rope_matrix)
                if visual is not None and index < len(visual["deepstack"]):
                    # DeepStack: the vision blocks 8/16/24 features land on the
                    # decoder's first three layers (0/1/2), at the pad rows.
                    hidden[0, visual["mask"]] = hidden[0, visual["mask"]] + torch.cat(
                        visual["deepstack"][index], dim=0
                    ).to(hidden.dtype)
                del layer
            self.current_layer = None
            tags = visual["token_tags"] if visual is not None else torch.ones(
                hidden.shape[1], dtype=torch.long, device="cpu"
            )
            if visual is not None:
                resolved = workflow or visual.get("workflow", "fl2va")
            else:
                resolved = workflow or "t2va"
            return {
                "embeddings": hidden,
                "token_tags": tags,
                "input_ids": token_ids,
                "encoder": self.checkpoint.name,
                "quantization": "nvfp4_awq",
                "layers_executed": NUM_LAYERS,
                "workflow": resolved,
            }

    # -- lifecycle ---------------------------------------------------------

    def status(self) -> dict[str, Any]:
        allocated = 0
        if self.device.type == "cuda" and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(self.device)
        return {
            "checkpoint": str(self.checkpoint),
            "dtype": str(self.dtype),
            "device": str(self.device),
            "layers": NUM_LAYERS,
            "current_layer": self.current_layer,
            "gpu_allocated_bytes": allocated,
            "loaded": self._loaded,
        }

    def unload(self) -> None:
        """Release transient GPU state; keep the tokenizer and host embedding so
        a later stage can reuse the same component (imperative reload)."""
        self.current_layer = None
        self._loaded = True
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
