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
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from .config import DEFAULT_MODEL_ROOT, H3Config
from .quantization import NVFP4Linear, parse_quant_marker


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

    # -- ComponentsManager surface ----------------------------------------

    def to(self, *args, **kwargs) -> "H3TextEncoder":
        """Follow the requested device; quantized layers are staged per call."""
        device = args[0] if args else kwargs.get("device", self.device)
        self.device = torch.device(device)
        return self

    def get_memory_footprint(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.buffers() if t is not None)

    def load(self, device: str | torch.device) -> "H3TextEncoder":
        """Select the execution device; layers stream from CPU on each encode."""
        self.device = torch.device(device)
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

        ids = input_ids.reshape(-1)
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

    @torch.inference_mode()
    def encode(self, prompt: str) -> dict[str, Any]:
        if not self._loaded or self.tokenizer is None:
            raise RuntimeError("Qwen3-VL encoder has been unloaded")
        return self.encode_ids(self.tokenize(prompt))

    @torch.inference_mode()
    def encode_ids(self, token_ids: torch.Tensor) -> dict[str, Any]:
        if not self._loaded:
            raise RuntimeError("Qwen3-VL encoder has been unloaded")
        with torch.inference_mode():
            hidden = self._embed(token_ids)
            rope_matrix = self._rope_matrix(hidden.shape[1])
            for index in range(NUM_LAYERS):
                self.current_layer = index
                layer = self._load_layer(index)
                hidden = layer(hidden, rope_matrix)
                del layer
            self.current_layer = None
            return {
                "embeddings": hidden,
                "token_tags": torch.ones(hidden.shape[1], dtype=torch.long, device=hidden.device),
                "input_ids": token_ids,
                "encoder": self.checkpoint.name,
                "quantization": "nvfp4_awq",
                "layers_executed": NUM_LAYERS,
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
