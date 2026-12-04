"""Quantized linear layers that run checkpoint-native packed weights.

The fixed checkpoints store quantized projections in their native packed format
with a per-layer ``comfy_quant`` JSON marker; nothing is dequantized at load
time. Each layer below keeps the packed tensors as non-persistent buffers (so
``.to(device)`` moves them) and dispatches the matching kernel on forward.
"""

from __future__ import annotations

import json
from typing import Any

import torch
from torch import nn


def parse_quant_marker(marker: torch.Tensor) -> dict[str, Any]:
    """Decode a ``comfy_quant`` marker tensor into its format dictionary."""
    try:
        return json.loads(bytes(marker.tolist()).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid quantization metadata") from exc


class QuantizedLinear(nn.Module):
    """Base for checkpoint-native quantized linears: buffers, footprint, offload."""

    def __init__(self) -> None:
        super().__init__()
        self.in_features: int = 0
        self.out_features: int = 0

    def _register_quant_buffers(self, tensors: dict[str, torch.Tensor | None]) -> None:
        for name, tensor in tensors.items():
            if tensor is not None:
                self.register_buffer(name, tensor.contiguous(), persistent=False)
            else:
                setattr(self, name, None)

    def get_memory_footprint(self) -> int:
        """Bytes of packed weights and scales, for ComponentsManager accounting."""
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in self.buffers()
            if tensor is not None
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError


class W4A8Linear(QuantizedLinear):
    """One checkpoint-native asym-W4A8 projection (4-bit weights, 8-bit activations).

    Weights stay packed two values per byte; group scales (fp8), channel
    scales, the 16-entry codebook and an optional bias ride along as buffers.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        group_scales: torch.Tensor,
        channel_scales: torch.Tensor,
        codebook: torch.Tensor | None,
        bias: torch.Tensor | None,
        *,
        in_features: int,
        quantization: dict[str, Any],
    ) -> None:
        super().__init__()
        if quantization.get("format") != "asym_w4a8_int8":
            raise ValueError(f"Unsupported packed linear format: {quantization.get('format')!r}")
        if weight.ndim != 2 or weight.shape[1] * 2 != in_features:
            raise ValueError("Packed W4A8 weight shape does not match in_features")
        if group_scales.shape[0] != weight.shape[0]:
            raise ValueError("W4A8 group scales do not match output channels")
        if channel_scales.shape != (weight.shape[0],):
            raise ValueError("W4A8 channel scales do not match output channels")

        self.in_features = in_features
        self.out_features = weight.shape[0]
        self.group_size = int(quantization.get("group_size", 16))
        self.convrot_groupsize = int(quantization.get("convrot_groupsize", 256))
        self.convrot = bool(quantization.get("convrot", False))
        if self.group_size < 1 or self.convrot_groupsize < 1:
            raise ValueError("W4A8 group sizes must be positive")
        self._register_quant_buffers(
            {
                "qdata": weight,
                "group_scales": group_scales,
                "channel_scales": channel_scales,
                "codebook": codebook,
                "bias": bias,
            }
        )

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        prefix: str,
        *,
        in_features: int,
    ) -> "W4A8Linear":
        """Build from a state dict carrying the per-layer ``comfy_quant`` marker."""
        prefix = prefix.rstrip(".")
        key = lambda name: f"{prefix}.{name}" if prefix else name

        def pop_required(name: str) -> torch.Tensor:
            tensor = state.pop(key(name), None)
            if tensor is None:
                raise ValueError(f"Missing W4A8 tensor {key(name)}")
            return tensor

        marker = state.pop(key("comfy_quant"), None)
        if marker is None:
            raise ValueError(f"Missing quantization metadata for {prefix or 'linear'}")
        return cls(
            pop_required("weight"),
            pop_required("weight_s_rel"),
            pop_required("weight_s_channel"),
            state.pop(key("weight_codebook"), None),
            state.pop(key("bias"), None),
            in_features=in_features,
            quantization=parse_quant_marker(marker),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        import comfy_kitchen

        if inputs.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features, got {inputs.shape[-1]}")
        if inputs.device.type != "cuda":
            raise RuntimeError(f"W4A8 kernel requires CUDA; weights are on {self.qdata.device}")
        input_shape = inputs.shape
        flattened = inputs.reshape(-1, self.in_features)
        output = comfy_kitchen.w4a8_int8_linear(
            flattened,
            self.qdata,
            self.group_scales,
            self.channel_scales,
            codebook=self.codebook,
            bias=self.bias,
            group_size=self.group_size,
            convrot_groupsize=self.convrot_groupsize,
            out_dtype=inputs.dtype,
        )
        return output.reshape(*input_shape[:-1], self.out_features)


class NVFP4Linear(QuantizedLinear):
    """The checkpoint's full-precision-matmul NVFP4 linear path (text encoder)."""

    def __init__(
        self,
        qdata: torch.Tensor,
        block_scales: torch.Tensor,
        tensor_scale: torch.Tensor,
        pre_quant_scale: torch.Tensor | None,
        bias: torch.Tensor | None,
        *,
        in_features: int,
        full_precision_matrix_mult: bool,
    ) -> None:
        super().__init__()
        if not full_precision_matrix_mult:
            raise ValueError("This NVFP4 path requires full_precision_matrix_mult=true")
        if qdata.ndim != 2 or qdata.shape[1] * 2 != in_features:
            raise ValueError("Packed NVFP4 weight shape does not match in_features")
        if block_scales.shape[0] != qdata.shape[0]:
            raise ValueError("NVFP4 block scales do not match output channels")
        if tensor_scale.numel() != 1:
            raise ValueError("NVFP4 tensor scale must be scalar")

        self.in_features = in_features
        self.out_features = qdata.shape[0]
        self._register_quant_buffers(
            {
                "qdata": qdata,
                "block_scales": block_scales,
                "tensor_scale": tensor_scale.reshape(()),
                "pre_quant_scale": pre_quant_scale,
                "bias": bias,
            }
        )

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        prefix: str,
        *,
        in_features: int,
    ) -> "NVFP4Linear":
        prefix = prefix.rstrip(".")
        key = lambda name: f"{prefix}.{name}" if prefix else name

        def pop_required(name: str) -> torch.Tensor:
            tensor = state.pop(key(name), None)
            if tensor is None:
                raise ValueError(f"Missing NVFP4 tensor {key(name)}")
            return tensor

        marker = state.pop(key("comfy_quant"), None)
        if marker is None:
            raise ValueError(f"Missing quantization metadata for {prefix or 'linear'}")
        quantization = parse_quant_marker(marker)
        if quantization.get("format") != "nvfp4":
            raise ValueError(f"Expected NVFP4 weights for {prefix or 'linear'}")
        return cls(
            pop_required("weight"),
            pop_required("weight_scale"),
            pop_required("weight_scale_2"),
            state.pop(key("pre_quant_scale"), None),
            state.pop(key("bias"), None),
            in_features=in_features,
            full_precision_matrix_mult=bool(quantization.get("full_precision_matrix_mult", False)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        import comfy_kitchen

        if inputs.shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features, got {inputs.shape[-1]}")
        if inputs.device.type != "cuda":
            raise RuntimeError(f"NVFP4 kernel requires CUDA; weights are on {self.qdata.device}")
        if self.pre_quant_scale is not None:
            inputs = inputs * self.pre_quant_scale.to(dtype=inputs.dtype)
        weight = comfy_kitchen.dequantize_nvfp4(
            self.qdata,
            self.tensor_scale,
            self.block_scales,
            output_type=inputs.dtype,
        )
        bias = self.bias.to(dtype=inputs.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(inputs, weight, bias)


class Int8ConvRotLinear(QuantizedLinear):
    """One checkpoint-native int8-tensorwise (with optional convrot) linear."""

    def __init__(
        self,
        qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        in_features: int,
        quantization: dict[str, Any],
    ) -> None:
        super().__init__()
        if quantization.get("format") != "int8_tensorwise":
            raise ValueError(f"Unsupported INT8 linear format: {quantization.get('format')!r}")
        if qdata.ndim != 2 or qdata.shape[1] != in_features:
            raise ValueError("INT8 weight shape does not match in_features")
        if qdata.dtype != torch.int8:
            raise ValueError(f"Expected int8 weight tensor, got {qdata.dtype}")

        self.in_features = in_features
        self.out_features = qdata.shape[0]
        self.convrot = bool(quantization.get("convrot", False))
        self.convrot_groupsize = int(quantization.get("convrot_groupsize", 256))
        if self.convrot_groupsize < 1:
            raise ValueError("INT8 convrot_groupsize must be positive")
        if weight_scale.numel() not in (1, qdata.shape[0]):
            raise ValueError("INT8 weight_scale shape does not match output channels")
        self._register_quant_buffers({"qdata": qdata, "weight_scale": weight_scale.float(), "bias": bias})

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, torch.Tensor],
        prefix: str,
        *,
        in_features: int,
    ) -> "Int8ConvRotLinear":
        prefix = prefix.rstrip(".")
        key = lambda name: f"{prefix}.{name}" if prefix else name

        marker = state.pop(key("comfy_quant"), None)
        if marker is None:
            raise ValueError(f"Missing quantization metadata for {prefix or 'linear'}")
        weight = state.pop(key("weight"), None)
        if weight is None:
            raise ValueError(f"Missing INT8 weight {key('weight')}")
        weight_scale = state.pop(key("weight_scale"), None)
        if weight_scale is None:
            weight_scale = torch.ones((), dtype=torch.float32)
        return cls(
            weight,
            weight_scale,
            state.pop(key("bias"), None),
            in_features=in_features,
            quantization=parse_quant_marker(marker),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        input_act: str | None = None,
        input_act_weight: torch.Tensor | None = None,
        input_act_eps: float = 0.0,
        residual: torch.Tensor | None = None,
        residual_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import comfy_kitchen

        expected_in = self.in_features * 2 if input_act == "swiglu" else self.in_features
        if inputs.shape[-1] != expected_in:
            raise ValueError(f"Expected {expected_in} input features, got {inputs.shape[-1]}")
        if inputs.device.type != "cuda":
            raise RuntimeError(f"INT8 convrot kernel requires CUDA; weights are on {self.qdata.device}")
        input_shape = inputs.shape
        flattened = inputs.reshape(-1, expected_in)
        residual_2d = residual.reshape(-1, self.out_features) if residual is not None else None
        bias = self.bias.to(dtype=inputs.dtype) if self.bias is not None else None
        act_weight = (
            input_act_weight.to(device=inputs.device, dtype=inputs.dtype)
            if input_act_weight is not None
            else None
        )
        res_scale = (
            residual_scale.to(device=inputs.device, dtype=inputs.dtype)
            if residual_scale is not None
            else None
        )
        output = comfy_kitchen.int8_linear(
            flattened,
            self.qdata,
            self.weight_scale,
            bias=bias,
            out_dtype=inputs.dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
            input_act=input_act,
            input_act_weight=act_weight,
            input_act_eps=input_act_eps,
            residual=residual_2d,
            residual_scale=res_scale,
        )
        return output.reshape(*input_shape[:-1], self.out_features)