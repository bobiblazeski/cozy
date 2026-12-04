"""Portable NumPy archives for stage outputs and resumable sampling checkpoints.

Tensors are stored as independent arrays with a JSON manifest, so a saved
conditioning bundle or denoising checkpoint can be inspected without pickle and
loaded by a later process.  This mirrors the donor runtime's artifact format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SUPPORTED_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
]
_SUPPORTED_DTYPES.extend(
    getattr(torch, name) for name in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, name)
)
_TORCH_DTYPES = {str(dtype): dtype for dtype in _SUPPORTED_DTYPES}


def _to_numpy(tensor: torch.Tensor) -> tuple[np.ndarray, str]:
    tensor = tensor.detach().cpu().contiguous()
    dtype_name = str(tensor.dtype)
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.uint16).numpy(), dtype_name
    if "float8" in dtype_name:
        return tensor.view(torch.uint8).numpy(), dtype_name
    try:
        return tensor.numpy(), dtype_name
    except TypeError as exc:  # pragma: no cover - defensive
        raise TypeError(f"Cannot serialize tensor dtype {tensor.dtype}") from exc


def _from_numpy(array: np.ndarray, dtype_name: str) -> torch.Tensor:
    if dtype_name not in _TORCH_DTYPES:
        raise ValueError(f"Unsupported tensor dtype in archive: {dtype_name}")
    tensor = torch.from_numpy(np.array(array, copy=True))
    dtype = _TORCH_DTYPES[dtype_name]
    if dtype == torch.bfloat16 or "float8" in dtype_name:
        return tensor.view(dtype)
    return tensor.to(dtype=dtype)


def _encode_tree(value: Any, arrays: dict[str, np.ndarray], path: str = "root") -> Any:
    if isinstance(value, torch.Tensor):
        key = f"tensor_{len(arrays):05d}"
        arrays[key], dtype = _to_numpy(value)
        return {"__tensor__": key, "dtype": dtype, "shape": list(value.shape)}
    if isinstance(value, dict):
        return {"__dict__": [[str(k), _encode_tree(v, arrays, f"{path}.{k}")] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"__tuple__": [_encode_tree(v, arrays, path) for v in value]}
    if isinstance(value, list):
        return {"__list__": [_encode_tree(v, arrays, path) for v in value]}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported metadata value at {path}: {type(value).__name__}")


def _decode_tree(value: Any, archive: Any) -> Any:
    if isinstance(value, list):
        return [_decode_tree(v, archive) for v in value]
    if isinstance(value, dict):
        if "__tensor__" in value:
            tensor = _from_numpy(archive[value["__tensor__"]], value["dtype"])
            if list(tensor.shape) != value["shape"]:
                raise ValueError(f"Corrupt tensor shape for {value['__tensor__']}")
            return tensor
        if "__dict__" in value:
            return {k: _decode_tree(v, archive) for k, v in value["__dict__"]}
        if "__tuple__" in value:
            return tuple(_decode_tree(v, archive) for v in value["__tuple__"])
        if "__list__" in value:
            return [_decode_tree(v, archive) for v in value["__list__"]]
    return value


def save_tensor_bundle(path: str | Path, payload: dict[str, Any]) -> Path:
    """Persist nested tensors and JSON-compatible metadata in one portable file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    tree = _encode_tree(payload, arrays)
    arrays["manifest_json"] = np.frombuffer(
        json.dumps(tree, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        dtype=np.uint8,
    )
    with path.open("wb") as stream:
        np.savez(stream, **arrays)
    return path


def load_tensor_bundle(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    with np.load(Path(path), allow_pickle=False) as archive:
        manifest = json.loads(archive["manifest_json"].tobytes().decode("utf-8"))
        result = _decode_tree(manifest, archive)
    return _map_tensors(result, torch.device(map_location))


def _map_tensors(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _map_tensors(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_map_tensors(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_map_tensors(v, device) for v in value)
    return value


def save_named_artifact(directory: str | Path, name: str, **values: Any) -> Path:
    safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in name).strip("._")
    if not safe_name:
        raise ValueError("Artifact name must contain at least one safe character")
    return save_tensor_bundle(Path(directory) / f"{safe_name}.npz", values)
