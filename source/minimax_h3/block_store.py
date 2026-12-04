"""Lazy, header-first access to a packed checkpoint.

Only the safetensors header is parsed up front; tensors are read per block (or
one-off) when the streaming engine stages them, in their native dtypes. The
diffusion store maps `blocks.N.*` keys to a per-block state dict and everything
else to the global state the transformer's dense modules consume.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
from safetensors import safe_open


@dataclass(frozen=True)
class TensorDescriptor:
    key: str
    shape: tuple[int, ...]
    dtype: str


class BlockStore:
    """Header-indexed safetensors reader; data tensors stay on CPU until staged."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.path}")
        with safe_open(str(self.path), framework="pt", device="cpu") as handle:
            self.metadata: dict = handle.metadata() or {}
            self.descriptors = {
                key: TensorDescriptor(key, tuple(handle.get_slice(key).get_shape()), str(handle.get_slice(key).get_dtype()))
                for key in handle.keys()
            }
        self.block_keys: dict[int, list[str]] = {}
        self.global_keys: list[str] = []
        pattern = self._block_pattern()
        for key in self.descriptors:
            match = pattern.match(key)
            if match:
                self.block_keys.setdefault(int(match.group(1)), []).append(key)
            else:
                self.global_keys.append(key)

    def _block_pattern(self) -> re.Pattern:
        raise NotImplementedError

    def block_state(self, index: int) -> dict[str, torch.Tensor]:
        if index not in self.block_keys:
            raise KeyError(f"No checkpoint tensors found for block {index}")
        with safe_open(str(self.path), framework="pt", device="cpu") as handle:
            return {key: handle.get_tensor(key) for key in self.block_keys[index]}

    def tensor(self, key: str) -> torch.Tensor:
        if key not in self.descriptors:
            raise KeyError(key)
        with safe_open(str(self.path), framework="pt", device="cpu") as handle:
            return handle.get_tensor(key)

    def global_state(self) -> dict[str, torch.Tensor]:
        with safe_open(str(self.path), framework="pt", device="cpu") as handle:
            return {key: handle.get_tensor(key) for key in self.global_keys}

    def block_indices(self) -> list[int]:
        return sorted(self.block_keys)

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [key for key in self.descriptors if key.startswith(prefix)]

    def iter_keys(self) -> Iterator[str]:
        return iter(self.descriptors)

    def __contains__(self, key: str) -> bool:
        return key in self.descriptors

    def __len__(self) -> int:
        return len(self.descriptors)


class H3BlockStore(BlockStore):
    """`blocks.N.*` -> block state; everything else -> global state."""

    def _block_pattern(self) -> re.Pattern:
        return re.compile(r"^blocks\.(\d+)\.")

    def global_state(self) -> dict[str, torch.Tensor]:
        state = super().global_state()
        # The text refiner keeps its own block numbering under `token_refiner.blocks.N`;
        # those are global (never streamed), so nothing to strip here — the transformer
        # loader consumes them by prefix.
        return state