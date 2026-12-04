"""Block streaming residency for the 50-block transformer.

Blocks live on CPU with pinned staging; a configurable window (typically one
active + one prefetched block) sits on the GPU. Blocks whose tensors are still
packed in the checkpoint are materialized on stage and released on eviction, so
RAM holds the checkpoint file, not channel-resident blocks.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from contextlib import contextmanager
from typing import Iterator, Sequence

import torch
from torch import nn


class BlockResidency:
    """Keep blocks on CPU except for the active/prefetch window on device."""

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        device: str | torch.device = "cpu",
        resident_blocks: int = 1,
        pin_memory: bool = True,
        asynchronous: bool = True,
    ) -> None:
        if resident_blocks < 1:
            raise ValueError("resident_blocks must be at least 1")
        self.blocks = list(blocks)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA block residency requested but CUDA is unavailable")
        self.resident_blocks = resident_blocks
        self.pin_memory = bool(pin_memory and self.device.type == "cuda")
        self.asynchronous = bool(asynchronous and self.device.type == "cuda")
        self._resident: OrderedDict[int, nn.Module] = OrderedDict()
        self._active: set[int] = set()
        self._pending: set[int] = set()
        self._lock = threading.RLock()
        self._transfer_stream = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        for block in self.blocks:
            block.to("cpu")
            if self.pin_memory:
                self._pin_module(block)

    def _pin_module(self, module: nn.Module) -> None:
        tensors = list(module.parameters(recurse=True)) + list(module.buffers(recurse=True))
        for tensor in tensors:
            if tensor.device.type == "cpu" and not tensor.is_pinned():
                try:
                    tensor.data = tensor.data.pin_memory()
                except RuntimeError:
                    # Pinning is an optimization, not a precondition for correctness.
                    self.pin_memory = False
                    return

    def _move_in(self, index: int) -> nn.Module:
        if index < 0 or index >= len(self.blocks):
            raise IndexError(f"Block index {index} is out of range")
        module = self.blocks[index]
        if index not in self._resident:
            load_native = getattr(module, "load_native_state", None)
            if callable(load_native) and getattr(module, "store", None) is not None:
                load_native()
                if self.pin_memory:
                    self._pin_module(module)
            if self.asynchronous:
                current = torch.cuda.current_stream(self.device)
                self._transfer_stream.wait_stream(current)
                with torch.cuda.stream(self._transfer_stream):
                    module.to(self.device, non_blocking=True)
                self._pending.add(index)
            else:
                module.to(self.device)
            self._resident[index] = module
        else:
            self._resident.move_to_end(index)
        return module

    def _move_out(self, index: int) -> None:
        module = self._resident.pop(index, None)
        if module is not None:
            if index in self._pending and self._transfer_stream is not None:
                self._transfer_stream.synchronize()
                self._pending.discard(index)
            module.to("cpu")
            release = getattr(module, "release_native_state", None)
            if callable(release):
                release()

    def _wait_until_ready(self, index: int) -> None:
        if index in self._pending and self._transfer_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._transfer_stream)
            self._pending.discard(index)

    def _trim(self, protected: set[int] | None = None) -> None:
        protected = protected or set()
        while len(self._resident) > self.resident_blocks:
            victim = next((idx for idx in self._resident if idx not in protected), None)
            if victim is None:
                break
            self._move_out(victim)

    def prefetch(self, index: int) -> None:
        """Stage a block before it is needed; evict the oldest unprotected block."""
        with self._lock:
            if index not in self._resident and len(self._active) >= self.resident_blocks:
                return
            self._move_in(index)
            self._trim(protected=self._active | {index})

    @contextmanager
    def use(self, index: int) -> Iterator[nn.Module]:
        """Make a block resident for a forward call and offload it afterwards."""
        with self._lock:
            block = self._move_in(index)
            self._active.add(index)
            self._trim(protected=self._active)
            self._wait_until_ready(index)
        try:
            yield block
        finally:
            with self._lock:
                if self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()
                self._active.discard(index)
                self._move_out(index)
                self._trim(protected=self._active)

    def resident_indices(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._resident.keys())

    def status(self) -> dict[str, object]:
        allocated = reserved = 0
        if self.device.type == "cuda" and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(self.device)
            reserved = torch.cuda.memory_reserved(self.device)
        return {
            "device": str(self.device),
            "resident_blocks": list(self.resident_indices()),
            "resident_count": len(self._resident),
            "capacity": self.resident_blocks,
            "gpu_allocated_bytes": allocated,
            "gpu_reserved_bytes": reserved,
            "pinned_cpu_memory": self.pin_memory,
            "asynchronous_transfers": self.asynchronous,
        }

    def unload(self) -> None:
        """Return every staged block to CPU and release the transient CUDA cache."""
        with self._lock:
            for index in list(self._resident):
                self._move_out(index)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()