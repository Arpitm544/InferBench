"""Process and device memory monitoring utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass

import psutil
import torch


def get_process_rss_mb() -> float:
    """Return current process Resident Set Size (RSS) in MiB."""
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024**2)


def get_device_allocated_mb(device: torch.device | str) -> float:
    """Return current device-allocated memory in MiB (CUDA/MPS/CPU RSS)."""
    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    if dev_type == "cuda" and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024**2)
    if dev_type == "mps" and torch.backends.mps.is_available():
        if hasattr(torch.mps, "current_allocated_memory"):
            return torch.mps.current_allocated_memory() / (1024**2)
    return get_process_rss_mb()


def reset_device_peak_memory(device: torch.device | str) -> None:
    """Reset peak device memory counters where supported."""
    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif dev_type == "mps" and torch.backends.mps.is_available():
        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()


@dataclass
class MemorySnapshot:
    rss_before_mb: float
    rss_after_mb: float
    device_before_mb: float
    device_after_mb: float
    peak_mb: float


class MemoryTracker:
    """Context manager to measure process RSS and accelerator memory around an inference call."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = device
        self.snapshot: MemorySnapshot | None = None
        self._rss_before = 0.0
        self._dev_before = 0.0

    def __enter__(self) -> MemoryTracker:
        reset_device_peak_memory(self.device)
        self._rss_before = get_process_rss_mb()
        self._dev_before = get_device_allocated_mb(self.device)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        rss_after = get_process_rss_mb()
        dev_after = get_device_allocated_mb(self.device)
        peak = max(self._rss_before, rss_after, dev_after)
        self.snapshot = MemorySnapshot(
            rss_before_mb=round(self._rss_before, 2),
            rss_after_mb=round(rss_after, 2),
            device_before_mb=round(self._dev_before, 2),
            device_after_mb=round(dev_after, 2),
            peak_mb=round(peak, 2),
        )
