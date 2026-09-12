"""PyTorch Profiler wrapper for operator-level and prefill-vs-decode bottleneck analysis."""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch.profiler import ProfilerActivity, profile


def profile_inference_call(
    fn: Callable[[], Any],
    device: torch.device | str = "cpu",
    top_k_ops: int = 15,
) -> dict[str, Any]:
    """Profile an inference callable with torch.profiler and extract top operators."""
    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    activities = [ProfilerActivity.CPU]
    if dev_type == "cuda" and torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, record_shapes=True, profile_memory=True) as prof:
        result = fn()

    key_averages = prof.key_averages()
    sorted_ops = sorted(
        key_averages,
        key=lambda evt: evt.cpu_time_total,
        reverse=True,
    )[:top_k_ops]

    top_ops = []
    for evt in sorted_ops:
        top_ops.append(
            {
                "op_name": evt.key,
                "count": int(evt.count),
                "cpu_time_total_ms": round(evt.cpu_time_total / 1000.0, 3),
                "self_cpu_time_ms": round(evt.self_cpu_time_total / 1000.0, 3),
                "cpu_memory_mb": round(evt.cpu_memory_usage / (1024**2), 3),
            }
        )

    total_cpu_ms = round(sum(evt.self_cpu_time_total for evt in key_averages) / 1000.0, 3)
    return {
        "total_self_cpu_ms": total_cpu_ms,
        "top_operators": top_ops,
        "result": result,
    }
