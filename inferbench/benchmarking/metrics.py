"""Performance metric computations and statistical aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RunMetrics:
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float
    throughput_tok_s: float
    generated_tokens: int
    prompt_tokens: int
    peak_memory_mb: float
    kv_cache_memory_mb: float = 0.0


def compute_run_metrics(
    token_times_s: list[float],
    total_time_s: float,
    generated_tokens: int,
    prompt_tokens: int,
    batch_size: int = 1,
    peak_memory_mb: float = 0.0,
    kv_cache_memory_bytes: int = 0,
) -> RunMetrics:
    """Compute TTFT, TPOT, total latency, and throughput for a single inference run."""
    if total_time_s <= 0.0:
        raise ValueError(f"total_time_s must be positive, got {total_time_s}.")
    if generated_tokens < 0:
        raise ValueError(f"generated_tokens must be non-negative, got {generated_tokens}.")

    ttft_s = token_times_s[0] if token_times_s else 0.0
    if len(token_times_s) > 1:
        decode_times = token_times_s[1:]
        tpot_s = sum(decode_times) / len(decode_times)
    else:
        tpot_s = 0.0

    total_generated = generated_tokens * batch_size
    throughput = total_generated / total_time_s if total_generated > 0 else 0.0

    return RunMetrics(
        ttft_ms=ttft_s * 1000.0,
        tpot_ms=tpot_s * 1000.0,
        total_latency_ms=total_time_s * 1000.0,
        throughput_tok_s=throughput,
        generated_tokens=total_generated,
        prompt_tokens=prompt_tokens * batch_size,
        peak_memory_mb=peak_memory_mb,
        kv_cache_memory_mb=kv_cache_memory_bytes / (1024**2),
    )


def compute_speedup(baseline_latency_ms: float, optimized_latency_ms: float) -> float:
    """Compute speedup ratio (baseline / optimized)."""
    if optimized_latency_ms <= 0.0:
        raise ValueError(f"optimized_latency_ms must be positive, got {optimized_latency_ms}.")
    return baseline_latency_ms / optimized_latency_ms


def aggregate_runs(runs: list[RunMetrics]) -> dict[str, Any]:
    """Aggregate repeated benchmark runs into mean, P50, P95, and peak memory."""
    if not runs:
        raise ValueError("Cannot aggregate an empty list of RunMetrics.")

    latencies = np.array([r.total_latency_ms for r in runs], dtype=np.float64)
    ttfts = np.array([r.ttft_ms for r in runs], dtype=np.float64)
    tpots = np.array([r.tpot_ms for r in runs], dtype=np.float64)
    throughputs = np.array([r.throughput_tok_s for r in runs], dtype=np.float64)
    memories = np.array([r.peak_memory_mb for r in runs], dtype=np.float64)
    kv_mems = np.array([r.kv_cache_memory_mb for r in runs], dtype=np.float64)

    return {
        "repeats": len(runs),
        "ttft_ms": round(float(np.mean(ttfts)), 3),
        "tpot_ms": round(float(np.mean(tpots)), 3),
        "mean_latency_ms": round(float(np.mean(latencies)), 3),
        "std_latency_ms": round(float(np.std(latencies)), 3),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        "throughput_tok_s": round(float(np.mean(throughputs)), 3),
        "peak_memory_mb": round(float(np.max(memories)), 2),
        "kv_cache_memory_mb": round(float(np.mean(kv_mems)), 3),
        "generated_tokens": runs[0].generated_tokens,
        "prompt_tokens": runs[0].prompt_tokens,
    }
