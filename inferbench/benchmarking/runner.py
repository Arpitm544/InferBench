"""Reusable benchmark runner with warmup, repeated trials, and JSON/CSV export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch

from inferbench.benchmarking.memory import MemoryTracker
from inferbench.benchmarking.metrics import RunMetrics, aggregate_runs, compute_run_metrics
from inferbench.config import collect_hardware_info


class BenchmarkRunner:
    """Executes warmup and repeated inference trials, aggregating metrics and saving artifacts."""

    def __init__(self, results_dir: str | Path = "results") -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.hardware_info = collect_hardware_info()

    def run_benchmark(
        self,
        name: str,
        fn: Callable[[], Any],
        device: torch.device | str = "cpu",
        warmup_runs: int = 2,
        repeats: int = 5,
        batch_size: int = 1,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute `warmup_runs` followed by `repeats` timed executions of `fn`."""
        for _ in range(warmup_runs):
            fn()

        runs: list[RunMetrics] = []
        for _ in range(repeats):
            with MemoryTracker(device=device) as tracker:
                res = fn()

            peak_mem = (
                getattr(res, "peak_memory_mb", 0.0)
                or (tracker.snapshot.peak_mb if tracker.snapshot else 0.0)
            )
            kv_bytes = getattr(res, "kv_cache_memory_bytes", 0)
            runs.append(
                compute_run_metrics(
                    token_times_s=res.token_times_s,
                    total_time_s=res.total_time_s,
                    generated_tokens=res.generated_tokens,
                    prompt_tokens=res.prompt_tokens,
                    batch_size=batch_size,
                    peak_memory_mb=peak_mem,
                    kv_cache_memory_bytes=kv_bytes,
                )
            )

        summary = aggregate_runs(runs)
        summary["name"] = name
        summary["batch_size"] = batch_size
        if extra_metadata:
            summary.update(extra_metadata)
        return summary

    def save_results(
        self,
        experiment_name: str,
        records: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Path, Path]:
        """Save benchmark records as both JSON (with hardware metadata) and CSV."""
        json_path = self.results_dir / f"{experiment_name}.json"
        csv_path = self.results_dir / f"{experiment_name}.csv"

        payload = {
            "experiment": experiment_name,
            "hardware": self.hardware_info,
            "metadata": metadata or {},
            "results": records,
        }
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        df = pd.DataFrame(records)
        df.to_csv(csv_path, index=False)
        return json_path, csv_path
