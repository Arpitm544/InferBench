"""Experiment 4: Batch Size Scaling (1, 2, 4, 8)."""

from __future__ import annotations

from typing import Any

import torch

from inferbench.benchmarking.runner import BenchmarkRunner
from inferbench.config import InferBenchConfig, load_config, set_seed
from inferbench.inference.cached import generate_cached
from inferbench.model_loader import load_pytorch_model


def run_batch_scaling(
    cfg: InferBenchConfig | None = None,
    repeats: int | None = None,
) -> dict[str, Any]:
    """Benchmark throughput, latency, and memory across batch sizes [1, 2, 4, 8]."""
    cfg = cfg or load_config()
    set_seed(cfg.seed)
    n_repeats = repeats if repeats is not None else cfg.benchmark.repeats

    loaded = load_pytorch_model(
        model_name=cfg.model.name,
        revision=cfg.model.revision,
        device=cfg.model.device,
        dtype=cfg.model.dtype,
    )
    runner = BenchmarkRunner(results_dir=cfg.paths.results_dir)
    records: list[dict[str, Any]] = []

    for bs in cfg.benchmark.batch_sizes:
        prompts = [cfg.benchmark.prompt] * bs
        summary = runner.run_benchmark(
            name=f"batch_{bs}",
            fn=lambda p=prompts: generate_cached(
                loaded.model,
                loaded.tokenizer,
                p,
                max_new_tokens=32,
                do_sample=False,
                max_context_length=cfg.model.max_context_length,
            ),
            device=loaded.device,
            warmup_runs=1,
            repeats=n_repeats,
            batch_size=bs,
            extra_metadata={"device": str(loaded.device)},
        )
        records.append(summary)
        if loaded.device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    json_path, csv_path = runner.save_results(
        "batch_scaling",
        records,
        metadata={"model": cfg.model.name, "batch_sizes": cfg.benchmark.batch_sizes},
    )
    return {"records": records, "json_path": str(json_path), "csv_path": str(csv_path)}


if __name__ == "__main__":
    print(run_batch_scaling())
