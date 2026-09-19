"""Experiment 1: KV Cache Comparison (Disabled vs Enabled)."""

from __future__ import annotations

from typing import Any

from inferbench.benchmarking.metrics import compute_speedup
from inferbench.benchmarking.runner import BenchmarkRunner
from inferbench.config import InferBenchConfig, load_config, set_seed
from inferbench.evaluation.correctness import validate_cache_equivalence
from inferbench.inference.baseline import generate_baseline
from inferbench.inference.cached import generate_cached
from inferbench.model_loader import load_pytorch_model


def run_cache_comparison(
    cfg: InferBenchConfig | None = None,
    repeats: int | None = None,
) -> dict[str, Any]:
    """Compare uncached baseline vs KV-cached autoregressive generation."""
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
    prompt = cfg.benchmark.prompt
    max_new_tokens = cfg.benchmark.max_new_tokens

    baseline_summary = runner.run_benchmark(
        name="no_cache",
        fn=lambda: generate_baseline(
            loaded.model,
            loaded.tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            max_context_length=cfg.model.max_context_length,
        ),
        device=loaded.device,
        warmup_runs=cfg.benchmark.warmup_runs,
        repeats=n_repeats,
        extra_metadata={"kv_cache": False, "device": str(loaded.device), "dtype": str(loaded.dtype)},
    )

    cached_summary = runner.run_benchmark(
        name="kv_cache",
        fn=lambda: generate_cached(
            loaded.model,
            loaded.tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            max_context_length=cfg.model.max_context_length,
        ),
        device=loaded.device,
        warmup_runs=cfg.benchmark.warmup_runs,
        repeats=n_repeats,
        extra_metadata={"kv_cache": True, "device": str(loaded.device), "dtype": str(loaded.dtype)},
    )

    speedup = compute_speedup(
        baseline_summary["mean_latency_ms"],
        cached_summary["mean_latency_ms"],
    )
    baseline_summary["speedup"] = 1.0
    cached_summary["speedup"] = round(speedup, 3)

    equivalence = validate_cache_equivalence(
        loaded.model,
        loaded.tokenizer,
        prompt,
        max_new_tokens=min(16, max_new_tokens),
    )

    records = [baseline_summary, cached_summary]
    json_path, csv_path = runner.save_results(
        "cache_comparison",
        records,
        metadata={
            "model": cfg.model.name,
            "load_time_s": round(loaded.load_time_s, 3),
            "param_stats": loaded.param_stats,
            "correctness": {
                "agreement_rate": equivalence["agreement_rate"],
                "max_logit_diff": equivalence["max_logit_diff"],
                "min_logit_cosine": equivalence["min_logit_cosine"],
            },
        },
    )
    return {"records": records, "json_path": str(json_path), "csv_path": str(csv_path)}


if __name__ == "__main__":
    print(run_cache_comparison())
