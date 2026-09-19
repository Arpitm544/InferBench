"""Experiment 2: Context Length Scaling (128, 256, 512, 1024 tokens)."""

from __future__ import annotations

from typing import Any

import torch

from inferbench.benchmarking.runner import BenchmarkRunner
from inferbench.config import InferBenchConfig, load_config, set_seed
from inferbench.inference.cached import generate_cached
from inferbench.model_loader import load_pytorch_model


def _make_prompt_of_length(tokenizer: Any, target_tokens: int) -> str:
    """Construct a deterministic text prompt that tokenizes to approximately target_tokens."""
    base_phrase = "Machine learning systems optimize matrix multiplication and attention kernels. "
    base_ids = tokenizer.encode(base_phrase, add_special_tokens=False)
    repeats = max(1, (target_tokens // len(base_ids)) + 2)
    full_ids = (base_ids * repeats)[:target_tokens]
    return tokenizer.decode(full_ids, skip_special_tokens=True)


def run_context_scaling(
    cfg: InferBenchConfig | None = None,
    repeats: int | None = None,
) -> dict[str, Any]:
    """Benchmark TTFT, decode latency, and memory across increasing context lengths."""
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

    for ctx_len in cfg.benchmark.context_lengths:
        prompt = _make_prompt_of_length(loaded.tokenizer, ctx_len)
        summary = runner.run_benchmark(
            name=f"ctx_{ctx_len}",
            fn=lambda p=prompt: generate_cached(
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
            extra_metadata={"target_context_tokens": ctx_len, "device": str(loaded.device)},
        )
        records.append(summary)
        if loaded.device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    json_path, csv_path = runner.save_results(
        "context_scaling",
        records,
        metadata={"model": cfg.model.name, "context_lengths": cfg.benchmark.context_lengths},
    )
    return {"records": records, "json_path": str(json_path), "csv_path": str(csv_path)}


if __name__ == "__main__":
    print(run_context_scaling())
