"""Experiment 3: Quantization Comparison (FP16, INT8, INT4 via MLX + PyTorch INT8 audit)."""

from __future__ import annotations

from typing import Any

from inferbench.benchmarking.runner import BenchmarkRunner
from inferbench.config import InferBenchConfig, load_config, set_seed
from inferbench.evaluation.dataset import build_token_chunks, load_wikitext2
from inferbench.model_loader import load_pytorch_model
from inferbench.optimization.mlx_backend import (
    compute_mlx_perplexity,
    generate_mlx,
    is_mlx_available,
    load_mlx_model,
)
from inferbench.optimization.quantization import audit_model_int8_quantization


def run_quantization_comparison(
    cfg: InferBenchConfig | None = None,
    repeats: int | None = None,
) -> dict[str, Any]:
    """Compare FP16, INT8, and INT4 within MLX plus manual PyTorch INT8 error audit."""
    cfg = cfg or load_config()
    set_seed(cfg.seed)
    n_repeats = repeats if repeats is not None else cfg.benchmark.repeats
    runner = BenchmarkRunner(results_dir=cfg.paths.results_dir)

    # 1. Manual PyTorch INT8 reconstruction error audit
    pt_loaded = load_pytorch_model(
        model_name=cfg.model.name,
        revision=cfg.model.revision,
        device="cpu",
        dtype="float32",
    )
    int8_audit = audit_model_int8_quantization(pt_loaded.model)
    del pt_loaded

    records: list[dict[str, Any]] = []
    if not is_mlx_available():
        raise RuntimeError("Apple MLX Metal backend is required for MLX quantization comparison.")

    texts = load_wikitext2(split=cfg.evaluation.split, max_samples=cfg.evaluation.max_samples)

    for precision in cfg.benchmark.quantization_precisions:
        handle = load_mlx_model(
            model_name=cfg.model.name,
            precision=precision,
            group_size=64,
            revision=cfg.model.revision,
        )
        chunks = build_token_chunks(
            texts,
            handle.tokenizer,
            max_length=cfg.evaluation.max_length,
            stride=cfg.evaluation.stride,
        )
        ppl_stats = compute_mlx_perplexity(handle, chunks)

        summary = runner.run_benchmark(
            name=f"mlx_{precision}",
            fn=lambda h=handle: generate_mlx(
                h,
                cfg.benchmark.prompt,
                max_new_tokens=cfg.benchmark.max_new_tokens,
                temperature=0.0,
            ),
            device="cpu",
            warmup_runs=cfg.benchmark.warmup_runs,
            repeats=n_repeats,
            extra_metadata={
                "precision": precision.upper(),
                "backend": "mlx",
                "load_time_s": round(handle.load_time_s, 3),
                "param_memory_mb": handle.param_memory_mb,
                "perplexity": round(ppl_stats["perplexity"], 4),
                "mean_cross_entropy": round(ppl_stats["mean_cross_entropy"], 4),
            },
        )
        records.append(summary)
        del handle

    json_path, csv_path = runner.save_results(
        "quantization_comparison",
        records,
        metadata={
            "model": cfg.model.name,
            "backend": "mlx",
            "pytorch_int8_audit": int8_audit["summary"],
        },
    )
    return {
        "records": records,
        "pytorch_int8_audit": int8_audit["summary"],
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


if __name__ == "__main__":
    print(run_quantization_comparison())
