"""Experiment 5: Numerical Stability (Naive vs Stable Operations)."""

from __future__ import annotations

from typing import Any

import torch

from inferbench.benchmarking.runner import BenchmarkRunner
from inferbench.config import InferBenchConfig, load_config, set_seed
from inferbench.optimization.numerical import naive_softmax, stable_softmax
from inferbench.optimization.quantization import dequantize_int8, quantize_int8


def run_numerical_stability(
    cfg: InferBenchConfig | None = None,
) -> dict[str, Any]:
    """Compare naive vs numerically stable softmax and zero-scale quantization guards."""
    cfg = cfg or load_config()
    set_seed(cfg.seed)
    runner = BenchmarkRunner(results_dir=cfg.paths.results_dir)

    magnitudes = [1.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0]
    records: list[dict[str, Any]] = []

    for mag in magnitudes:
        x = torch.tensor([mag, mag + 1.0, mag + 2.0], dtype=torch.float32)
        naive_out = naive_softmax(x, dim=-1)
        stable_out = stable_softmax(x, dim=-1)

        # Reference in float64 shifted
        x64 = x.double()
        ref = torch.softmax(x64, dim=-1).float()

        naive_nan = int(torch.isnan(naive_out).sum().item())
        naive_inf = int(torch.isinf(naive_out).sum().item())
        stable_nan = int(torch.isnan(stable_out).sum().item())
        stable_inf = int(torch.isinf(stable_out).sum().item())

        naive_err = (
            float("nan")
            if (naive_nan > 0 or naive_inf > 0)
            else float(torch.max(torch.abs(naive_out - ref)).item())
        )
        stable_err = float(torch.max(torch.abs(stable_out - ref)).item())

        records.append(
            {
                "magnitude": mag,
                "naive_nan_count": naive_nan,
                "naive_inf_count": naive_inf,
                "naive_max_error": naive_err,
                "stable_nan_count": stable_nan,
                "stable_inf_count": stable_inf,
                "stable_max_error": stable_err,
                "stable_sum": float(stable_out.sum().item()),
            }
        )

    # Zero-tensor quantization guard check
    zeros = torch.zeros((4, 4), dtype=torch.float32)
    q_zero, scale_zero = quantize_int8(zeros)
    dq_zero = dequantize_int8(q_zero, scale_zero)
    zero_quant_finite = bool(torch.isfinite(dq_zero).all().item())

    json_path, csv_path = runner.save_results(
        "numerical_stability",
        records,
        metadata={"zero_quant_finite": zero_quant_finite, "zero_scale": float(scale_zero.item())},
    )
    return {
        "records": records,
        "zero_quant_finite": zero_quant_finite,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


if __name__ == "__main__":
    print(run_numerical_stability())
