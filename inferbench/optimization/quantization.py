"""Manual symmetric INT8 tensor quantization and reconstruction error analysis."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from inferbench.optimization.numerical import safe_quant_scale


def quantize_int8(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-tensor INT8 quantization in [-127, 127].

    Guards against zero-valued tensors via safe_quant_scale.
    """
    abs_max = weights.abs().max()
    scale = safe_quant_scale(abs_max, qmax=127.0)
    quantized = torch.round(weights / scale).clamp(-127, 127).to(torch.int8)
    return quantized, scale


def dequantize_int8(weights: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize INT8 weights back to float32."""
    return weights.float() * scale.float()


def compute_reconstruction_metrics(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
) -> dict[str, float]:
    """Compute MSE, RMSE, max absolute error, cosine similarity, and SNR (dB)."""
    orig_f32 = original.detach().float().reshape(-1)
    recon_f32 = reconstructed.detach().float().reshape(-1)

    diff = orig_f32 - recon_f32
    mse = float(torch.mean(diff * diff).item())
    rmse = mse**0.5
    max_abs_error = float(torch.max(torch.abs(diff)).item()) if orig_f32.numel() > 0 else 0.0

    orig_norm = torch.norm(orig_f32)
    recon_norm = torch.norm(recon_f32)
    if float(orig_norm.item()) == 0.0 or float(recon_norm.item()) == 0.0:
        cosine_sim = 1.0 if float(orig_norm.item()) == float(recon_norm.item()) else 0.0
    else:
        cosine_sim = float(F.cosine_similarity(orig_f32.unsqueeze(0), recon_f32.unsqueeze(0)).item())

    signal_power = float(torch.mean(orig_f32 * orig_f32).item())
    snr_db = float("inf") if mse == 0.0 else 10.0 * float(torch.log10(torch.tensor(signal_power / mse)).item())

    return {
        "mse": mse,
        "rmse": rmse,
        "max_abs_error": max_abs_error,
        "cosine_similarity": cosine_sim,
        "snr_db": snr_db,
    }


def audit_model_int8_quantization(
    model: torch.nn.Module,
    max_layers: int | None = None,
) -> dict[str, Any]:
    """Audit symmetric INT8 quantization error across a PyTorch model's weight tensors."""
    layer_reports: list[dict[str, Any]] = []
    fp32_bytes = 0
    fp16_bytes = 0
    int8_bytes = 0

    for name, param in model.named_parameters():
        if param.ndim < 2:
            continue
        if max_layers is not None and len(layer_reports) >= max_layers:
            break

        q_w, scale = quantize_int8(param.data)
        dq_w = dequantize_int8(q_w, scale)
        metrics = compute_reconstruction_metrics(param.data, dq_w)

        numel = param.numel()
        fp32_bytes += numel * 4
        fp16_bytes += numel * 2
        int8_bytes += numel * 1 + 4  # int8 weights + float32 scale

        layer_reports.append(
            {
                "layer": name,
                "shape": list(param.shape),
                "numel": numel,
                "scale": float(scale.item()),
                **metrics,
            }
        )

    if not layer_reports:
        return {"layers": [], "summary": {}}

    mean_mse = sum(r["mse"] for r in layer_reports) / len(layer_reports)
    mean_cos = sum(r["cosine_similarity"] for r in layer_reports) / len(layer_reports)
    worst_max_err = max(r["max_abs_error"] for r in layer_reports)

    return {
        "layers": layer_reports,
        "summary": {
            "num_layers_audited": len(layer_reports),
            "mean_mse": mean_mse,
            "mean_cosine_similarity": mean_cos,
            "max_abs_error": worst_max_err,
            "fp32_memory_mb": round(fp32_bytes / (1024**2), 2),
            "fp16_memory_mb": round(fp16_bytes / (1024**2), 2),
            "int8_memory_mb": round(int8_bytes / (1024**2), 2),
            "compression_vs_fp16": round(fp16_bytes / max(int8_bytes, 1), 2),
        },
    }
