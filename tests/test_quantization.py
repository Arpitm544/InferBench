"""Tests for manual symmetric INT8 quantization and reconstruction error metrics."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from inferbench.optimization.quantization import (
    audit_model_int8_quantization,
    compute_reconstruction_metrics,
    dequantize_int8,
    quantize_int8,
)


def test_quantize_int8_range_and_dtype():
    w = torch.randn(32, 64)
    q, scale = quantize_int8(w)
    assert q.dtype == torch.int8
    assert int(q.min().item()) >= -127
    assert int(q.max().item()) <= 127
    assert float(scale.item()) > 0.0


def test_quantize_int8_zero_tensor_safe_scale():
    zeros = torch.zeros(8, 8)
    q, scale = quantize_int8(zeros)
    dq = dequantize_int8(q, scale)
    assert torch.isfinite(dq).all()
    assert torch.equal(dq, zeros)


def test_dequantize_int8_reconstruction_accuracy():
    torch.manual_seed(42)
    w = torch.randn(64, 64)
    q, scale = quantize_int8(w)
    dq = dequantize_int8(q, scale)
    metrics = compute_reconstruction_metrics(w, dq)
    assert metrics["cosine_similarity"] > 0.999
    assert metrics["mse"] < 1e-3
    assert metrics["max_abs_error"] < 0.05


def test_reconstruction_metrics_identical_tensors():
    w = torch.randn(16, 16)
    metrics = compute_reconstruction_metrics(w, w)
    assert metrics["mse"] == 0.0
    assert metrics["max_abs_error"] == 0.0
    assert metrics["cosine_similarity"] == pytest.approx(1.0, abs=1e-6)


def test_audit_model_int8_quantization():
    model = nn.Sequential(nn.Linear(32, 64), nn.Linear(64, 16))
    report = audit_model_int8_quantization(model)
    assert report["summary"]["num_layers_audited"] == 2
    assert report["summary"]["compression_vs_fp16"] > 1.5
    assert report["summary"]["mean_cosine_similarity"] > 0.999
