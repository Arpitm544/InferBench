"""Tests for numerical stability primitives and runtime validation guards."""

from __future__ import annotations

import pytest
import torch

from inferbench.optimization.numerical import (
    ContextLengthError,
    NumericalStabilityError,
    SamplingConfigError,
    naive_softmax,
    safe_quant_scale,
    stable_softmax,
    validate_context_length,
    validate_logits,
    validate_sampling_params,
)


def test_stable_softmax_prevents_overflow():
    x = torch.tensor([1000.0, 1001.0, 1002.0])
    naive = naive_softmax(x)
    assert torch.isnan(naive).any()

    result = stable_softmax(x)
    assert torch.isfinite(result).all()
    assert torch.allclose(result.sum(), torch.tensor(1.0))


def test_validate_logits_detects_nan_and_inf():
    with pytest.raises(NumericalStabilityError):
        validate_logits(torch.tensor([1.0, float("nan"), 2.0]))
    with pytest.raises(NumericalStabilityError):
        validate_logits(torch.tensor([1.0, float("inf"), 2.0]))


def test_validate_sampling_params_rejects_invalid_values():
    with pytest.raises(SamplingConfigError):
        validate_sampling_params(temperature=-0.1, top_k=10, top_p=1.0)
    with pytest.raises(SamplingConfigError):
        validate_sampling_params(temperature=1.0, top_k=10, top_p=0.0)
    with pytest.raises(SamplingConfigError):
        validate_sampling_params(temperature=1.0, top_k=-1, top_p=0.9)


def test_validate_context_length_bounds():
    validate_context_length(128, 512)
    with pytest.raises(ContextLengthError):
        validate_context_length(0, 512)
    with pytest.raises(ContextLengthError):
        validate_context_length(1024, 512)


def test_safe_quant_scale_guards_zero():
    s = safe_quant_scale(torch.tensor(0.0))
    assert float(s.item()) == 1.0
