"""Numerically stable primitives and runtime validation guards."""

from __future__ import annotations

import torch


class NumericalStabilityError(ValueError):
    """Raised when logits or intermediate tensors contain NaN or Inf."""


class ContextLengthError(ValueError):
    """Raised when sequence length exceeds the configured model context window."""


class SamplingConfigError(ValueError):
    """Raised when sampling hyperparameters are outside valid bounds."""


def naive_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Unshifted softmax: exp(x) / sum(exp(x)). Overflows for large positive inputs."""
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax using max-subtraction in float32."""
    orig_dtype = x.dtype
    x_f32 = x.float()
    x_shifted = x_f32 - x_f32.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x_shifted)
    probs = exp_x / exp_x.sum(dim=dim, keepdim=True)
    return probs.to(orig_dtype)


def validate_logits(logits: torch.Tensor, name: str = "logits") -> torch.Tensor:
    """Verify logits contain only finite values (no NaN or Inf)."""
    if not torch.isfinite(logits).all():
        nan_count = int(torch.isnan(logits).sum().item())
        inf_count = int(torch.isinf(logits).sum().item())
        raise NumericalStabilityError(
            f"{name} contains non-finite values (nan={nan_count}, inf={inf_count})."
        )
    return logits


def validate_sampling_params(temperature: float, top_k: int, top_p: float) -> None:
    """Validate sampling hyperparameters before decoding."""
    if temperature < 0.0:
        raise SamplingConfigError(f"temperature must be >= 0.0, got {temperature}.")
    if top_k < 0:
        raise SamplingConfigError(f"top_k must be >= 0, got {top_k}.")
    if not (0.0 < top_p <= 1.0):
        raise SamplingConfigError(f"top_p must be in (0.0, 1.0], got {top_p}.")


def validate_context_length(seq_len: int, max_context_length: int) -> None:
    """Ensure prompt or total sequence length fits within the model context window."""
    if seq_len <= 0:
        raise ContextLengthError(f"Sequence length must be positive, got {seq_len}.")
    if seq_len > max_context_length:
        raise ContextLengthError(
            f"Sequence length {seq_len} exceeds max_context_length={max_context_length}."
        )


def validate_tensor_dims(tensor: torch.Tensor, expected_ndim: int, name: str = "tensor") -> None:
    """Validate tensor rank to catch shape mismatches early."""
    if tensor.ndim != expected_ndim:
        raise ValueError(
            f"Expected {name} to have {expected_ndim} dimensions, got {tensor.ndim} (shape={tuple(tensor.shape)})."
        )


def safe_quant_scale(abs_max: torch.Tensor, qmax: float = 127.0) -> torch.Tensor:
    """Compute quantization scale while guarding against zero-valued tensors."""
    scale = abs_max / qmax
    return torch.where(scale == 0, torch.ones_like(scale), scale)
