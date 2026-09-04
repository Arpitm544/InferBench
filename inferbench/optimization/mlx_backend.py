"""Apple Silicon MLX backend for FP16, INT8, and INT4 quantized LLM inference."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm import load as mlx_load
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler


SUPPORTED_MLX_PRECISIONS = ("fp16", "int8", "int4")


@dataclass
class MLXModelHandle:
    model: Any
    tokenizer: Any
    precision: str
    load_time_s: float
    param_memory_mb: float
    num_params: int


@dataclass
class MLXGenerationResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    ttft_s: float
    total_time_s: float
    token_times_s: list[float] = field(default_factory=list)
    peak_memory_mb: float = 0.0


def is_mlx_available() -> bool:
    """Return True if Apple MLX is available on this host."""
    try:
        return mx.metal.is_available()
    except Exception:
        return False


def estimate_mlx_model_bytes(model: Any) -> tuple[int, int]:
    """Compute total parameter count and byte footprint of an MLX model tree."""
    flat = tree_flatten(model.parameters())
    total_bytes = 0
    total_elements = 0
    for _, arr in flat:
        if isinstance(arr, mx.array):
            total_bytes += arr.nbytes
            total_elements += arr.size
    return total_elements, total_bytes


def load_mlx_model(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    precision: str = "fp16",
    group_size: int = 64,
    revision: str | None = None,
) -> MLXModelHandle:
    """Load a Hugging Face model into MLX and optionally apply 8-bit or 4-bit quantization."""
    prec = precision.lower()
    if prec not in SUPPORTED_MLX_PRECISIONS:
        raise ValueError(
            f"Unsupported MLX precision '{precision}'. Choose from {SUPPORTED_MLX_PRECISIONS}."
        )

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, tokenizer = mlx_load(model_name, revision=revision)

    if prec == "int8":
        nn.quantize(model, group_size=group_size, bits=8)
    elif prec == "int4":
        nn.quantize(model, group_size=group_size, bits=4)

    mx.eval(model.parameters())
    load_time_s = time.perf_counter() - t0
    num_params, total_bytes = estimate_mlx_model_bytes(model)

    return MLXModelHandle(
        model=model,
        tokenizer=tokenizer,
        precision=prec,
        load_time_s=load_time_s,
        param_memory_mb=round(total_bytes / (1024**2), 2),
        num_params=num_params,
    )


def generate_mlx(
    handle: MLXModelHandle,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> MLXGenerationResult:
    """Run autoregressive generation with MLX and record per-token latency and peak memory."""
    mx.reset_peak_memory()
    prompt_tokens = len(handle.tokenizer.encode(prompt))
    sampler = make_sampler(temp=temperature)

    token_times_s: list[float] = []
    chunks: list[str] = []

    t_start = time.perf_counter()
    prev_t = t_start

    for response in stream_generate(
        handle.model,
        handle.tokenizer,
        prompt=prompt,
        max_tokens=max_new_tokens,
        sampler=sampler,
    ):
        now = time.perf_counter()
        token_times_s.append(now - prev_t)
        prev_t = now
        chunks.append(response.text)

    total_time_s = time.perf_counter() - t_start
    ttft_s = token_times_s[0] if token_times_s else 0.0
    peak_mem_mb = mx.get_peak_memory() / (1024**2)

    return MLXGenerationResult(
        text="".join(chunks),
        prompt_tokens=prompt_tokens,
        generated_tokens=len(token_times_s),
        ttft_s=ttft_s,
        total_time_s=total_time_s,
        token_times_s=token_times_s,
        peak_memory_mb=peak_mem_mb,
    )


def compute_mlx_perplexity(
    handle: MLXModelHandle,
    token_chunks: list[list[int]],
) -> dict[str, float]:
    """Evaluate cross-entropy loss and perplexity over pre-tokenized chunks in MLX."""
    total_nll = 0.0
    total_tokens = 0

    for chunk in token_chunks:
        if len(chunk) < 2:
            continue
        x = mx.array([chunk[:-1]], dtype=mx.int32)
        y = mx.array([chunk[1:]], dtype=mx.int32)
        logits = handle.model(x)
        # Compute cross-entropy in float32 for numerical stability.
        loss = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="sum")
        mx.eval(loss)
        total_nll += float(loss.item())
        total_tokens += len(chunk) - 1

    if total_tokens == 0:
        raise ValueError("No valid token chunks provided for perplexity evaluation.")

    mean_nll = total_nll / total_tokens
    perplexity = math.exp(mean_nll)
    return {
        "mean_cross_entropy": mean_nll,
        "perplexity": perplexity,
        "evaluated_tokens": total_tokens,
    }
