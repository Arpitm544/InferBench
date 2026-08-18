"""Model loading, parameter counting, and device synchronization utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from inferbench.config import detect_device, resolve_dtype


@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    dtype: torch.dtype
    load_time_s: float
    param_stats: dict[str, Any]


def count_parameters(model: torch.nn.Module) -> dict[str, Any]:
    """Count total, trainable, and frozen parameters plus estimated weight memory."""
    total_params = 0
    trainable_params = 0
    total_bytes = 0

    for param in model.parameters():
        n = param.numel()
        total_params += n
        if param.requires_grad:
            trainable_params += n
        total_bytes += n * param.element_size()

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": total_params - trainable_params,
        "weight_memory_mb": round(total_bytes / (1024**2), 2),
    }


def synchronize_device(device: torch.device | str) -> None:
    """Synchronize asynchronous device execution for accurate timing."""
    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dev_type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def load_pytorch_model(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    revision: str = "main",
    device: str | torch.device = "auto",
    dtype: str = "float16",
) -> LoadedModel:
    """Load a Hugging Face causal LM and tokenizer onto the target device."""
    target_device = device if isinstance(device, torch.device) else detect_device(device)
    target_dtype = resolve_dtype(dtype, target_device)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        dtype=target_dtype,
    )
    model.to(target_device)
    model.eval()
    synchronize_device(target_device)
    load_time_s = time.perf_counter() - t0

    param_stats = count_parameters(model)
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=target_device,
        dtype=target_dtype,
        load_time_s=load_time_s,
        param_stats=param_stats,
    )
