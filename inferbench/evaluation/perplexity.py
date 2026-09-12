"""Perplexity and cross-entropy loss evaluation for PyTorch causal LMs."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel


@torch.no_grad()
def compute_pytorch_perplexity(
    model: PreTrainedModel,
    token_chunks: list[list[int]],
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Compute cross-entropy loss and perplexity over pre-tokenized chunks."""
    target_device = device if device is not None else next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0

    for chunk in token_chunks:
        if len(chunk) < 2:
            continue
        ids = torch.tensor([chunk], dtype=torch.long, device=target_device)
        inputs = ids[:, :-1]
        targets = ids[:, 1:]

        outputs = model(input_ids=inputs, use_cache=False)
        logits = outputs.logits.float()
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tokens += targets.numel()

    if total_tokens == 0:
        raise ValueError("No valid token chunks provided for perplexity evaluation.")

    mean_nll = total_nll / total_tokens
    perplexity = math.exp(mean_nll)
    return {
        "mean_cross_entropy": mean_nll,
        "perplexity": perplexity,
        "evaluated_tokens": total_tokens,
    }
