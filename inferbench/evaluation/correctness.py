"""Automated correctness validation: logit similarity and greedy token agreement."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from inferbench.inference.baseline import generate_baseline
from inferbench.inference.cached import generate_cached


def compare_logits(logits_a: torch.Tensor, logits_b: torch.Tensor) -> dict[str, float]:
    """Compare two logit tensors via max/mean absolute difference and cosine similarity."""
    a = logits_a.detach().float().reshape(-1)
    b = logits_b.detach().float().reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Logit shape mismatch: {tuple(logits_a.shape)} vs {tuple(logits_b.shape)}.")

    diff = torch.abs(a - b)
    cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()) if a.numel() > 0 else 1.0
    return {
        "max_abs_diff": float(diff.max().item()) if a.numel() > 0 else 0.0,
        "mean_abs_diff": float(diff.mean().item()) if a.numel() > 0 else 0.0,
        "cosine_similarity": cos,
    }


def compute_greedy_agreement(tokens_a: torch.Tensor, tokens_b: torch.Tensor) -> dict[str, Any]:
    """Compute exact token agreement rate between two generated token sequences."""
    a = tokens_a.reshape(-1).cpu()
    b = tokens_b.reshape(-1).cpu()
    n = min(a.numel(), b.numel())
    if n == 0:
        return {"agreement_rate": 1.0, "matched_tokens": 0, "total_tokens": 0, "first_mismatch": None}

    matches = a[:n] == b[:n]
    matched_count = int(matches.sum().item())
    mismatches = torch.nonzero(~matches, as_tuple=False)
    first_mismatch = int(mismatches[0].item()) if mismatches.numel() > 0 else None

    return {
        "agreement_rate": matched_count / n,
        "matched_tokens": matched_count,
        "total_tokens": n,
        "first_mismatch": first_mismatch,
    }


def validate_cache_equivalence(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Verify KV-cached greedy generation matches uncached baseline generation."""
    base_res = generate_baseline(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        capture_logits=True,
    )
    cached_res = generate_cached(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        capture_logits=True,
    )

    agreement = compute_greedy_agreement(base_res.generated_ids, cached_res.generated_ids)

    logit_diffs: list[dict[str, float]] = []
    if base_res.logits_history and cached_res.logits_history:
        for la, lb in zip(base_res.logits_history, cached_res.logits_history):
            logit_diffs.append(compare_logits(la, lb))

    max_logit_diff = max((d["max_abs_diff"] for d in logit_diffs), default=0.0)
    min_cosine = min((d["cosine_similarity"] for d in logit_diffs), default=1.0)

    return {
        **agreement,
        "max_logit_diff": max_logit_diff,
        "min_logit_cosine": min_cosine,
        "baseline_text": base_res.texts[0],
        "cached_text": cached_res.texts[0],
    }
