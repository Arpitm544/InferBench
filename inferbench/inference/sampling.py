"""Token selection and sampling strategies using numerically stable softmax."""

from __future__ import annotations

import torch

from inferbench.optimization.numerical import (
    stable_softmax,
    validate_logits,
    validate_sampling_params,
)


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    do_sample: bool = False,
) -> torch.Tensor:
    """Select the next token ID from [batch, vocab_size] logits.

    Supports greedy decoding (do_sample=False or temperature==0.0),
    temperature scaling, top-k filtering, and top-p (nucleus) filtering.
    """
    validate_logits(logits)
    validate_sampling_params(temperature, top_k, top_p)

    if not do_sample or temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits.float() / temperature

    if top_k > 0 and top_k < scaled.size(-1):
        kth_vals = torch.topk(scaled, top_k, dim=-1).values[..., -1, None]
        scaled = torch.where(scaled < kth_vals, torch.full_like(scaled, float("-inf")), scaled)

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = stable_softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Remove tokens with cumulative probability above top_p, keeping at least the top token.
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        mask = torch.zeros_like(scaled, dtype=torch.bool)
        mask.scatter_(dim=-1, index=sorted_indices, src=sorted_mask)
        scaled = torch.where(mask, torch.full_like(scaled, float("-inf")), scaled)

    probs = stable_softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)
