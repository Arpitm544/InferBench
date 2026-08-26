"""Standalone scaled dot-product attention with optional custom KV cache."""

from __future__ import annotations

import math

import torch

from inferbench.inference.kv_cache import KVCache
from inferbench.optimization.numerical import stable_softmax, validate_tensor_dims


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    kv_cache: KVCache | None = None,
    layer_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention: softmax(QK^T / sqrt(d_k)) V.

    Shapes:
        query: [batch, num_heads, q_len, head_dim]
        key:   [batch, num_heads, k_len, head_dim]
        value: [batch, num_heads, k_len, head_dim]

    Returns:
        (output, attention_weights)
    """
    validate_tensor_dims(query, 4, name="query")
    validate_tensor_dims(key, 4, name="key")
    validate_tensor_dims(value, 4, name="value")

    if kv_cache is not None:
        key, value = kv_cache.update(layer_idx, key, value)

    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    q_len = query.size(-2)
    k_len = key.size(-2)

    if is_causal and q_len > 1:
        # Causal mask supporting both prefill (q_len == k_len) and chunked prefill (q_len <= k_len).
        offset = k_len - q_len
        causal_mask = torch.ones((q_len, k_len), device=scores.device, dtype=torch.bool).tril(
            diagonal=offset
        )
        scores = scores.masked_fill(~causal_mask, float("-inf"))

    if attention_mask is not None:
        scores = scores + attention_mask

    attn_weights = stable_softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, value)
    return output, attn_weights
