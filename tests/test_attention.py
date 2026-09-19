"""Tests for standalone scaled dot-product attention."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from inferbench.inference.attention import scaled_dot_product_attention
from inferbench.inference.kv_cache import KVCache


def test_attention_matches_pytorch_sdpa_non_causal():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 5, 8)
    k = torch.randn(2, 4, 5, 8)
    v = torch.randn(2, 4, 5, 8)

    out, weights = scaled_dot_product_attention(q, k, v, is_causal=False)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 5), atol=1e-5)


def test_attention_matches_pytorch_sdpa_causal():
    torch.manual_seed(1)
    q = torch.randn(1, 2, 6, 8)
    k = torch.randn(1, 2, 6, 8)
    v = torch.randn(1, 2, 6, 8)

    out, _ = scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out, ref, atol=1e-5)


def test_attention_with_kv_cache_matches_full_causal_decode():
    torch.manual_seed(2)
    q_full = torch.randn(1, 2, 4, 8)
    k_full = torch.randn(1, 2, 4, 8)
    v_full = torch.randn(1, 2, 4, 8)

    full_out, _ = scaled_dot_product_attention(q_full, k_full, v_full, is_causal=True)

    cache = KVCache(num_layers=1)
    prefill_out, _ = scaled_dot_product_attention(
        q_full[:, :, :3, :], k_full[:, :, :3, :], v_full[:, :, :3, :], is_causal=True, kv_cache=cache, layer_idx=0
    )
    decode_out, _ = scaled_dot_product_attention(
        q_full[:, :, 3:4, :], k_full[:, :, 3:4, :], v_full[:, :, 3:4, :], is_causal=False, kv_cache=cache, layer_idx=0
    )

    assert torch.allclose(prefill_out, full_out[:, :, :3, :], atol=1e-5)
    assert torch.allclose(decode_out, full_out[:, :, 3:4, :], atol=1e-5)


def test_attention_additive_mask_zeroes_masked_positions():
    q = torch.ones(1, 1, 2, 4)
    k = torch.ones(1, 1, 3, 4)
    v = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]])
    mask = torch.tensor([[[[0.0, 0.0, float("-inf")], [0.0, 0.0, float("-inf")]]]])

    _, weights = scaled_dot_product_attention(q, k, v, attention_mask=mask)
    assert torch.allclose(weights[:, :, :, 2], torch.zeros(1, 1, 2))


def test_attention_rejects_invalid_tensor_rank():
    q = torch.randn(2, 4, 8)  # 3D instead of 4D
    k = torch.randn(2, 1, 4, 8)
    v = torch.randn(2, 1, 4, 8)
    with pytest.raises(ValueError):
        scaled_dot_product_attention(q, k, v)
