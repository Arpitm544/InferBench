"""Tests for custom KVCache implementation and consistency checks."""

from __future__ import annotations

import pytest
import torch

from inferbench.inference.kv_cache import (
    KVCache,
    KVCacheMismatchError,
    estimate_kv_cache_memory_bytes,
)


def test_kv_cache_update_and_seq_len():
    cache = KVCache(num_layers=2)
    assert cache.seq_len == 0

    k1 = torch.randn(1, 4, 3, 8)
    v1 = torch.randn(1, 4, 3, 8)
    k_out, v_out = cache.update(0, k1, v1)
    assert k_out.shape == (1, 4, 3, 8)
    assert cache.seq_len == 3

    k2 = torch.randn(1, 4, 1, 8)
    v2 = torch.randn(1, 4, 1, 8)
    k_out2, _ = cache.update(0, k2, v2)
    assert k_out2.shape == (1, 4, 4, 8)
    assert cache.seq_len == 4


def test_kv_cache_reset_clears_memory():
    cache = KVCache(num_layers=2)
    k = torch.randn(1, 2, 4, 8, dtype=torch.float32)
    v = torch.randn(1, 2, 4, 8, dtype=torch.float32)
    cache.update(0, k, v)
    assert cache.memory_bytes() == 2 * k.numel() * 4
    cache.reset()
    assert cache.seq_len == 0
    assert cache.memory_bytes() == 0


def test_kv_cache_rejects_out_of_range_layer():
    cache = KVCache(num_layers=2)
    k = torch.randn(1, 2, 1, 4)
    with pytest.raises(KVCacheMismatchError):
        cache.update(2, k, k)


def test_kv_cache_rejects_head_or_batch_mismatch():
    cache = KVCache(num_layers=1)
    cache.update(0, torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4))
    with pytest.raises(KVCacheMismatchError):
        cache.update(0, torch.randn(1, 4, 1, 4), torch.randn(1, 4, 1, 4))


def test_kv_cache_rejects_max_seq_len_overflow():
    cache = KVCache(num_layers=1, max_seq_len=4)
    cache.update(0, torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4))
    with pytest.raises(KVCacheMismatchError):
        cache.update(0, torch.randn(1, 1, 2, 4), torch.randn(1, 1, 2, 4))


def test_estimate_kv_cache_memory_bytes():
    mem = estimate_kv_cache_memory_bytes(
        num_layers=24, batch_size=1, num_kv_heads=2, seq_len=512, head_dim=64, dtype_bytes=2
    )
    assert mem == 2 * 24 * 1 * 2 * 512 * 64 * 2
