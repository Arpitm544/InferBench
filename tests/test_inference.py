"""Tests for custom autoregressive inference, sampling, EOS, and batching."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from inferbench.inference.baseline import generate_baseline
from inferbench.inference.cached import generate_cached
from inferbench.inference.sampling import sample_next_token
from inferbench.optimization.numerical import ContextLengthError, SamplingConfigError


class _DummyTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=False):
        encoded = [[(len(t) % 5) + 1, 2, 3] for t in texts]
        ids = torch.tensor(encoded, dtype=torch.long)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}

    def batch_decode(self, token_ids, skip_special_tokens=True):
        return [" ".join(str(int(x)) for x in row if not (skip_special_tokens and int(x) == 0)) for row in token_ids]


class _TinyCausalLM(nn.Module):
    """Minimal deterministic causal LM supporting both use_cache=False and use_cache=True."""

    def __init__(self, vocab_size: int = 16, hidden: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.proj = nn.Linear(hidden, vocab_size)
        self.force_eos_after: int | None = None

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False):
        h = self.embed(input_ids)
        logits = self.proj(h)
        if past_key_values is None:
            past_len = 0
            new_kv = ((h, h),)
        else:
            past_len = past_key_values[0][0].size(1)
            k_cat = torch.cat([past_key_values[0][0], h], dim=1)
            new_kv = ((k_cat, k_cat),)

        total_len = past_len + input_ids.size(1)
        if self.force_eos_after is not None and total_len >= self.force_eos_after:
            logits[:, -1, :] = -100.0
            logits[:, -1, 0] = 100.0

        return SimpleNamespace(logits=logits, past_key_values=new_kv if use_cache else None)


def test_greedy_decoding_is_deterministic():
    logits = torch.tensor([[0.1, 2.5, 1.2, -0.5]])
    t1 = sample_next_token(logits, do_sample=False)
    t2 = sample_next_token(logits, temperature=0.0, do_sample=True)
    assert t1.item() == 1
    assert t2.item() == 1


def test_top_k_and_top_p_sampling_respect_bounds():
    torch.manual_seed(42)
    logits = torch.tensor([[10.0, 9.0, -50.0, -50.0]])
    for _ in range(10):
        tok = sample_next_token(logits, temperature=1.0, top_k=2, top_p=0.95, do_sample=True)
        assert tok.item() in (0, 1)


def test_invalid_sampling_temperature_raises():
    logits = torch.tensor([[1.0, 2.0]])
    with pytest.raises(SamplingConfigError):
        sample_next_token(logits, temperature=-0.5, do_sample=True)


def test_eos_stopping_and_batch_generation():
    torch.manual_seed(0)
    model = _TinyCausalLM()
    model.force_eos_after = 5
    tok = _DummyTokenizer()
    res = generate_baseline(model, tok, ["hello", "world"], max_new_tokens=10, do_sample=False)
    assert res.generated_ids.shape[0] == 2
    assert res.generated_tokens <= 3


def test_excessive_context_length_raises():
    model = _TinyCausalLM()
    tok = _DummyTokenizer()
    with pytest.raises(ContextLengthError):
        generate_baseline(model, tok, "hello", max_new_tokens=10, max_context_length=4)


def test_baseline_and_cached_produce_identical_greedy_tokens():
    torch.manual_seed(7)
    model = _TinyCausalLM()
    tok = _DummyTokenizer()
    base = generate_baseline(model, tok, "test prompt", max_new_tokens=6, do_sample=False)
    cached = generate_cached(model, tok, "test prompt", max_new_tokens=6, do_sample=False)
    assert torch.equal(base.generated_ids, cached.generated_ids)
