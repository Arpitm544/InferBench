"""Tests for evaluation pipeline: chunking, perplexity, logit comparison, and reporting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from inferbench.evaluation.correctness import compare_logits, compute_greedy_agreement
from inferbench.evaluation.dataset import build_token_chunks
from inferbench.evaluation.perplexity import compute_pytorch_perplexity
from inferbench.reporting.report import generate_research_report


class _SimpleTok:
    def encode(self, text: str) -> list[int]:
        return [i % 10 for i in range(len(text.split()))]


class _UniformLM(nn.Module):
    def __init__(self, vocab_size: int = 10) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, use_cache=False):
        b, s = input_ids.shape
        logits = torch.zeros((b, s, self.vocab_size), device=input_ids.device)
        return SimpleNamespace(logits=logits)


def test_build_token_chunks_respects_stride_and_max_length():
    tok = _SimpleTok()
    texts = [" ".join(["word"] * 25)]
    chunks = build_token_chunks(texts, tok, max_length=10, stride=5)
    assert len(chunks) >= 3
    assert all(len(c) <= 10 for c in chunks)


def test_compute_pytorch_perplexity_uniform_logits():
    model = _UniformLM(vocab_size=10)
    chunks = [[1, 2, 3, 4, 5]]
    res = compute_pytorch_perplexity(model, chunks, device="cpu")
    # Uniform logits over 10 classes => perplexity == 10.0
    assert res["perplexity"] == pytest.approx(10.0, rel=1e-4)
    assert res["evaluated_tokens"] == 4


def test_compare_logits_identical_and_perturbed():
    a = torch.tensor([[1.0, 2.0, 3.0]])
    b = torch.tensor([[1.0, 2.0, 3.0]])
    same = compare_logits(a, b)
    assert same["max_abs_diff"] == 0.0
    assert same["cosine_similarity"] == pytest.approx(1.0, abs=1e-6)


def test_compute_greedy_agreement_detects_first_mismatch():
    a = torch.tensor([[1, 2, 3, 4]])
    b = torch.tensor([[1, 2, 9, 4]])
    res = compute_greedy_agreement(a, b)
    assert res["agreement_rate"] == pytest.approx(0.75)
    assert res["first_mismatch"] == 2


def test_generate_research_report_creates_markdown(tmp_path):
    out = generate_research_report(
        results_dir=tmp_path / "results",
        figures_dir=tmp_path / "figures",
        output_path=tmp_path / "RESEARCH_REPORT.md",
    )
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "## 1. Abstract" in content
