"""Dataset loading and fixed prompt suite for reproducible quality evaluation."""

from __future__ import annotations

from typing import Any

from datasets import load_dataset


EVAL_PROMPTS: list[str] = [
    "Explain the difference between supervised and unsupervised machine learning.",
    "Write a Python function to compute the nth Fibonacci number iteratively.",
    "Why is a KV cache important for autoregressive transformer inference?",
    "Summarize how quantization reduces memory bandwidth requirements in LLMs.",
    "What causes numerical overflow in naive softmax and how is it prevented?",
]


def load_wikitext2(
    split: str = "test",
    max_samples: int = 32,
) -> list[str]:
    """Load non-empty text lines from WikiText-2 raw."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    texts = [row["text"].strip() for row in ds if row["text"].strip()]
    if max_samples > 0:
        texts = texts[:max_samples]
    return texts


def build_token_chunks(
    texts: list[str],
    tokenizer: Any,
    max_length: int = 512,
    stride: int = 256,
) -> list[list[int]]:
    """Tokenize and slice corpus into fixed-length overlapping token chunks."""
    if max_length < 2:
        raise ValueError(f"max_length must be >= 2, got {max_length}.")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}.")

    joined = "\n\n".join(texts)
    token_ids: list[int] = tokenizer.encode(joined)
    if len(token_ids) < 2:
        return []

    chunks: list[list[int]] = []
    for start in range(0, len(token_ids), stride):
        chunk = token_ids[start : start + max_length]
        if len(chunk) >= 2:
            chunks.append(chunk)
        if start + max_length >= len(token_ids):
            break
    return chunks
