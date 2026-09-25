"""Matplotlib research plot generators reading actual benchmark JSON/CSV outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def generate_all_plots(
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
) -> list[str]:
    """Generate all 7 research plots from saved experiment results."""
    res_dir = Path(results_dir)
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. KV cache vs throughput & 7. Prefill vs decode latency
    cache_data = _load_json(res_dir / "cache_comparison.json")
    if cache_data and cache_data.get("results"):
        rows = cache_data["results"]
        labels = [r["name"] for r in rows]
        throughputs = [r["throughput_tok_s"] for r in rows]

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bars = ax.bar(labels, throughputs, color=["#d95f02", "#1b9e77"])
        ax.set_title("KV Cache vs Generation Throughput")
        ax.set_ylabel("Throughput (tokens/sec)")
        ax.bar_label(bars, fmt="%.2f", padding=3)
        generated.append(_save_fig(fig, fig_dir / "kv_cache_vs_throughput.png"))

        # Prefill (TTFT) vs Decode (TPOT)
        ttfts = [r["ttft_ms"] for r in rows]
        tpots = [r["tpot_ms"] for r in rows]
        x = range(len(labels))
        width = 0.35
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        b1 = ax.bar([i - width / 2 for i in x], ttfts, width, label="Prefill (TTFT ms)", color="#386cb0")
        b2 = ax.bar([i + width / 2 for i in x], tpots, width, label="Decode (TPOT ms)", color="#f0027f")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_title("Prefill vs Decode Latency")
        ax.set_ylabel("Latency (ms)")
        ax.legend()
        ax.bar_label(b1, fmt="%.1f", padding=3)
        ax.bar_label(b2, fmt="%.1f", padding=3)
        generated.append(_save_fig(fig, fig_dir / "prefill_vs_decode_latency.png"))

    # 2. Context length vs inference latency
    ctx_data = _load_json(res_dir / "context_scaling.json")
    if ctx_data and ctx_data.get("results"):
        rows = ctx_data["results"]
        ctxs = [r["target_context_tokens"] for r in rows]
        ttfts = [r["ttft_ms"] for r in rows]
        totals = [r["mean_latency_ms"] for r in rows]

        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ax.plot(ctxs, totals, marker="o", linewidth=2, label="Total Latency (ms)", color="#2b8cbe")
        ax.plot(ctxs, ttfts, marker="s", linewidth=2, label="TTFT / Prefill (ms)", color="#e34a33")
        ax.set_title("Context Length vs Inference Latency")
        ax.set_xlabel("Prompt Context Length (tokens)")
        ax.set_ylabel("Latency (ms)")
        ax.legend()
        generated.append(_save_fig(fig, fig_dir / "context_vs_latency.png"))

    # 3. Model precision vs memory & 4. Quantization vs perplexity
    quant_data = _load_json(res_dir / "quantization_comparison.json")
    if quant_data and quant_data.get("results"):
        rows = quant_data["results"]
        precs = [r["precision"] for r in rows]
        mems = [r["param_memory_mb"] for r in rows]
        ppls = [r["perplexity"] for r in rows]

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bars = ax.bar(precs, mems, color=["#7570b3", "#1b9e77", "#e7298a"])
        ax.set_title("Model Precision vs Parameter Memory (MLX)")
        ax.set_ylabel("Parameter Memory (MiB)")
        ax.bar_label(bars, fmt="%.1f", padding=3)
        generated.append(_save_fig(fig, fig_dir / "precision_vs_memory.png"))

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bars = ax.bar(precs, ppls, color=["#7570b3", "#1b9e77", "#e7298a"])
        ax.set_title("Quantization Precision vs WikiText-2 Perplexity")
        ax.set_ylabel("Perplexity (lower is better)")
        ax.bar_label(bars, fmt="%.2f", padding=3)
        generated.append(_save_fig(fig, fig_dir / "quantization_vs_perplexity.png"))

    # 5. Batch size vs throughput
    batch_data = _load_json(res_dir / "batch_scaling.json")
    if batch_data and batch_data.get("results"):
        rows = batch_data["results"]
        batches = [r["batch_size"] for r in rows]
        throughputs = [r["throughput_tok_s"] for r in rows]

        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(batches, throughputs, marker="o", linewidth=2, color="#1b9e77")
        ax.set_title("Batch Size vs Aggregate Throughput")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Throughput (tokens/sec)")
        ax.set_xticks(batches)
        generated.append(_save_fig(fig, fig_dir / "batch_vs_throughput.png"))

    # 6. Optimization vs speedup
    opt_data = _load_json(res_dir / "performance_optimization.json")
    if opt_data and opt_data.get("results"):
        rows = opt_data["results"]
        names = [r["name"] for r in rows]
        speedups = [r.get("speedup", 1.0) for r in rows]

        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        bars = ax.bar(names, speedups, color=["#999999", "#386cb0", "#1b9e77"])
        ax.set_title("Inference Optimization vs Speedup")
        ax.set_ylabel("Speedup (x over baseline)")
        ax.bar_label(bars, fmt="%.2fx", padding=3)
        generated.append(_save_fig(fig, fig_dir / "optimization_vs_speedup.png"))

    return generated
