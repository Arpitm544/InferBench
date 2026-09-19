"""Tests for benchmarking metrics, memory tracker, and JSON/CSV result exports."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from inferbench.benchmarking.memory import MemoryTracker
from inferbench.benchmarking.metrics import (
    RunMetrics,
    aggregate_runs,
    compute_run_metrics,
    compute_speedup,
)
from inferbench.benchmarking.runner import BenchmarkRunner


def test_compute_run_metrics_ttft_tpot_throughput():
    m = compute_run_metrics(
        token_times_s=[0.2, 0.1, 0.1, 0.1],
        total_time_s=0.5,
        generated_tokens=4,
        prompt_tokens=10,
        batch_size=1,
        peak_memory_mb=100.0,
    )
    assert m.ttft_ms == pytest.approx(200.0)
    assert m.tpot_ms == pytest.approx(100.0)
    assert m.total_latency_ms == pytest.approx(500.0)
    assert m.throughput_tok_s == pytest.approx(8.0)


def test_compute_speedup():
    assert compute_speedup(500.0, 100.0) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        compute_speedup(500.0, 0.0)


def test_aggregate_runs_percentiles():
    runs = [
        RunMetrics(10.0, 5.0, lat, 100.0, 10, 8, 50.0 + lat)
        for lat in [100.0, 110.0, 120.0, 130.0, 200.0]
    ]
    agg = aggregate_runs(runs)
    assert agg["p50_latency_ms"] == pytest.approx(120.0)
    assert agg["p95_latency_ms"] > agg["p50_latency_ms"]
    assert agg["peak_memory_mb"] == pytest.approx(250.0)


def test_memory_tracker_records_positive_rss():
    with MemoryTracker(device="cpu") as tracker:
        _ = [i for i in range(1000)]
    assert tracker.snapshot is not None
    assert tracker.snapshot.peak_mb > 0.0


def test_benchmark_runner_saves_json_and_csv(tmp_path):
    runner = BenchmarkRunner(results_dir=tmp_path)
    summary = runner.run_benchmark(
        name="synthetic",
        fn=lambda: SimpleNamespace(
            token_times_s=[0.05, 0.02],
            total_time_s=0.07,
            generated_tokens=2,
            prompt_tokens=4,
            kv_cache_memory_bytes=1024,
        ),
        warmup_runs=1,
        repeats=3,
    )
    json_path, csv_path = runner.save_results("unit_test", [summary])
    assert json_path.exists()
    assert csv_path.exists()
