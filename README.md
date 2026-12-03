# InferBench — LLM Inference Optimization & Benchmarking Engine

InferBench is a research-oriented LLM inference engine built to implement, benchmark, profile, and validate autoregressive decoding optimizations on PyTorch (CPU/MPS/CUDA) and Apple MLX.

## Key Capabilities

- **Custom Autoregressive Inference (`inferbench/inference/baseline.py`):** Token-by-token generation without `model.generate()`, supporting greedy decoding, temperature, top-k, top-p sampling, EOS handling, batching, and context validation.
- **KV Cache Optimization (`inferbench/inference/cached.py`, `kv_cache.py`, `attention.py`):** Explicit prefill/decode stages, custom `KVCache` with consistency checks and memory accounting, and standalone scaled dot-product attention.
- **Quantization (`inferbench/optimization/quantization.py`, `mlx_backend.py`):** Manual symmetric INT8 tensor quantization with reconstruction error auditing (MSE, cosine similarity, max abs error) plus Apple MLX FP16, INT8, and INT4 inference.
- **Numerical Stability (`inferbench/optimization/numerical.py`):** Max-shifted `stable_softmax`, NaN/Inf logit guards, zero-scale quantization protection, and parameter/shape validation.
- **Benchmarking & Profiling (`inferbench/benchmarking/`):** Warmup + repeated trials, device synchronization, TTFT, TPOT, throughput, P50/P95 latency, RSS/MPS/MLX memory tracking, `torch.profiler` operator breakdown, and JSON/CSV export.
- **Evaluation & Reporting (`inferbench/evaluation/`, `inferbench/reporting/`):** WikiText-2 perplexity, greedy token agreement, logit cosine similarity, 7 Matplotlib research figures, and automated `RESEARCH_REPORT.md` generation.

## Repository Structure

```
InferBench/
├── inferbench/
│   ├── cli.py                 # CLI entry point
│   ├── config.py              # Config, device detection, seeding, hardware info
│   ├── model_loader.py        # Model loading, parameter counting, sync
│   ├── inference/             # Baseline, KV-cached, attention, KV cache, sampling
│   ├── optimization/          # Quantization, MLX backend, numerical stability
│   ├── benchmarking/          # Runner, metrics, memory, PyTorch profiler
│   ├── evaluation/            # WikiText-2 dataset, perplexity, correctness
│   └── reporting/             # Matplotlib plots and RESEARCH_REPORT.md generator
├── experiments/               # 6 reproducible experiment scripts
├── tests/                     # 36+ automated unit & correctness tests
├── configs/                   # YAML configurations
├── results/                   # Actual JSON/CSV benchmark outputs
├── figures/                   # Generated research plots
├── RESEARCH_REPORT.md
└── DEBUGGING_REPORT.md
```

## Setup

Use Python 3.11 on Apple Silicon to run the published benchmark with PyTorch MPS
and MLX. The first model or dataset run downloads its inputs. Run from the
repository root:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m inferbench --help
python -m pytest tests/
```

## Reproduce the KV-cache result

```sh
python -m inferbench --config configs/benchmark.yaml benchmark --experiment kv-cache
```

The checked-in config uses Qwen2.5-0.5B-Instruct, FP16, seed 42, two warmups,
five timed repeats, and up to 64 new tokens. The command prints the output
paths for the comparison JSON and CSV under `results/`. In the JSON, compare
the baseline and cached end-to-end times and check the greedy token agreement
in the correctness metadata. The published run on an 8 GB Apple Silicon Mac
reported **3.043×** speedup and **1.0** agreement on the correctness check.
Timings depend on hardware, runtime versions, and background load.
The configuration tracks the model's `main` revision.

### Other experiments

```sh
python -m inferbench --config configs/benchmark.yaml benchmark --experiment quantization --backend mlx
python -m inferbench --config configs/benchmark.yaml evaluate --dataset wikitext-2
python -m inferbench --config configs/benchmark.yaml benchmark --all
python -m inferbench --config configs/benchmark.yaml report --output results/local-report.md
```

See the [published report](RESEARCH_REPORT.md) for the full tables and the
[debugging report](DEBUGGING_REPORT.md) for failure cases and hardware limits.

## Documentation

- [RESEARCH_REPORT.md](RESEARCH_REPORT.md) — Experimental methodology, actual measurements, graphs, and conclusions.
- [DEBUGGING_REPORT.md](DEBUGGING_REPORT.md) — Numerical stability and system-level failure analyses with regression tests.
