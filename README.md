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

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

### Run Automated Tests

```bash
pytest tests/ -v
```

### CLI Workflows

```bash
# Baseline vs KV-cached generation
python -m inferbench generate --prompt "Explain machine learning" --max-tokens 100 --no-cache
python -m inferbench generate --prompt "Explain machine learning" --max-tokens 100 --cache

# Run individual benchmarks
python -m inferbench benchmark --experiment kv-cache --repeats 10
python -m inferbench benchmark --experiment quantization --backend mlx

# Run all 6 experiments
python -m inferbench benchmark --all

# Evaluate WikiText-2 perplexity
python -m inferbench evaluate --dataset wikitext-2

# Generate figures and RESEARCH_REPORT.md
python -m inferbench report
```

## Documentation

- [RESEARCH_REPORT.md](RESEARCH_REPORT.md) — Experimental methodology, actual measurements, graphs, and conclusions.
- [DEBUGGING_REPORT.md](DEBUGGING_REPORT.md) — Numerical stability and system-level failure analyses with regression tests.
