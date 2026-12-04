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

## Fresh-checkout benchmark results

Run on 4 December 2026 from commit `962d36b` on an 8 GB Apple Silicon Mac
with Python 3.11.18, PyTorch 2.15.0, and MLX 0.32.5. The run used the checked-in
configuration and Qwen checkpoint `7ae557604adf67be50417f59c2c2f167def9a775`.
An initial concurrent run hit a Metal memory limit. The measurements below
come from rerunning all six experiments individually with the other model
training paused so each experiment started in a fresh process.

```sh
for experiment in kv-cache context-scaling quantization batch-scaling numerical-stability performance; do
  python -m inferbench --config configs/benchmark.yaml benchmark --experiment "$experiment" || break
done
```

| Experiment | Fresh result |
| --- | --- |
| KV cache | Mean latency fell from 3,626.8 ms to 1,214.8 ms (**2.985×**). Greedy token agreement was **100%**. |
| Context scaling | Throughput was **47.63, 41.25, 34.94, and 25.75 tokens/s** at target contexts of 128, 256, 512, and 1,024 tokens. |
| MLX quantization | FP16, INT8, and INT4 used **942.29, 500.66, and 265.12 MiB** of parameters, respectively. WikiText-2 perplexity was **19.4291, 19.4187, and 23.6218** on the configured sample. |
| Batch scaling | Aggregate throughput rose from **52.47** tokens/s at batch size 1 to **261.78** tokens/s at batch size 8. |
| Numerical stability | Stable softmax returned finite outputs at every tested magnitude, through **5,000**. The naive version first returned NaNs at magnitude 100. |
| Performance optimization | KV caching and preallocation were **2.520×** faster than uncached decoding in this experiment and **1.044×** faster than caching alone. |

These timings are measurements from one machine. The [research report](RESEARCH_REPORT.md)
contains the earlier run and its methodology.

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

## Compare against Transformers on a small laptop

Preview the comparison without importing a model or running inference.

```sh
python -m inferbench compare
```

Run a short comparison when the machine has available memory.

```sh
python -m inferbench compare --execute
```

The default compares InferBench's uncached and cached loops against
Transformers `generate()`, using the same model instance, prompt, FP16 weights
on MPS, greedy decoding, EOS handling, and 16-token limit. CPU runs use FP32.
The Qwen2.5-0.5B-Instruct checkpoint is pinned to
`7ae557604adf67be50417f59c2c2f167def9a775`. It must already be in the Hugging Face
cache. This command runs offline.

The worker runs at lower priority with two CPU threads, batch size one, one
warmup round, two timed rounds, and a two-second rest after each call. It
checks for at least 3 GiB of available system memory before loading. A parent
process stops it if available memory drops below 2 GiB, worker resident
memory exceeds 2 GiB, or 180 seconds pass. On MPS, Metal allocations are capped
at 1.5 GiB or the device's recommended limit, whichever is smaller.
These limits reduce interference with other apps. They cannot guarantee
responsiveness or catch every short memory spike.

Use `--tokens 1..64`, `--repeats 1..8`, `--device cpu`, or `--prompt "text"`
to adjust the workload. Total context is limited to 256 tokens. These settings
apply only to the `compare` command.

Each successful comparison writes a new timestamped JSON file under `results/`.
Use `--output path/to/new.json` to choose a destination. Existing files are
preserved. The JSON contains every warmup and measured call, token IDs,
exact agreement against the uncached warmup, full checkpoint revision,
framework versions, prompt, hardware, and generation settings.

The measurement covers tokenization and the complete generation call through
copying output IDs to CPU. The custom paths also decode text and synchronize
each token internally. Transformers synchronizes at call boundaries.
Consequently these results compare the current public entry points, including
their overhead. Model loading and the rests are outside the measurements.
Two timed trials are a smoke check; collect more independent runs before
making a general performance claim. Early EOS can shorten a call, so compare
the recorded lengths and token IDs alongside latency.
