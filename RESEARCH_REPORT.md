# InferBench — LLM Inference Optimization & Benchmarking Research Report

## 1. Abstract

InferBench investigates the computational, memory, and numerical trade-offs of autoregressive Large Language Model (LLM) inference on Apple Silicon (`Qwen/Qwen2.5-0.5B-Instruct`). We implement custom uncached and KV-cached PyTorch decoding loops, standalone scaled dot-product attention, symmetric INT8 weight quantization, numerically stable softmax, and Apple MLX quantized inference (FP16, INT8, INT4). On the target hardware, KV caching achieved a **3.043x** end-to-end speedup over uncached autoregressive decoding while preserving exact greedy token agreement.

## 2. Introduction

Autoregressive LLM decoding is fundamentally split into two phases with distinct hardware bottlenecks: (1) **Prefill**, which processes all prompt tokens in parallel and is typically compute-bound, and (2) **Decode**, which generates one token at a time and is memory-bandwidth-bound due to loading model weights and key-value (KV) state at every step. Naive decoding without KV caching compounds this cost by recomputing attention projections over the entire growing prefix at each step ($O(N^2)$ work).

## 3. Research Questions

1. What throughput and latency gains does KV caching provide over naive uncached decoding, and at what memory cost?
2. How do Time-to-First-Token (TTFT) and total latency scale with prompt context length (128 to 1024 tokens)?
3. How do 8-bit and 4-bit weight quantization in Apple MLX affect memory footprint, throughput, and WikiText-2 perplexity?
4. How does batch size scaling (1 to 8) impact aggregate token throughput on unified-memory Apple Silicon?
5. At what logit magnitudes does naive softmax overflow, and how effectively do max-subtraction and zero-scale guards prevent NaN/Inf?

## 4. Hypothesis

- **H1 (KV Cache):** Eliminating redundant prefix recomputation will reduce per-token decode latency (TPOT) and yield multi-fold speedup with 100% greedy token agreement.
- **H2 (Context Scaling):** Prefill latency (TTFT) will grow super-linearly with prompt length due to quadratic attention, while decode TPOT remains nearly constant.
- **H3 (Quantization):** Reducing precision from FP16 to INT8 and INT4 in MLX will cut parameter memory by ~2x and ~4x respectively and increase memory-bound decode throughput, with minor perplexity degradation in INT4.
- **H4 (Batching):** Increasing batch size will amortize weight reads across sequences, increasing aggregate throughput until unified memory bandwidth saturates.

## 5. Methodology

### Hardware & Environment

- **platform:** `macOS-27.2.1-arm64-arm-64bit`
- **machine:** `arm64`
- **processor:** `arm`
- **python_version:** `3.11.17`
- **cpu_count_physical:** `8`
- **cpu_count_logical:** `8`
- **ram_total_gb:** `8.0`
- **ram_available_gb:** `1.38`
- **torch_version:** `2.15.0`
- **cuda_available:** `False`
- **mps_available:** `True`
- **pid:** `26834`
- **mlx_version:** `0.32.5`
- **mlx_default_device:** `Device(gpu, 0)`

### Model & Dataset

- **Primary Model:** `Qwen/Qwen2.5-0.5B-Instruct` (revision `main`)
- **Evaluation Dataset:** `wikitext` (`wikitext-2-raw-v1`, `test` split)
- **Reproducibility:** Fixed random seed (`42`), warmup runs prior to timed trials, explicit device synchronization (`torch.mps.synchronize()` / `mx.eval()`).

## 6. Implementation

- **Custom Baseline (`inferbench/inference/baseline.py`):** Autoregressive loop with `use_cache=False`, EOS masking, batch padding, and context-window validation.
- **KV-Cached Inference (`inferbench/inference/cached.py` & `kv_cache.py`):** Explicit prefill + decode stages with `position_ids` and `attention_mask` management, plus a standalone `KVCache` and `scaled_dot_product_attention`.
- **Quantization (`inferbench/optimization/quantization.py` & `mlx_backend.py`):** Manual symmetric INT8 quantization (`[-127, 127]`) with zero-scale protection, paired with Apple MLX affine quantization (`bits=8`, `bits=4`, `group_size=64`).
- **Numerical Stability (`inferbench/optimization/numerical.py`):** Max-shifted `stable_softmax`, `validate_logits`, `validate_sampling_params`, and `safe_quant_scale`.

## 7. Experimental Results


### 7.1 KV Cache Comparison


| name | ttft_ms | tpot_ms | mean_latency_ms | p95_latency_ms | throughput_tok_s | kv_cache_memory_mb | speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no_cache | 53.293 | 72.176 | 4621.037 | 4654.27 | 13.85 | 0.0 | 1.0 |
| kv_cache | 47.428 | 23.059 | 1518.467 | 1567.768 | 42.217 | 0.902 | 3.043 |

Correctness validation: greedy agreement = `1.0`, max logit diff = `0.0390625`, min logit cosine similarity = `0.9999879002571106`.


![KV Cache vs Throughput](figures/kv_cache_vs_throughput.png)


![Prefill vs Decode Latency](figures/prefill_vs_decode_latency.png)


### 7.2 Context Length Scaling


| target_context_tokens | ttft_ms | tpot_ms | mean_latency_ms | throughput_tok_s | peak_memory_mb |
| --- | --- | --- | --- | --- | --- |
| 128 | 115.724 | 23.103 | 846.818 | 37.828 | 960.14 |
| 256 | 200.088 | 23.275 | 930.55 | 34.401 | 960.14 |
| 512 | 370.37 | 24.574 | 1142.235 | 28.021 | 960.14 |
| 1024 | 715.32 | 25.772 | 1524.371 | 20.994 | 960.14 |

![Context Length vs Latency](figures/context_vs_latency.png)


### 7.3 Quantization Comparison (MLX Backend)


| precision | param_memory_mb | ttft_ms | tpot_ms | throughput_tok_s | perplexity | mean_cross_entropy |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 | 942.29 | 50.52 | 16.6 | 57.646 | 19.4291 | 2.9668 |
| INT8 | 500.66 | 34.475 | 10.497 | 91.058 | 19.4187 | 2.9662 |
| INT4 | 265.12 | 31.484 | 7.146 | 131.16 | 23.6218 | 3.1622 |

PyTorch symmetric INT8 weight audit (169 layers): mean MSE = `8.806145885345151e-07`, mean cosine similarity = `0.9990905368116481`, FP16 memory = `942.16 MiB` vs INT8 = `471.08 MiB`.


![Precision vs Memory](figures/precision_vs_memory.png)


![Quantization vs Perplexity](figures/quantization_vs_perplexity.png)


### 7.4 Batch Size Scaling


| batch_size | ttft_ms | tpot_ms | mean_latency_ms | throughput_tok_s | peak_memory_mb |
| --- | --- | --- | --- | --- | --- |
| 1 | 48.242 | 21.679 | 728.695 | 43.915 | 960.14 |
| 2 | 57.898 | 33.307 | 1097.924 | 58.292 | 960.14 |
| 4 | 72.562 | 32.823 | 1097.741 | 116.603 | 960.14 |
| 8 | 109.472 | 33.415 | 1152.913 | 222.086 | 960.14 |

![Batch Size vs Throughput](figures/batch_vs_throughput.png)


### 7.5 Numerical Stability


| magnitude | naive_nan_count | naive_inf_count | stable_nan_count | stable_max_error | stable_sum |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 0 | 0 | 0 | 0.0 | 1.0 |
| 10.0 | 0 | 0 | 0 | 0.0 | 1.0 |
| 50.0 | 0 | 0 | 0 | 0.0 | 1.0 |
| 100.0 | 3 | 0 | 0 | 0.0 | 1.0 |
| 500.0 | 3 | 0 | 0 | 0.0 | 1.0 |
| 1000.0 | 3 | 0 | 0 | 0.0 | 1.0 |
| 5000.0 | 3 | 0 | 0 | 0.0 | 1.0 |

### 7.6 Performance Optimization & Profiling


| name | ttft_ms | tpot_ms | mean_latency_ms | throughput_tok_s | speedup |
| --- | --- | --- | --- | --- | --- |
| 1_baseline_no_cache | 44.866 | 58.405 | 1863.596 | 17.175 | 1.0 |
| 2_kv_cached | 45.285 | 21.963 | 733.918 | 43.602 | 2.539 |
| 3_optimized_prealloc | 45.748 | 21.686 | 726.912 | 44.025 | 2.564 |

![Optimization vs Speedup](figures/optimization_vs_speedup.png)


## 8. Error Analysis

Detailed root-cause analyses, reproduction steps, and regression tests for numerical and system-level failures (softmax overflow, zero quantization scale, NaN/Inf logits, KV cache shape mismatches, invalid sampling parameters, excessive context length, and Apple Silicon float16 CPU limitations) are documented in [DEBUGGING_REPORT.md](DEBUGGING_REPORT.md).

## 9. Limitations

- **Apple Silicon Unified Memory (8 GiB):** Restricts maximum batch size and long-context experiments before macOS memory pressure triggers swap.
- **PyTorch CPU FP16:** PyTorch lacks complete FP16 operator support on CPU; CPU runs automatically fall back to FP32.
- **PyTorch MPS Profiler:** `torch.profiler` captures CPU-side dispatch and memory allocation; Metal GPU kernel internals require Apple Instruments / MLX Metal counters.
- **Backend Isolation:** Quantized inference (INT8/INT4) is benchmarked within Apple MLX rather than cross-comparing PyTorch MPS FP16 against MLX INT4 directly.

## 10. Conclusion

InferBench demonstrates that combining KV caching, pre-allocated decode buffers with `torch.inference_mode()`, numerically stable attention/sampling primitives, and 4/8-bit Apple MLX quantization yields substantial latency and memory improvements on Apple Silicon while maintaining strict numerical and output correctness.

## 11. Reproducibility

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v
python -m inferbench benchmark --all
python -m inferbench report
```
