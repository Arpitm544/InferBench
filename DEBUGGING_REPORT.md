# InferBench — Numerical Stability & System Debugging Report

This report documents controlled failure scenarios engineered and resolved during the development of InferBench, including root causes, reproduction steps, fixes, and automated regression tests.

---

## 1. Softmax Overflow (`exp(x)` on Large Logits)

- **Failure Description:** Computing `torch.exp(x) / torch.exp(x).sum(dim=-1, keepdim=True)` on float32 logits with magnitude $\ge 89$ produces `inf / inf = NaN`.
- **Reproduction:**
  ```python
  import torch
  from inferbench.optimization.numerical import naive_softmax
  naive_softmax(torch.tensor([1000.0, 1001.0, 1002.0]))
  # Output: tensor([nan, nan, nan])
  ```
- **Root Cause:** IEEE-754 float32 overflows to `+inf` at $\exp(88.723)$. Dividing `inf` by `inf` yields `NaN`.
- **Implemented Solution:** `stable_softmax` in `inferbench/optimization/numerical.py` subtracts `x.max(dim=dim, keepdim=True).values` in float32 before exponentiation, guaranteeing all exponents are $\le 0$.
- **Regression Test:** `tests/test_numerical.py::test_stable_softmax_prevents_overflow`

---

## 2. NaN or Infinite Logits Propagating to Sampling

- **Failure Description:** Upstream numerical overflow or corrupted weights can produce `NaN`/`Inf` in model logits, causing `torch.multinomial` to crash with a runtime device error or `argmax` to silently select index 0.
- **Reproduction:** Pass `torch.tensor([[1.0, float("nan"), 2.0]])` to `sample_next_token`.
- **Root Cause:** `torch.argmax` does not raise on `NaN` and `torch.multinomial` rejects non-finite probabilities only after softmax.
- **Implemented Solution:** `validate_logits` in `inferbench/optimization/numerical.py` checks `torch.isfinite(logits).all()` before sampling and raises `NumericalStabilityError` with exact `nan` and `inf` counts.
- **Regression Test:** `tests/test_numerical.py::test_validate_logits_detects_nan_and_inf`

---

## 3. Zero Quantization Scale (Division by Zero)

- **Failure Description:** Symmetric INT8 quantization of an all-zero tensor computes `scale = 0.0 / 127 = 0.0`, causing `weights / scale = 0.0 / 0.0 = NaN`.
- **Reproduction:** Quantize `torch.zeros((8, 8))` without zero-scale protection.
- **Root Cause:** Unclamped `abs_max / 127` equals `0.0` for zero tensors.
- **Implemented Solution:** `safe_quant_scale` in `inferbench/optimization/numerical.py` replaces zero scales with `1.0` via `torch.where(scale == 0, torch.ones_like(scale), scale)`, preserving exact `0` quantized values.
- **Regression Test:** `tests/test_quantization.py::test_quantize_int8_zero_tensor_safe_scale`

---

## 4. Incorrect Tensor Dimensions in Attention & KV Cache

- **Failure Description:** Passing a 3D `[batch, seq, dim]` tensor instead of a 4D `[batch, heads, seq, head_dim]` tensor to `scaled_dot_product_attention` or `KVCache.update` causes silent broadcasting bugs or cryptic shape errors inside `matmul`.
- **Reproduction:** Call `scaled_dot_product_attention(torch.randn(2, 4, 8), k, v)`.
- **Root Cause:** Lack of explicit rank validation at API boundaries.
- **Implemented Solution:** `validate_tensor_dims(tensor, 4, name=...)` in `inferbench/optimization/numerical.py`, enforced in `attention.py` and `kv_cache.py`.
- **Regression Test:** `tests/test_attention.py::test_attention_rejects_invalid_tensor_rank`

---

## 5. KV Cache Shape, Layer, and Sequence Length Mismatches

- **Failure Description:** Appending KV tensors with mismatched head counts, batch sizes, dtypes, out-of-range layer indices, or exceeding `max_seq_len` corrupts attention state.
- **Reproduction:** Update `KVCache` layer 0 with `[1, 2, 3, 4]` and then `[1, 4, 1, 4]`.
- **Root Cause:** Unchecked `torch.cat` along `dim=2` only fails on incompatible shapes and does not enforce `max_seq_len` or dtype/device consistency.
- **Implemented Solution:** `KVCache.update` in `inferbench/inference/kv_cache.py` validates layer bounds, batch/head/head_dim equality, device/dtype match, and `max_seq_len`, raising `KVCacheMismatchError`.
- **Regression Test:** `tests/test_cache.py::test_kv_cache_rejects_head_or_batch_mismatch`, `test_kv_cache_rejects_max_seq_len_overflow`, `test_kv_cache_rejects_out_of_range_layer`

---

## 6. Invalid Sampling Hyperparameters

- **Failure Description:** Negative `temperature`, negative `top_k`, or `top_p <= 0` / `top_p > 1` causes division by negative values (inverting the probability distribution) or empty nucleus masks.
- **Reproduction:** Call `sample_next_token(logits, temperature=-0.5, do_sample=True)`.
- **Root Cause:** Missing precondition checks before scaling logits.
- **Implemented Solution:** `validate_sampling_params` in `inferbench/optimization/numerical.py` raises `SamplingConfigError` for out-of-range `temperature`, `top_k`, or `top_p`.
- **Regression Test:** `tests/test_inference.py::test_invalid_sampling_temperature_raises`, `tests/test_numerical.py::test_validate_sampling_params_rejects_invalid_values`

---

## 7. Excessive Context Length

- **Failure Description:** Prompts + `max_new_tokens` exceeding `max_context_length` trigger position-embedding index errors or OOM crashes mid-generation.
- **Reproduction:** Pass `max_new_tokens=10` with `max_context_length=4`.
- **Root Cause:** Unbounded autoregressive loop without upfront length validation.
- **Implemented Solution:** `validate_context_length` in `inferbench/optimization/numerical.py`, called in `prepare_batch_inputs` before generation starts, raising `ContextLengthError`.
- **Regression Test:** `tests/test_inference.py::test_excessive_context_length_raises`

---

## 8. Apple Silicon Memory Exhaustion & CPU Float16 Limitations

- **Failure Description:**
  1. PyTorch CPU backend lacks complete `float16` kernel coverage for causal LM operations.
  2. On an 8 GiB unified-memory Apple M2, holding multiple uncollected MPS/MLX models in memory or running large batches causes swap pressure / OOM.
- **Root Cause:** Hardware unified memory ceiling (8 GiB) and PyTorch CPU FP16 operator gaps.
- **Implemented Solution:**
  1. `resolve_dtype` in `inferbench/config.py` automatically maps `float16` on CPU to `float32`.
  2. Experiment scripts explicitly `del` model handles between precision sweeps and call `torch.mps.empty_cache()` between context/batch scaling steps.
  3. `MemoryTracker` (`inferbench/benchmarking/memory.py`) monitors both process RSS (`psutil`) and `torch.mps.current_allocated_memory()`.
