"""Experiment 6: Performance Optimization & PyTorch Profiler Bottleneck Analysis."""

from __future__ import annotations

import time
from typing import Any

import torch

from inferbench.benchmarking.metrics import compute_speedup
from inferbench.benchmarking.profiler import profile_inference_call
from inferbench.benchmarking.runner import BenchmarkRunner
from inferbench.config import InferBenchConfig, load_config, set_seed
from inferbench.inference.baseline import GenerationResult, generate_baseline, prepare_batch_inputs
from inferbench.inference.cached import generate_cached
from inferbench.inference.sampling import sample_next_token
from inferbench.model_loader import load_pytorch_model, synchronize_device


@torch.inference_mode()
def generate_optimized(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
    max_context_length: int = 2048,
) -> GenerationResult:
    """Optimized KV-cached decode using torch.inference_mode and pre-allocated buffers.

    Avoids per-step torch.cat on attention_mask and position_ids by pre-allocating
    max-length buffers and slicing active views.
    """
    device = next(model.parameters()).device
    input_ids, attention_mask, _ = prepare_batch_inputs(
        prompt, tokenizer, device, max_context_length, max_new_tokens
    )
    prompt_len = int(input_ids.size(1))
    batch_size = int(input_ids.size(0))
    eos_id = tokenizer.eos_token_id

    max_total_len = prompt_len + max_new_tokens
    mask_buffer = torch.ones((batch_size, max_total_len), dtype=attention_mask.dtype, device=device)
    mask_buffer[:, :prompt_len] = attention_mask

    out_tokens = torch.empty((batch_size, max_new_tokens), dtype=torch.long, device=device)
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)

    token_times_s: list[float] = []
    synchronize_device(device)
    t_start = time.perf_counter()

    # Prefill
    prefill_t0 = time.perf_counter()
    outputs = model(
        input_ids=input_ids,
        attention_mask=mask_buffer[:, :prompt_len],
        position_ids=position_ids,
        use_cache=True,
    )
    past_key_values = outputs.past_key_values
    next_token = sample_next_token(outputs.logits[:, -1, :], do_sample=False)
    out_tokens[:, 0] = next_token.squeeze(-1)
    synchronize_device(device)
    token_times_s.append(time.perf_counter() - prefill_t0)

    gen_count = 1
    next_pos = position_ids[:, -1:] + 1

    for step in range(1, max_new_tokens):
        if eos_id is not None and bool((next_token.squeeze(-1) == eos_id).all()):
            break
        step_t0 = time.perf_counter()
        cur_len = prompt_len + step
        outputs = model(
            input_ids=next_token,
            attention_mask=mask_buffer[:, :cur_len],
            position_ids=next_pos,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        next_token = sample_next_token(outputs.logits[:, -1, :], do_sample=False)
        out_tokens[:, step] = next_token.squeeze(-1)
        next_pos = next_pos + 1
        gen_count += 1
        synchronize_device(device)
        token_times_s.append(time.perf_counter() - step_t0)

    total_time_s = time.perf_counter() - t_start
    gen_slice = out_tokens[:, :gen_count]
    texts = tokenizer.batch_decode(gen_slice, skip_special_tokens=True)

    return GenerationResult(
        texts=texts,
        generated_ids=gen_slice.cpu(),
        prompt_tokens=prompt_len,
        generated_tokens=gen_count,
        ttft_s=token_times_s[0] if token_times_s else 0.0,
        total_time_s=total_time_s,
        token_times_s=token_times_s,
    )


def run_performance_optimization(
    cfg: InferBenchConfig | None = None,
    repeats: int | None = None,
) -> dict[str, Any]:
    """Compare baseline, KV-cached, and pre-allocated inference_mode + profile CPU ops."""
    cfg = cfg or load_config()
    set_seed(cfg.seed)
    n_repeats = repeats if repeats is not None else cfg.benchmark.repeats

    loaded = load_pytorch_model(
        model_name=cfg.model.name,
        revision=cfg.model.revision,
        device=cfg.model.device,
        dtype=cfg.model.dtype,
    )
    runner = BenchmarkRunner(results_dir=cfg.paths.results_dir)
    prompt = cfg.benchmark.prompt
    max_new_tokens = 32

    base_summary = runner.run_benchmark(
        name="1_baseline_no_cache",
        fn=lambda: generate_baseline(
            loaded.model,
            loaded.tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        ),
        device=loaded.device,
        warmup_runs=1,
        repeats=n_repeats,
    )
    cached_summary = runner.run_benchmark(
        name="2_kv_cached",
        fn=lambda: generate_cached(
            loaded.model,
            loaded.tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        ),
        device=loaded.device,
        warmup_runs=1,
        repeats=n_repeats,
    )
    opt_summary = runner.run_benchmark(
        name="3_optimized_prealloc",
        fn=lambda: generate_optimized(
            loaded.model,
            loaded.tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
        ),
        device=loaded.device,
        warmup_runs=1,
        repeats=n_repeats,
    )

    base_lat = base_summary["mean_latency_ms"]
    base_summary["speedup"] = 1.0
    cached_summary["speedup"] = round(compute_speedup(base_lat, cached_summary["mean_latency_ms"]), 3)
    opt_summary["speedup"] = round(compute_speedup(base_lat, opt_summary["mean_latency_ms"]), 3)

    # Profile baseline vs optimized on CPU to capture exact aten op breakdown.
    prof_base = profile_inference_call(
        lambda: generate_baseline(
            loaded.model, loaded.tokenizer, prompt, max_new_tokens=8, do_sample=False
        ),
        device=loaded.device,
        top_k_ops=10,
    )
    prof_opt = profile_inference_call(
        lambda: generate_optimized(loaded.model, loaded.tokenizer, prompt, max_new_tokens=8),
        device=loaded.device,
        top_k_ops=10,
    )

    records = [base_summary, cached_summary, opt_summary]
    json_path, csv_path = runner.save_results(
        "performance_optimization",
        records,
        metadata={
            "model": cfg.model.name,
            "profiler_baseline_top_ops": prof_base["top_operators"],
            "profiler_optimized_top_ops": prof_opt["top_operators"],
        },
    )
    return {
        "records": records,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


if __name__ == "__main__":
    print(run_performance_optimization())
