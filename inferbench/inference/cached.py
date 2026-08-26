"""KV-cache optimized autoregressive inference with explicit prefill and decode stages."""

from __future__ import annotations

import time
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from inferbench.inference.baseline import GenerationResult, prepare_batch_inputs
from inferbench.inference.sampling import sample_next_token
from inferbench.model_loader import synchronize_device


def estimate_hf_cache_bytes(past_key_values: Any) -> int:
    """Measure actual memory footprint (bytes) of Hugging Face past_key_values."""
    if past_key_values is None:
        return 0
    total = 0
    # Support both DynamicCache (layers / key_cache) and legacy tuple-of-tuples.
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            if hasattr(layer, "keys") and layer.keys is not None:
                total += layer.keys.numel() * layer.keys.element_size()
            if hasattr(layer, "values") and layer.values is not None:
                total += layer.values.numel() * layer.values.element_size()
        return total
    if hasattr(past_key_values, "key_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        return total
    for layer_kv in past_key_values:
        if isinstance(layer_kv, (tuple, list)):
            for t in layer_kv:
                if isinstance(t, torch.Tensor):
                    total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def generate_cached(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: str | list[str],
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    do_sample: bool = False,
    max_context_length: int = 2048,
    capture_logits: bool = False,
) -> GenerationResult:
    """Autoregressive generation with explicit prefill + KV-cached decode."""
    device = next(model.parameters()).device
    input_ids, attention_mask, _ = prepare_batch_inputs(
        prompts, tokenizer, device, max_context_length, max_new_tokens
    )
    prompt_len = int(input_ids.size(1))
    batch_size = int(input_ids.size(0))
    eos_id = tokenizer.eos_token_id

    if max_new_tokens <= 0:
        return GenerationResult(
            texts=[""] * batch_size,
            generated_ids=torch.empty((batch_size, 0), dtype=torch.long),
            prompt_tokens=prompt_len,
            generated_tokens=0,
            ttft_s=0.0,
            total_time_s=0.0,
        )

    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    generated_tokens_list: list[torch.Tensor] = []
    token_times_s: list[float] = []
    logits_history: list[torch.Tensor] | None = [] if capture_logits else None

    # Compute explicit position_ids accounting for left-padding.
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)

    synchronize_device(device)
    t_start = time.perf_counter()

    # --- Prefill stage ---
    prefill_t0 = time.perf_counter()
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
    )
    past_key_values = outputs.past_key_values
    next_logits = outputs.logits[:, -1, :]
    if logits_history is not None:
        logits_history.append(next_logits.detach().cpu())

    next_token = sample_next_token(
        next_logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        do_sample=do_sample,
    )

    if eos_id is not None:
        finished = finished | (next_token.squeeze(-1) == eos_id)
    generated_tokens_list.append(next_token)

    synchronize_device(device)
    token_times_s.append(time.perf_counter() - prefill_t0)

    # --- Decode stage ---
    for _ in range(1, max_new_tokens):
        if bool(finished.all()):
            break

        step_t0 = time.perf_counter()
        attention_mask = torch.cat(
            [attention_mask, (~finished).long().unsqueeze(-1)],
            dim=-1,
        )
        next_pos = position_ids[:, -1:] + 1
        position_ids = next_pos

        outputs = model(
            input_ids=next_token,
            attention_mask=attention_mask,
            position_ids=next_pos,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        next_logits = outputs.logits[:, -1, :]
        if logits_history is not None:
            logits_history.append(next_logits.detach().cpu())

        next_token = sample_next_token(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
        )
        if eos_id is not None:
            next_token = torch.where(
                finished.unsqueeze(-1),
                torch.full_like(next_token, eos_id),
                next_token,
            )
            finished = finished | (next_token.squeeze(-1) == eos_id)

        generated_tokens_list.append(next_token)
        synchronize_device(device)
        token_times_s.append(time.perf_counter() - step_t0)

    total_time_s = time.perf_counter() - t_start
    ttft_s = token_times_s[0] if token_times_s else 0.0
    kv_bytes = estimate_hf_cache_bytes(past_key_values)

    gen_ids = torch.cat(generated_tokens_list, dim=-1)
    texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

    return GenerationResult(
        texts=texts,
        generated_ids=gen_ids.cpu(),
        prompt_tokens=prompt_len,
        generated_tokens=int(gen_ids.size(1)),
        ttft_s=ttft_s,
        total_time_s=total_time_s,
        token_times_s=token_times_s,
        kv_cache_memory_bytes=kv_bytes,
        logits_history=logits_history,
    )
