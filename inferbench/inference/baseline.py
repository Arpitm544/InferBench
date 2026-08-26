"""Custom autoregressive baseline inference without KV caching."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from inferbench.inference.sampling import sample_next_token
from inferbench.model_loader import synchronize_device
from inferbench.optimization.numerical import validate_context_length


@dataclass
class GenerationResult:
    texts: list[str]
    generated_ids: torch.Tensor
    prompt_tokens: int
    generated_tokens: int
    ttft_s: float
    total_time_s: float
    token_times_s: list[float] = field(default_factory=list)
    kv_cache_memory_bytes: int = 0
    logits_history: list[torch.Tensor] | None = None


def prepare_batch_inputs(
    prompts: str | list[str],
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_context_length: int,
    max_new_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Tokenize single or batched prompts and validate context window bounds."""
    prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
    if not prompt_list:
        raise ValueError("prompts must be non-empty.")

    encoded = tokenizer(
        prompt_list,
        return_tensors="pt",
        padding=True,
        truncation=False,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    prompt_len = int(input_ids.size(1))
    validate_context_length(prompt_len, max_context_length)
    validate_context_length(prompt_len + max_new_tokens, max_context_length)
    return input_ids, attention_mask, prompt_list


@torch.no_grad()
def generate_baseline(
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
    """Autoregressive generation with use_cache=False (recomputes full sequence every step)."""
    device = next(model.parameters()).device
    input_ids, attention_mask, _ = prepare_batch_inputs(
        prompts, tokenizer, device, max_context_length, max_new_tokens
    )
    prompt_len = int(input_ids.size(1))
    batch_size = int(input_ids.size(0))
    eos_id = tokenizer.eos_token_id

    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    generated_tokens_list: list[torch.Tensor] = []
    token_times_s: list[float] = []
    logits_history: list[torch.Tensor] | None = [] if capture_logits else None

    synchronize_device(device)
    t_start = time.perf_counter()

    for _ in range(max_new_tokens):
        step_t0 = time.perf_counter()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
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
        input_ids = torch.cat([input_ids, next_token], dim=-1)
        attention_mask = torch.cat(
            [attention_mask, (~finished).long().unsqueeze(-1)],
            dim=-1,
        )

        synchronize_device(device)
        token_times_s.append(time.perf_counter() - step_t0)

        if bool(finished.all()):
            break

    total_time_s = time.perf_counter() - t_start
    ttft_s = token_times_s[0] if token_times_s else 0.0

    gen_ids = (
        torch.cat(generated_tokens_list, dim=-1)
        if generated_tokens_list
        else torch.empty((batch_size, 0), dtype=torch.long, device=device)
    )
    texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

    return GenerationResult(
        texts=texts,
        generated_ids=gen_ids.cpu(),
        prompt_tokens=prompt_len,
        generated_tokens=int(gen_ids.size(1)),
        ttft_s=ttft_s,
        total_time_s=total_time_s,
        token_times_s=token_times_s,
        kv_cache_memory_bytes=0,
        logits_history=logits_history,
    )
