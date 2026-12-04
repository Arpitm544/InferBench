"""Compare custom decoding with Transformers using bounded, sequential workloads."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PROMPT = "Explain why saving previous attention keys and values speeds up text generation."
MIN_AVAILABLE_GIB = 3.0
STOP_AVAILABLE_GIB = 2.0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run after the resource check.")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--tokens", type=int, choices=range(1, 65), default=16, metavar="1..64")
    parser.add_argument("--repeats", type=int, choices=range(1, 9), default=2, metavar="1..8")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--output", type=Path, default=None, help="New JSON file; existing files are preserved.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def available_gib():
    import psutil

    return psutil.virtual_memory().available / 1024**3


def supervise(args):
    """Watch one model process and stop it on memory pressure or timeout."""
    import psutil

    available = available_gib()
    if available < MIN_AVAILABLE_GIB:
        print(f"Deferred: {available:.2f} GiB available; need {MIN_AVAILABLE_GIB:.1f} GiB before loading.")
        return 2

    env = dict(os.environ)
    env.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
    })
    command = [sys.executable, "-m", "inferbench.compare", "--worker",
               "--device", args.device, "--tokens", str(args.tokens),
               "--repeats", str(args.repeats), "--prompt", args.prompt,
               "--output", str(args.output)]
    child = subprocess.Popen(command, env=env)
    process = psutil.Process(child.pid)
    start = time.monotonic()
    reason = None
    try:
        while child.poll() is None:
            if available_gib() < STOP_AVAILABLE_GIB:
                reason = "available system memory fell below 2 GiB"
                break
            if time.monotonic() - start > 180:
                reason = "the 180-second run limit was reached"
                break
            try:
                if process.memory_info().rss > 2 * 1024**3:
                    reason = "the worker exceeded 2 GiB of resident memory"
                    break
            except psutil.NoSuchProcess:
                break
            time.sleep(0.5)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    if reason:
        print(f"Stopped comparison: {reason}.")
        return 2
    return child.wait()


def run_comparison(loaded, args):
    """Use a single model and identical greedy settings for all three paths."""
    import torch
    from transformers import GenerationConfig

    from inferbench.inference.baseline import generate_baseline, prepare_batch_inputs
    from inferbench.inference.cached import generate_cached
    from inferbench.model_loader import synchronize_device

    model, tokenizer = loaded.model, loaded.tokenizer
    # Validate prompt size before any timed forward pass.
    prepare_batch_inputs(args.prompt, tokenizer, loaded.device, 256, args.tokens)
    config = GenerationConfig(
        max_new_tokens=args.tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )

    def custom(fn):
        result = fn(model, tokenizer, args.prompt, max_new_tokens=args.tokens,
                    do_sample=False, max_context_length=256)
        return result.generated_ids

    def standard():
        ids, mask, _ = prepare_batch_inputs(
            args.prompt, tokenizer, loaded.device, 256, args.tokens)
        output = model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
        return output[:, ids.shape[1]:].cpu()

    methods = {
        "inferbench_uncached": lambda: custom(generate_baseline),
        "inferbench_cached": lambda: custom(generate_cached),
        "transformers_cached": standard,
    }
    records = []
    reference = None
    # One warmup per method, then rotate order to reduce fixed-order bias.
    with torch.no_grad():
        names = list(methods)
        for round_index in range(args.repeats + 1):
            order = names[round_index % 3:] + names[:round_index % 3]
            for name in order:
                synchronize_device(loaded.device)
                start = time.perf_counter()
                tokens = methods[name]()
                synchronize_device(loaded.device)
                elapsed = time.perf_counter() - start
                token_ids = tokens.tolist()[0]
                if reference is None:
                    reference = token_ids
                records.append({
                    "method": name,
                    "warmup": round_index == 0,
                    "trial": round_index,
                    "elapsed_ms": elapsed * 1000,
                    "generated_tokens": len(token_ids),
                    "tokens_per_second": len(token_ids) / elapsed,
                    "token_ids": token_ids,
                    "exact_match": token_ids == reference,
                })
                print(f"{name}: {elapsed * 1000:.1f} ms, {len(token_ids)} tokens", flush=True)
                # Rest outside the measured interval.
                time.sleep(2)
    return records


def worker(args):
    # Lower priority before importing frameworks or loading weights.
    os.nice(10)
    import torch

    from inferbench.config import collect_hardware_info
    from inferbench.model_loader import load_pytorch_model

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable. Select --device cpu explicitly.")
        # This limits Metal allocations; the parent also watches system memory.
        recommended = torch.mps.recommended_max_memory()
        torch.mps.set_per_process_memory_fraction(min(1.0, 1.5 * 1024**3 / recommended))

    loaded = load_pytorch_model(
        model_name=MODEL, revision=REVISION, device=args.device, dtype="float16")
    records = run_comparison(loaded, args)
    payload = {
        "schema_version": 1,
        "status": "complete",
        "model": MODEL,
        "model_revision": REVISION,
        "prompt": args.prompt,
        "max_new_tokens": args.tokens,
        "batch_size": 1,
        "seed": 42,
        "warmup_rounds": 1,
        "timed_rounds": args.repeats,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype),
        "hardware": collect_hardware_info(),
        "versions": {p: importlib.metadata.version(p) for p in
                     ("torch", "transformers", "tokenizers", "numpy", "psutil")},
        "measurement": "Wall time including tokenization, generation and decoded output IDs on CPU.",
        "timing_note": "Custom loops synchronize each token; Transformers synchronizes at call boundaries.",
        "reference": "inferbench_uncached warmup token IDs",
        "all_tokens_match": all(r["exact_match"] for r in records),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Write a complete file first, then link it exclusively into place.
    import tempfile
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(payload, file, indent=2)
            file.write("\n")
        os.link(temporary, args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Saved {args.output}")
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.prompt.strip():
        parser.error("--prompt must contain text")
    if args.output is None:
        args.output = Path("results") / ("standard-comparison-" + time.strftime("%Y%m%d-%H%M%S") + ".json")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.worker:
        return worker(args)
    print(f"Plan: {MODEL} at revision {REVISION}, {args.device}, batch 1, {args.tokens} new tokens.")
    print(f"Three paths, one shared model, one warmup + {args.repeats} timed rounds, 2-second rests.")
    print("Offline cached weights only. Two CPU threads. Worker timeout 180 seconds.")
    if not args.execute:
        print("Preview only. Add --execute to check memory and run.")
        return 0
    return supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
