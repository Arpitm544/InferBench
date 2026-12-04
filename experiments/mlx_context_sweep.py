"""Run one MLX precision and prompt-length combination."""

import argparse
import csv
import sys
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.generate import generate_step

CHECKPOINT = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_TOKENS = 64


def generate(model, prompt):
    start = time.perf_counter()
    first = None
    count = 0
    for token, _ in generate_step(prompt, model, max_tokens=OUTPUT_TOKENS):
        count += 1
        if first is None:
            first = time.perf_counter()
    end = time.perf_counter()
    if count != OUTPUT_TOKENS:
        raise RuntimeError(f"Expected {OUTPUT_TOKENS} output tokens, generated {count}")
    return (first - start) * 1000, (count - 1) / (end - first)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("precision", choices=["fp16", "int8", "int4"])
    parser.add_argument("context", type=int, choices=[128, 256, 512, 1024])
    args = parser.parse_args()

    model, tokenizer = load(MODEL, revision=CHECKPOINT)
    if args.precision != "fp16":
        nn.quantize(model, group_size=64, bits=int(args.precision[3:]))
    mx.eval(model.parameters())
    phrase = tokenizer.encode(
        "Machine learning systems optimize matrix multiplication and attention kernels. ",
        add_special_tokens=False,
    )
    prompt = mx.array((phrase * (args.context // len(phrase) + 1))[:args.context])

    generate(model, prompt)
    mx.reset_peak_memory()
    ttft_ms, decode_tps = generate(model, prompt)
    csv.writer(sys.stdout).writerow([
        args.precision, args.context, OUTPUT_TOKENS,
        round(ttft_ms, 3), round(decode_tps, 3),
        round(mx.get_peak_memory() / 1024**2, 3), CHECKPOINT,
    ])


if __name__ == "__main__":
    main()
