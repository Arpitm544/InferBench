"""Command-line interface for InferBench."""

from __future__ import annotations

import argparse
import json
from typing import Sequence



def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inferbench",
        description="InferBench — LLM Inference Optimization & Benchmarking Engine",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML configuration.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("compare", help="Preview the bounded standard-generation comparison.",
                         add_help=False)

    # generate
    gen_p = subparsers.add_parser("generate", help="Run autoregressive text generation.")
    gen_p.add_argument("--prompt", type=str, required=True, help="Input prompt text.")
    gen_p.add_argument("--max-tokens", type=int, default=64, help="Maximum new tokens.")
    gen_p.add_argument("--model", type=str, default=None, help="Hugging Face model name.")
    gen_p.add_argument("--backend", choices=["pytorch", "mlx"], default="pytorch")
    gen_p.add_argument("--precision", choices=["fp16", "int8", "int4"], default="fp16")
    gen_p.add_argument("--temperature", type=float, default=0.0)
    gen_p.add_argument("--top-k", type=int, default=0)
    gen_p.add_argument("--top-p", type=float, default=1.0)
    cache_group = gen_p.add_mutually_exclusive_group()
    cache_group.add_argument("--cache", action="store_true", help="Enable KV cache (default).")
    cache_group.add_argument("--no-cache", action="store_true", help="Disable KV cache.")

    # benchmark
    bench_p = subparsers.add_parser("benchmark", help="Run reproducible benchmark experiments.")
    bench_p.add_argument(
        "--experiment",
        choices=[
            "kv-cache",
            "context-scaling",
            "quantization",
            "batch-scaling",
            "numerical-stability",
            "performance",
        ],
        default=None,
    )
    bench_p.add_argument("--all", action="store_true", help="Run all 6 experiments.")
    bench_p.add_argument("--repeats", type=int, default=None, help="Timed repeats per config.")
    bench_p.add_argument("--backend", choices=["pytorch", "mlx"], default="mlx")

    # evaluate
    eval_p = subparsers.add_parser("evaluate", help="Evaluate model perplexity on WikiText-2.")
    eval_p.add_argument("--dataset", type=str, default="wikitext-2")
    eval_p.add_argument("--backend", choices=["pytorch", "mlx"], default="pytorch")
    eval_p.add_argument("--precision", choices=["fp16", "int8", "int4"], default="fp16")
    eval_p.add_argument("--max-samples", type=int, default=32)

    # report
    rep_p = subparsers.add_parser("report", help="Generate plots and RESEARCH_REPORT.md.")
    rep_p.add_argument("--output", type=str, default="RESEARCH_REPORT.md")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args, remaining = parser.parse_known_args(argv)
    if args.command == "compare":
        from inferbench.compare import main as compare_main

        return compare_main(remaining)
    if remaining:
        parser.error("unrecognized arguments: " + " ".join(remaining))

    from experiments.batch_scaling import run_batch_scaling
    from experiments.cache_comparison import run_cache_comparison
    from experiments.context_scaling import run_context_scaling
    from experiments.numerical_stability import run_numerical_stability
    from experiments.performance_optimization import run_performance_optimization
    from experiments.quantization_comparison import run_quantization_comparison
    from inferbench.config import load_config, set_seed
    from inferbench.evaluation.dataset import build_token_chunks, load_wikitext2
    from inferbench.evaluation.perplexity import compute_pytorch_perplexity
    from inferbench.inference.baseline import generate_baseline
    from inferbench.inference.cached import generate_cached
    from inferbench.model_loader import load_pytorch_model
    from inferbench.optimization.mlx_backend import (
        compute_mlx_perplexity,
        generate_mlx,
        load_mlx_model,
    )
    from inferbench.reporting.report import generate_research_report

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    if args.command == "generate":
        model_name = args.model or cfg.model.name
        do_sample = args.temperature > 0.0
        if args.backend == "mlx":
            handle = load_mlx_model(model_name=model_name, precision=args.precision)
            res = generate_mlx(
                handle,
                args.prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            print(res.text)
            print(
                f"\n[MLX {args.precision.upper()}] tokens={res.generated_tokens} "
                f"ttft={res.ttft_s*1000:.1f}ms total={res.total_time_s*1000:.1f}ms "
                f"throughput={res.generated_tokens / max(res.total_time_s, 1e-6):.2f} tok/s"
            )
            return 0

        loaded = load_pytorch_model(
            model_name=model_name,
            revision=cfg.model.revision,
            device=cfg.model.device,
            dtype=cfg.model.dtype,
        )
        fn = generate_baseline if args.no_cache else generate_cached
        res = fn(
            loaded.model,
            loaded.tokenizer,
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            do_sample=do_sample,
            max_context_length=cfg.model.max_context_length,
        )
        mode = "NO-CACHE" if args.no_cache else "KV-CACHE"
        print(res.texts[0])
        print(
            f"\n[PyTorch {mode} ({loaded.device})] tokens={res.generated_tokens} "
            f"ttft={res.ttft_s*1000:.1f}ms total={res.total_time_s*1000:.1f}ms "
            f"throughput={res.generated_tokens / max(res.total_time_s, 1e-6):.2f} tok/s"
        )
        return 0

    if args.command == "benchmark":
        if not args.all and args.experiment is None:
            parser.error("Specify --experiment <name> or --all.")

        experiments = (
            [
                "kv-cache",
                "context-scaling",
                "quantization",
                "batch-scaling",
                "numerical-stability",
                "performance",
            ]
            if args.all
            else [args.experiment]
        )

        dispatch = {
            "kv-cache": lambda: run_cache_comparison(cfg, repeats=args.repeats),
            "context-scaling": lambda: run_context_scaling(cfg, repeats=args.repeats),
            "quantization": lambda: run_quantization_comparison(cfg, repeats=args.repeats),
            "batch-scaling": lambda: run_batch_scaling(cfg, repeats=args.repeats),
            "numerical-stability": lambda: run_numerical_stability(cfg),
            "performance": lambda: run_performance_optimization(cfg, repeats=args.repeats),
        }

        outputs = {}
        for exp in experiments:
            print(f"=== Running experiment: {exp} ===")
            outputs[exp] = dispatch[exp]()
        print(json.dumps(outputs, indent=2))
        return 0

    if args.command == "evaluate":
        texts = load_wikitext2(split=cfg.evaluation.split, max_samples=args.max_samples)
        if args.backend == "mlx":
            handle = load_mlx_model(model_name=cfg.model.name, precision=args.precision)
            chunks = build_token_chunks(
                texts,
                handle.tokenizer,
                max_length=cfg.evaluation.max_length,
                stride=cfg.evaluation.stride,
            )
            stats = compute_mlx_perplexity(handle, chunks)
        else:
            loaded = load_pytorch_model(
                model_name=cfg.model.name,
                revision=cfg.model.revision,
                device=cfg.model.device,
                dtype=cfg.model.dtype,
            )
            chunks = build_token_chunks(
                texts,
                loaded.tokenizer,
                max_length=cfg.evaluation.max_length,
                stride=cfg.evaluation.stride,
            )
            stats = compute_pytorch_perplexity(loaded.model, chunks, device=loaded.device)

        print(json.dumps({"dataset": args.dataset, "backend": args.backend, **stats}, indent=2))
        return 0

    if args.command == "report":
        out = generate_research_report(
            results_dir=cfg.paths.results_dir,
            figures_dir=cfg.paths.figures_dir,
            output_path=args.output,
        )
        print(f"Report generated: {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
