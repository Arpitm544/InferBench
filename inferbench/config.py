"""Centralized configuration, device detection, seeding, and hardware introspection."""

from __future__ import annotations

import os
import platform
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import yaml


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str = "main"
    dtype: str = "float16"
    device: str = "auto"
    max_context_length: int = 2048


@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_k: int = 50
    top_p: float = 1.0
    do_sample: bool = False


@dataclass
class BenchmarkConfig:
    warmup_runs: int = 2
    repeats: int = 5
    prompt: str = "Explain the key principles of machine learning and neural networks in detail."
    max_new_tokens: int = 64
    context_lengths: list[int] = field(default_factory=lambda: [128, 256, 512, 1024])
    batch_sizes: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    quantization_precisions: list[str] = field(default_factory=lambda: ["fp16", "int8", "int4"])


@dataclass
class EvaluationConfig:
    dataset: str = "wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    split: str = "test"
    max_samples: int = 32
    stride: int = 256
    max_length: int = 512


@dataclass
class PathsConfig:
    results_dir: str = "results"
    figures_dir: str = "figures"


@dataclass
class InferBenchConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    seed: int = 42


def load_config(config_path: str | Path | None = None) -> InferBenchConfig:
    """Load configuration from a YAML file, falling back to defaults."""
    cfg = InferBenchConfig()
    if config_path is None:
        return cfg

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    if "model" in raw:
        cfg.model = ModelConfig(**{**cfg.model.__dict__, **raw["model"]})
    if "generation" in raw:
        cfg.generation = GenerationConfig(**{**cfg.generation.__dict__, **raw["generation"]})
    if "benchmark" in raw:
        cfg.benchmark = BenchmarkConfig(**{**cfg.benchmark.__dict__, **raw["benchmark"]})
    if "evaluation" in raw:
        cfg.evaluation = EvaluationConfig(**{**cfg.evaluation.__dict__, **raw["evaluation"]})
    if "paths" in raw:
        cfg.paths = PathsConfig(**{**cfg.paths.__dict__, **raw["paths"]})
    if "seed" in raw:
        cfg.seed = int(raw["seed"])

    return cfg


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, PyTorch, and MLX (if available)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import mlx.core as mx

        mx.random.seed(seed)
    except ImportError:
        pass


def detect_device(preferred: str = "auto") -> torch.device:
    """Automatically detect the best available compute device (CUDA -> MPS -> CPU)."""
    if preferred != "auto":
        if preferred == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        if preferred == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        return torch.device(preferred)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    """Map string dtype to torch.dtype, guarding unsupported CPU/MPS combinations."""
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = dtype_str.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_str}'. Choose from {list(mapping.keys())}.")

    dtype = mapping[key]
    if device.type == "cpu" and dtype == torch.float16:
        # PyTorch CPU float16 matmul/softmax kernels are incomplete; fall back safely to float32.
        return torch.float32
    return dtype


def collect_hardware_info() -> dict[str, Any]:
    """Collect system hardware, OS, and ML framework metadata for reproducibility."""
    mem = psutil.virtual_memory()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "pid": os.getpid(),
    }
    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)

    try:
        import mlx.core as mx

        info["mlx_version"] = getattr(mx, "__version__", "installed")
        info["mlx_default_device"] = str(mx.default_device())
    except ImportError:
        info["mlx_version"] = None

    return info
