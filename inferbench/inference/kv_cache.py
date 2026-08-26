"""Custom KV cache implementation with consistency checks and memory accounting."""

from __future__ import annotations

import torch

from inferbench.optimization.numerical import validate_tensor_dims


class KVCacheMismatchError(ValueError):
    """Raised when incoming key/value tensors violate cache invariants."""


class KVCache:
    """Layer-indexed key-value cache for autoregressive transformer decoding.

    Expects tensors of shape [batch_size, num_heads, seq_len, head_dim].
    """

    def __init__(self, num_layers: int, max_seq_len: int | None = None) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self._keys: list[torch.Tensor | None] = [None] * num_layers
        self._values: list[torch.Tensor | None] = [None] * num_layers

    def _validate_layer(self, layer_idx: int) -> None:
        if not (0 <= layer_idx < self.num_layers):
            raise KVCacheMismatchError(
                f"layer_idx={layer_idx} out of range [0, {self.num_layers - 1}]."
            )

    def update(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new key/value states for `layer_idx` and return the full cached pair."""
        self._validate_layer(layer_idx)
        validate_tensor_dims(key, 4, name="key")
        validate_tensor_dims(value, 4, name="value")
        if key.shape != value.shape:
            raise KVCacheMismatchError(
                f"Key shape {tuple(key.shape)} does not match value shape {tuple(value.shape)}."
            )

        prev_k = self._keys[layer_idx]
        prev_v = self._values[layer_idx]

        if prev_k is None or prev_v is None:
            new_k, new_v = key, value
        else:
            if (
                prev_k.shape[0] != key.shape[0]
                or prev_k.shape[1] != key.shape[1]
                or prev_k.shape[3] != key.shape[3]
            ):
                raise KVCacheMismatchError(
                    f"Incoming KV shape {tuple(key.shape)} incompatible with cached shape {tuple(prev_k.shape)}."
                )
            if prev_k.device != key.device or prev_k.dtype != key.dtype:
                raise KVCacheMismatchError(
                    f"Device/dtype mismatch: cached=({prev_k.device}, {prev_k.dtype}), "
                    f"incoming=({key.device}, {key.dtype})."
                )
            new_k = torch.cat([prev_k, key], dim=2)
            new_v = torch.cat([prev_v, value], dim=2)

        if self.max_seq_len is not None and new_k.shape[2] > self.max_seq_len:
            raise KVCacheMismatchError(
                f"KV cache sequence length {new_k.shape[2]} exceeds max_seq_len={self.max_seq_len}."
            )

        self._keys[layer_idx] = new_k
        self._values[layer_idx] = new_v
        return new_k, new_v

    def get(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return cached (key, value) for a given layer, or (None, None) if empty."""
        self._validate_layer(layer_idx)
        return self._keys[layer_idx], self._values[layer_idx]

    @property
    def seq_len(self) -> int:
        """Current cached sequence length (from layer 0)."""
        k0 = self._keys[0]
        return 0 if k0 is None else int(k0.shape[2])

    def reset(self) -> None:
        """Clear all cached key/value tensors."""
        self._keys = [None] * self.num_layers
        self._values = [None] * self.num_layers

    def memory_bytes(self) -> int:
        """Return total bytes currently allocated by cached key/value tensors."""
        total = 0
        for k, v in zip(self._keys, self._values):
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        return total

    def memory_mb(self) -> float:
        """Return cached memory footprint in MiB."""
        return self.memory_bytes() / (1024**2)


def estimate_kv_cache_memory_bytes(
    num_layers: int,
    batch_size: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> int:
    """Analytically estimate KV cache memory in bytes (2 tensors per layer)."""
    return 2 * num_layers * batch_size * num_kv_heads * seq_len * head_dim * dtype_bytes
