# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Measure KV-cache storage against KVCacheEstimate on real models.

This is a calibration driver, not a serving allocator.  It loads a checkpoint
once per policy, runs one forward per token length with a fresh cache, and
reports:

* the unique retained backing-storage bytes of the actual dense cache and the
  runtime storage accounting for quantized policies (which excludes shared
  codebooks), reported separately from the dense cache's logical K/V payload;
* the current dense KVCacheEstimate for the same checkpoint;
* the TurboQuant packed-storage formula, when the checkpoint has only full
  attention layers (the case TurboQuantDynamicCache supports);
* the forward-time CUDA allocation / free-memory delta separately when running
  on CUDA, because that number also contains activations and allocator
  workspace.

For full-attention layers the dense estimate is expected to match the measured
dense logical payload. Sliding-window layers retain window - 1 cached tokens
while KVCacheEstimate budgets the full window, so their logical payload can be
one token per sliding layer below the estimate. Retained backing storage can
exceed that payload while a cache keeps a view into a larger allocation. A
policy row makes the gap visible: KVCacheEstimate currently only models the
dense dtype and does not consume TurboQuantConfig / SealKVConfig.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch

from gptqmodel import GPTQModel, KVBitsConfig, SealKVConfig, TurboQuantConfig
from gptqmodel.models.ports.runtime import DummyLayer, id_tensor_storage
from gptqmodel.utils.turboquant import make_kv_quant_cache


def _dense_bytes(cache) -> tuple[int, list[int]]:
    """Unique backing-storage bytes retained by the dense K/V cache.

    A sliding-window layer stores its tail as a view into the full prefill
    allocation, so ``numel() * element_size()`` reports logical payload rather
    than live storage. Each backing allocation is counted once across all
    layers and attributed to the first layer that references it.
    """

    seen: set[tuple[torch.device, int, int]] = set()
    per_layer = []
    for layer in cache.layers:
        total = 0
        for name in ("keys", "values"):
            tensor = getattr(layer, name, None)
            if tensor is None:
                continue
            key = id_tensor_storage(tensor)
            nbytes = key[2]
            if nbytes == 0 or key in seen:
                continue
            seen.add(key)
            total += nbytes
        per_layer.append(total)
    return sum(per_layer), per_layer


def _dense_logical_bytes(cache) -> tuple[int, list[int]]:
    """Logical K/V payload bytes held by each dense cache layer."""

    per_layer = []
    for layer in cache.layers:
        total = 0
        for name in ("keys", "values"):
            tensor = getattr(layer, name, None)
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        per_layer.append(total)
    return sum(per_layer), per_layer


def _quant_bytes(cache) -> tuple[int, list[int]]:
    per_layer = [0 if isinstance(layer, DummyLayer) else layer.storage_bytes() for layer in cache.layers]
    total = sum(per_layer)
    cache_total = cache.storage_bytes()
    if total != cache_total:
        raise AssertionError(f"per-layer quantized storage ({total}) does not match cache storage ({cache_total})")
    return cache_total, per_layer


def _decoder_config(config):
    """Read the language-stack config behind a multimodal wrapper."""

    getter = getattr(config, "get_text_config", None)
    if not callable(getter):
        return config
    try:
        return getter(decoder=True)
    except TypeError:
        return getter()
    except Exception:
        return config


def _read_positive_int(obj, name: str) -> tuple[int | None, bool]:
    """Read a positive int config field; ``False`` means the read was ambiguous."""

    try:
        value = getattr(obj, name, None)
    except Exception:
        return None, False
    if isinstance(value, bool):
        return None, True
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None, True
    return (value if value > 0 else None), True


def _turboquant_expected(
    config,
    estimate,
    policy: TurboQuantConfig,
    tokens: int,
) -> int | None:
    """Packed TurboQuant storage for a full-attention GQA stack, batch=1."""
    if estimate is None or not estimate.is_exact or estimate.mtp_layers:
        return None
    if not estimate.layers:
        return None
    if any(
        layer.kind != "gqa"
        or layer.window
        or layer.compress_rate
        or layer.compressed_dims
        or layer.state_bytes
        or layer.state_unsized
        or layer.indexer_dims
        for layer in estimate.layers
    ):
        return None

    head_dim, ok = _read_positive_int(config, "head_dim")
    if not ok:
        return None
    if head_dim is None:
        hidden_size, hidden_ok = _read_positive_int(config, "hidden_size")
        num_heads, heads_ok = _read_positive_int(config, "num_attention_heads")
        if not (
            hidden_ok
            and heads_ok
            and hidden_size is not None
            and num_heads is not None
            and hidden_size % num_heads == 0
        ):
            return None
        head_dim = hidden_size // num_heads
    kv_heads, kv_ok = _read_positive_int(config, "num_key_value_heads")
    if not kv_ok:
        return None
    if kv_heads is None:
        kv_heads, kv_ok = _read_positive_int(config, "num_attention_heads")
        if not kv_ok or kv_heads is None:
            return None
    expected_dims = 2 * kv_heads * head_dim
    if any(layer.dims != expected_dims for layer in estimate.layers):
        return None
    key_mse_bits = policy.key_bits - (1 if policy.use_qjl else 0)
    # Per (batch, kv-head, token) pair: packed key/value codes, FP32 RMS,
    # FP16 residual norm + packed 1-bit QJL sketch when QJL is enabled.
    per_vector = (
        (head_dim * key_mse_bits + 7) // 8
        + 4  # key RMS, FP32
        + (2 + (head_dim + 7) // 8 if policy.use_qjl else 0)
        + (head_dim * policy.value_bits + 7) // 8
        + 4  # value RMS, FP32
    )
    total = len(estimate.layers) * tokens * kv_heads * per_vector
    if policy.center_keys and tokens >= policy.center_min_tokens:
        # Frozen per-(batch, kv-head) channel mean, retained once per layer.
        total += len(estimate.layers) * 4 * kv_heads * head_dim
    return total


def _policy(name: str):
    if name == "dense":
        return None
    if name == "turbo_k4v4":
        return TurboQuantConfig(key_bits=4, value_bits=4)
    if name == "turbo_k4v2":
        return TurboQuantConfig(key_bits=4, value_bits=2)
    if name == "sealkv_k4v2":
        return SealKVConfig(bits=KVBitsConfig(4, 2))
    raise ValueError(f"unknown policy `{name}`")


def _resolve_cuda_device(device: str) -> torch.device | None:
    target = torch.device(device)
    if target.type != "cuda":
        return None
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable")
    index = target.index if target.index is not None else torch.cuda.current_device()
    return torch.device("cuda", index)


def _sync(device: torch.device | None) -> None:
    if device is not None:
        torch.cuda.synchronize(device)


def _empty_cache(device: torch.device | None) -> None:
    if device is not None:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def _memory_snapshot(device: torch.device | None) -> tuple[int | None, int | None]:
    if device is None:
        return None, None
    return torch.cuda.memory_allocated(device), torch.cuda.mem_get_info(device)[0]


def _measure_model(
    model_path: Path,
    policy_name: str,
    tokens_list: list[int],
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> list[dict[str, Any]]:
    policy = _policy(policy_name)
    model = GPTQModel.load(
        str(model_path),
        device=device,
        dtype=dtype,
        kv=policy,
    )
    config = model.model.config
    text_config = _decoder_config(config)
    vocab_size = getattr(text_config, "vocab_size", None)
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("model config does not declare a positive vocab_size")
    cuda_device = _resolve_cuda_device(device)
    budget = model.budget()
    estimate = budget.kv_cache
    rows: list[dict[str, Any]] = []
    try:
        # Warm up the runtime so the first row is not paying for lazy kernels.
        warm = torch.randint(0, vocab_size, (1, 8), device=device)
        with torch.no_grad():
            model.model(warm, use_cache=False)
        _sync(cuda_device)

        for tokens in tokens_list:
            gc.collect()
            _empty_cache(cuda_device)
            ids = torch.randint(0, vocab_size, (1, tokens), device=device)
            cache = make_kv_quant_cache(config, policy)
            _sync(cuda_device)
            before_allocated, before_free = _memory_snapshot(cuda_device)
            with torch.no_grad():
                output = model.model(ids, cache=cache, use_cache=True)
            _sync(cuda_device)
            after_allocated, after_free = _memory_snapshot(cuda_device)
            result_cache = getattr(output, "cache", None)
            if result_cache is None:
                result_cache = cache

            if policy is None:
                actual, per_layer = _dense_bytes(result_cache)
                logical, per_layer_logical = _dense_logical_bytes(result_cache)
            else:
                actual, per_layer = _quant_bytes(result_cache)
                # Quantized storage accounting reports the policy's retained
                # payload, so mirror it instead of synthesizing a dense view.
                logical, per_layer_logical = actual, per_layer

            dense_estimate = estimate.kv_bytes_for(tokens) if estimate is not None else None
            per_layer_dense = []
            if estimate is not None:
                for layer in estimate.layers:
                    single = dataclasses.replace(estimate, layers=(layer,))
                    per_layer_dense.append(single.kv_bytes_for(tokens))

            predicted_policy = (
                _turboquant_expected(text_config, estimate, policy, tokens)
                if isinstance(policy, TurboQuantConfig)
                else None
            )
            per_layer_max_abs_delta = None
            per_layer_logical_max_abs_delta = None
            if estimate is not None and len(per_layer) == len(per_layer_dense):
                per_layer_max_abs_delta = max(
                    (abs(actual_i - expected_i) for actual_i, expected_i in zip(per_layer, per_layer_dense)),
                    default=0,
                )
                per_layer_logical_max_abs_delta = max(
                    (abs(logical_i - expected_i) for logical_i, expected_i in zip(per_layer_logical, per_layer_dense)),
                    default=0,
                )
            # For dense caches, ``actual`` is unique retained backing storage
            # and ``logical`` is the payload KVCacheEstimate models.
            rows.append(
                {
                    "model": model_path.name,
                    "model_path": str(model_path),
                    "dtype": str(dtype).replace("torch.", ""),
                    "policy": policy_name,
                    "tokens": tokens,
                    "actual_cache_bytes": actual,
                    "actual_cache_per_token": actual / tokens if tokens else 0,
                    "logical_cache_bytes": logical,
                    "dense_estimate_bytes": dense_estimate,
                    "actual_vs_dense_estimate": (actual / dense_estimate if dense_estimate else None),
                    "logical_vs_dense_estimate": (logical / dense_estimate if dense_estimate else None),
                    "turboquant_predicted_bytes": predicted_policy,
                    "policy_prediction_error_bytes": (None if predicted_policy is None else actual - predicted_policy),
                    "per_layer_actual": per_layer,
                    "per_layer_logical": per_layer_logical,
                    "per_layer_dense_estimate": per_layer_dense,
                    "per_layer_max_abs_delta": per_layer_max_abs_delta,
                    "per_layer_logical_max_abs_delta": per_layer_logical_max_abs_delta,
                    "weights_bytes": budget.weights_bytes,
                    "device_free_bytes_after_forward": after_free,
                    # This is the whole forward allocation delta, including
                    # activations and allocator workspace; it is not a
                    # cache-only measurement.
                    "forward_allocated_delta_bytes": (
                        None
                        if after_allocated is None or before_allocated is None
                        else after_allocated - before_allocated
                    ),
                    "forward_free_delta_bytes": (
                        None if before_free is None or after_free is None else before_free - after_free
                    ),
                    "budget_policy_repr": str(getattr(model, "kv_quant", None)),
                    "budget_max_context_tokens": budget.max_context_tokens(),
                }
            )
            # Drop every local reference before the next row's memory snapshot.
            del result_cache, output, cache
            gc.collect()
            _empty_cache(cuda_device)
    finally:
        del model
        gc.collect()
        _empty_cache(cuda_device)
    return rows


def _print_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        dense = row["dense_estimate_bytes"]
        target = row["turboquant_predicted_bytes"]
        ratio = row["actual_vs_dense_estimate"]
        dense_text = "n/a" if dense is None else str(dense)
        target_text = "n/a" if target is None else str(target)
        ratio_text = "n/a" if ratio is None else f"{ratio:.4f}"
        print(
            f"{row['model']} {row['policy']} tokens={row['tokens']} "
            f"actual={row['actual_cache_bytes']} "
            f"logical={row['logical_cache_bytes']} "
            f"dense_est={dense_text} "
            f"ratio={ratio_text} "
            f"turbo_pred={target_text} "
            f"budget_policy={row['budget_policy_repr']}"
        )


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, type=Path)
    parser.add_argument("--tokens", nargs="+", type=_positive_int, default=[128, 512, 1024])
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["dense", "turbo_k4v4", "turbo_k4v2", "sealkv_k4v2"],
        choices=["dense", "turbo_k4v4", "turbo_k4v2", "sealkv_k4v2"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    try:
        target = torch.device(args.device)
    except RuntimeError as exc:
        print(f"error: invalid device {args.device!r}: {exc}", file=sys.stderr)
        return 2
    if target.type == "cuda" and not torch.cuda.is_available():
        print("error: CUDA is not available", file=sys.stderr)
        return 2

    rows: list[dict[str, Any]] = []
    for model_path in args.models:
        for policy in args.policies:
            try:
                rows.extend(
                    _measure_model(
                        model_path=model_path,
                        policy_name=policy,
                        tokens_list=args.tokens,
                        device=args.device,
                    )
                )
            except Exception as exc:
                print(f"FAILED {model_path} {policy}: {type(exc).__name__}: {exc}", file=sys.stderr)

    _print_rows(rows)
    if args.json is not None:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
