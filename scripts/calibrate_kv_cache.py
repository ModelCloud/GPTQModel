# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Measure KV-cache storage against KVCacheEstimate on real models.

This is a calibration driver, not a serving allocator.  It loads a checkpoint
twice (dense and with a runtime KV policy), runs one forward per token length
with a fresh cache, and reports:

* the bytes retained by the actual dense / TurboQuant / SealKV cache;
* the current dense KVCacheEstimate for the same checkpoint;
* the TurboQuant packed-storage formula, when the checkpoint has only full
  attention layers (the case TurboQuantDynamicCache supports);
* the forward-time CUDA allocation / free-memory delta separately, because
  that number also contains activations and allocator workspace.

The dense estimate is expected to match the measured dense cache exactly.
A policy row makes the gap visible: KVCacheEstimate currently only models the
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
from transformers import DynamicCache

from gptqmodel import GPTQModel, KVBitsConfig, SealKVConfig, TurboQuantConfig
from gptqmodel.utils.turboquant import make_kv_quant_cache


def _dense_bytes(cache) -> tuple[int, list[int]]:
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
    per_layer = [layer.storage_bytes() for layer in cache.layers]
    return sum(per_layer), per_layer


def _turboquant_expected(
    config,
    estimate,
    policy: TurboQuantConfig,
    tokens: int,
) -> int | None:
    """Packed TurboQuant storage for a full-attention GQA stack, batch=1."""
    if estimate is None or not estimate.is_exact:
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

    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    key_mse_bits = policy.key_bits - (1 if policy.use_qjl else 0)
    # Per (batch, kv-head, token) pair: packed key/value codes, FP32 RMS,
    # FP16 residual norm + packed 1-bit QJL sketch when QJL is enabled.
    per_vector = (
        (head_dim * key_mse_bits + 7) // 8
        + 4  # key RMS, FP32
        + (
            2 + (head_dim + 7) // 8
            if policy.use_qjl
            else 0
        )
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
    budget = model.budget()
    estimate = budget.kv_cache
    rows: list[dict[str, Any]] = []
    try:
        # Warm up the runtime so the first row is not paying for lazy kernels.
        warm = torch.randint(0, config.vocab_size, (1, 8), device=device)
        with torch.no_grad():
            model.model(warm, use_cache=False)
        torch.cuda.synchronize()

        for tokens in tokens_list:
            gc.collect()
            torch.cuda.empty_cache()
            ids = torch.randint(0, config.vocab_size, (1, tokens), device=device)
            cache = (
                DynamicCache(config=config)
                if policy is None
                else make_kv_quant_cache(config, policy)
            )
            torch.cuda.synchronize()
            before_allocated = torch.cuda.memory_allocated()
            before_free = torch.cuda.mem_get_info()[0]
            with torch.no_grad():
                output = model.model(ids, past_key_values=cache, use_cache=True)
            torch.cuda.synchronize()
            after_allocated = torch.cuda.memory_allocated()
            after_free = torch.cuda.mem_get_info()[0]

            if policy is None:
                actual, per_layer = _dense_bytes(output.past_key_values)
            else:
                actual, per_layer = _quant_bytes(output.past_key_values)

            dense_estimate = estimate.kv_bytes_for(tokens) if estimate is not None else None
            per_layer_dense = []
            if estimate is not None:
                for layer in estimate.layers:
                    single = dataclasses.replace(estimate, layers=(layer,))
                    per_layer_dense.append(single.kv_bytes_for(tokens))

            predicted_policy = (
                _turboquant_expected(config, estimate, policy, tokens)
                if isinstance(policy, TurboQuantConfig)
                else None
            )
            rows.append(
                {
                    "model": model_path.name,
                    "model_path": str(model_path),
                    "dtype": str(dtype).replace("torch.", ""),
                    "policy": policy_name,
                    "tokens": tokens,
                    "actual_cache_bytes": actual,
                    "actual_cache_per_token": actual / tokens if tokens else 0,
                    "dense_estimate_bytes": dense_estimate,
                    "actual_vs_dense_estimate": (
                        actual / dense_estimate if dense_estimate else None
                    ),
                    "turboquant_predicted_bytes": predicted_policy,
                    "policy_prediction_error_bytes": (
                        None if predicted_policy is None else actual - predicted_policy
                    ),
                    "per_layer_actual": per_layer,
                    "per_layer_dense_estimate": per_layer_dense,
                    "per_layer_max_abs_delta": (
                        max(
                            (abs(actual_i - expected_i) for actual_i, expected_i in zip(per_layer, per_layer_dense)),
                            default=0,
                        )
                    ),
                    "weights_bytes": budget.weights_bytes,
                    "device_free_bytes_after_forward": after_free,
                    # This is the whole forward allocation delta, including
                    # activations and allocator workspace; it is not a
                    # cache-only measurement.
                    "forward_allocated_delta_bytes": after_allocated - before_allocated,
                    "forward_free_delta_bytes": before_free - after_free,
                    "budget_policy_repr": str(getattr(model, "kv_quant", None)),
                    "budget_max_context_tokens": (
                        budget.max_context_tokens() if budget is not None else None
                    ),
                }
            )
            del output, cache
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def _print_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        dense = row["dense_estimate_bytes"]
        target = row["turboquant_predicted_bytes"]
        print(
            f"{row['model']} {row['policy']} tokens={row['tokens']} "
            f"actual={row['actual_cache_bytes']} "
            f"dense_est={dense} "
            f"ratio={row['actual_vs_dense_estimate']:.4f} "
            f"turbo_pred={target} "
            f"budget_policy={row['budget_policy_repr']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, type=Path)
    parser.add_argument("--tokens", nargs="+", type=int, default=[128, 512, 1024])
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["dense", "turbo_k4v4", "turbo_k4v2", "sealkv_k4v2"],
        choices=["dense", "turbo_k4v4", "turbo_k4v2", "sealkv_k4v2"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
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
        args.json.write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.json}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
