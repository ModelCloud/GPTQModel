#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Decode and prefill throughput for an NVFP4 checkpoint.

Loads an unquantized model and/or a saved NVFP4 checkpoint through
``GPTQModel.load`` and measures greedy decode and full-prefill throughput.
``--portable`` disables the fused W4A16 GEMM so the Torch tile decoder can be
measured on the same checkpoint and harness.

Example:
    python scripts/benchmark_nvfp4_throughput.py \
        --dense-model Qwen/Qwen2.5-0.5B-Instruct \
        --quantized-model /path/to/nvfp4-checkpoint
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import gptqmodel.nn_modules.qlinear.nvfp4 as nvfp4_module
from gptqmodel import DtypeConfig, GPTQModel, PlacementConfig


def _device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA or ROCm device.")
    return device


def _load(path: str, device: torch.device, dtype: torch.dtype):
    model = GPTQModel.load(path, placement=PlacementConfig(device=device), dtypes=DtypeConfig.from_compute(dtype))
    model.model.eval()
    return model


def _decode_tokens_per_second(model, device, warmup: int, tokens: int) -> float:
    ids = torch.randint(100, 1000, (1, 32), device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model.generate(ids, max_new_tokens=8, do_sample=False, pad_token_id=0)
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = model.generate(ids, max_new_tokens=tokens, do_sample=False, pad_token_id=0)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return (out.shape[1] - ids.shape[1]) / elapsed


def _prefill_tokens_per_second(model, device, tokens: int, repeat: int) -> float:
    ids = torch.randint(100, 1000, (1, tokens), device=device)
    with torch.inference_mode():
        for _ in range(3):
            model.model(ids)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeat):
            model.model(ids)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / repeat
    return tokens / elapsed


def _summarize(model, name: str) -> None:
    modules = [module for module in model.model.modules() if isinstance(module, nvfp4_module.NVFP4Linear)]
    print(f"{name}: nvfp4_layers={len(modules)}")
    if modules:
        module = modules[0]
        print(
            f"  first weight={tuple(module.weight.shape)} {module.weight.dtype} "
            f"scales={tuple(module.weight_scale.shape)} {module.weight_scale.dtype} "
            f"global_scale={float(module.weight_scale_2)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-model", help="unquantized model path or hub id")
    parser.add_argument("--quantized-model", help="saved NVFP4 checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--prefill-tokens", type=int, default=512)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument(
        "--only", default="both", choices=("both", "dense", "quantized")
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="disable the fused W4A16 GEMM and use the Torch tile decoder",
    )
    args = parser.parse_args()
    if args.only in ("both", "dense") and not args.dense_model:
        parser.error("--dense-model is required when --only is dense or both")
    if args.only in ("both", "quantized") and not args.quantized_model:
        parser.error("--quantized-model is required when --only is quantized or both")

    device = _device(args.device)
    dtype = getattr(torch, args.dtype)
    if args.portable:
        nvfp4_module.nvfp4_w4a16_available = lambda device=None: False

    runs = []
    if args.only in ("both", "dense"):
        runs.append(("dense", args.dense_model))
    if args.only in ("both", "quantized"):
        runs.append(("nvfp4", args.quantized_model))

    for name, path in runs:
        model = _load(path, device, dtype)
        _summarize(model, name)
        print(
            f"{name} decode_tok_s="
            f"{_decode_tokens_per_second(model, device, 2, args.decode_tokens):.2f}"
        )
        print(
            f"{name} prefill_tok_s="
            f"{_prefill_tokens_per_second(model, device, args.prefill_tokens, args.repeat):.2f}"
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
