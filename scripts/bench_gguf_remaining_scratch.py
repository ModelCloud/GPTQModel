#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure remaining GGUF forward/decode scratch and latency.

Modes:
    gpu-fused       peak ``torch.cuda.max_memory_allocated`` and median CUDA
                    event latency for the GGUF Torch fused forward.
    numpy-decode    ``tracemalloc`` peak and median wall latency for the pure
                    NumPy GGUF block decoders.
    cpp-cpu         ``tracemalloc`` peak and median wall latency for the
                    ``GGUFCppKernel`` Q8_0 activation validity scan.

Run the same command against the pre-change and post-change trees.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
import tracemalloc

import numpy as np
import torch

from gptqmodel.nn_modules.qlinear import gguf as gguf_module
from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel


MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _valid_qweight(
    bits: str, out_features: int, in_features: int, *, seed: int = 2026
) -> torch.Tensor:
    """Deterministic packed blocks with finite FP16 base scales."""

    module = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(seed)
    qweight = torch.randint(
        0, 256, module.qweight.shape, generator=generator, dtype=torch.uint8
    )
    qtype = module.gguf_tensor_qtype
    type_size = module.gguf_type_size
    rows = out_features
    blocks = qweight.view(rows, -1, type_size)
    scale = torch.tensor([0.01], dtype=torch.float16).view(torch.uint8)
    if qtype in {"Q4_0", "Q8_0"}:
        blocks[..., :2] = scale
    elif qtype in {"Q4_K", "Q5_K"}:
        blocks[..., :2] = scale
        blocks[..., 2:4] = scale
    elif qtype == "Q6_K":
        blocks[..., 208:210] = scale
    return qweight


def _gpu_fused(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable for gpu-fused mode")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dtype = _DTYPES[args.dtype]
    module = GGUFTorchLinear(
        bits=args.qtype,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=args.in_features,
        out_features=args.out_features,
        bias=bool(args.bias),
        register_buffers=True,
    ).eval()
    module.qweight.copy_(
        _valid_qweight(args.qtype, args.out_features, args.in_features)
    )
    if module.bias is not None:
        generator = torch.Generator().manual_seed(7)
        module.bias.copy_(
            torch.randn(args.out_features, generator=generator, dtype=torch.float32)
            * 0.01
        )
    module = module.to(device)
    x = torch.randn(
        args.rows,
        args.in_features,
        dtype=dtype,
        device=device,
        generator=torch.Generator(device=device).manual_seed(11),
    )

    def fn():
        return module(x)

    with torch.inference_mode():
        for _ in range(3):
            warm = fn()
            del warm
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del output

        samples: list[float] = []
        inner = 5
        for _ in range(args.repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(inner):
                fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) / inner)

    print(
        json.dumps(
            {
                "mode": "gpu-fused",
                "qtype": args.qtype,
                "dtype": args.dtype,
                "shape": [args.in_features, args.out_features],
                "rows": args.rows,
                "bias": bool(args.bias),
                "peak_mib": peak / MIB,
                "median_ms": statistics.median(samples),
            }
        )
    )


def _numpy_decode(args: argparse.Namespace) -> None:
    qtypes = (
        ["Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q5_0", "Q2_0", "TQ1_0", "TQ2_0",
         "MXFP4", "NVFP4", "Q8_1", "Q8_K", "Q1_0"]
        if args.qtype == "all"
        else [args.qtype]
    )
    for qtype in qtypes:
        info = gguf_module._GGUF_TYPE_INFO[qtype]
        blocks = args.in_features // info["block_size"]
        qweight = _valid_qweight(
            qtype.lower(), args.rows, args.in_features, seed=2026
        ).numpy()
        if qweight.shape[1] != blocks * info["type_size"]:
            raise SystemExit(f"qtype {qtype} does not match requested width")

        with np.errstate(all="ignore"):
            gguf_module._dequantize_gguf_tensor_numpy(qweight, qtype)
        gc.collect()
        tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            with np.errstate(all="ignore"):
                output = gguf_module._dequantize_gguf_tensor_numpy(qweight, qtype)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        del output

        samples: list[float] = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            with np.errstate(all="ignore"):
                output = gguf_module._dequantize_gguf_tensor_numpy(qweight, qtype)
            samples.append((time.perf_counter() - start) * 1000.0)
            del output
        print(
            json.dumps(
                {
                    "mode": "numpy-decode",
                    "qtype": qtype,
                    "rows": args.rows,
                    "in_features": args.in_features,
                    "peak_mib": (peak - baseline) / MIB,
                    "median_ms": statistics.median(samples),
                }
            )
        )


def _cpp_cpu(args: argparse.Namespace) -> None:
    ok, error = GGUFCppKernel.cached_validate_once()
    if not ok:
        raise SystemExit(f"GGML CPU backend unavailable: {error}")
    qweight = _valid_qweight("q8_0", args.out_features, args.in_features)
    module = GGUFCppKernel(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=args.in_features,
        out_features=args.out_features,
        bias=False,
        register_buffers=True,
        exact_matmul=False,
    ).eval()
    module.load_state_dict({"qweight": qweight}, strict=True)
    x = torch.randn(
        args.rows,
        args.in_features,
        dtype=torch.bfloat16,
        generator=torch.Generator().manual_seed(7),
    )

    with torch.inference_mode():
        warm = module(x)
        del warm
    gc.collect()
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        with torch.inference_mode():
            output = module(x)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del output

    samples: list[float] = []
    with torch.inference_mode():
        for _ in range(args.repeats):
            start = time.perf_counter()
            module(x)
            samples.append((time.perf_counter() - start) * 1000.0)
    print(
        json.dumps(
            {
                "mode": "cpp-cpu",
                "qtype": "Q8_0",
                "shape": [args.in_features, args.out_features],
                "rows": args.rows,
                "peak_mib": (peak - baseline) / MIB,
                "median_ms": statistics.median(samples),
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("gpu-fused", "numpy-decode", "cpp-cpu", "all"),
        default="all",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--qtype", default="q4_k_m")
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bfloat16")
    parser.add_argument("--in-features", type=int, default=14336)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    if args.mode == "gpu-fused":
        _gpu_fused(args)
    elif args.mode == "numpy-decode":
        args.rows = 4096
        args.in_features = 4096
        _numpy_decode(args)
    elif args.mode == "cpp-cpu":
        args.rows = 512
        args.in_features = 8192
        args.out_features = 4096
        _cpp_cpu(args)
    else:
        _gpu_fused(args)
        args.rows = 4096
        args.in_features = 4096
        args.out_features = 4096
        args.qtype = "all"
        _numpy_decode(args)
        args.rows = 512
        args.in_features = 8192
        args.out_features = 4096
        _cpp_cpu(args)


if __name__ == "__main__":
    main()
