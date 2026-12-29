#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Interleaved A/B benchmark for the gfx1201 native HIP MDBF path."""

from __future__ import annotations

import argparse
import json
import os

import torch

from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
from gptqmodel.nn_modules.qlinear.mdbf_triton import MDBFTritonLinear
from gptqmodel.utils import mdbf_native_hip
from scripts.bench_ab import ab, format_result, self_check


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _build_modules(
    in_features: int,
    out_features: int,
    *,
    target_bits: float,
    envelope_rank: int,
    paths: int,
) -> tuple[MDBFLinear, MDBFTritonLinear]:
    common = {
        "bias": True,
        "target_bits": target_bits,
        "envelope_rank": envelope_rank,
        "paths": paths,
        "admm_steps": 0,
        "register_buffers": True,
    }
    eager = MDBFLinear(1, in_features, out_features, **common)
    triton = MDBFTritonLinear(1, in_features, out_features, **common)
    generator = torch.Generator().manual_seed(0)
    state = {}
    for name, tensor in eager.named_buffers():
        if tensor is None:
            continue
        if "signs" in name:
            value = torch.randint(0, 256, tensor.shape, generator=generator, dtype=torch.uint8)
        elif name == "bias":
            value = torch.randn(tensor.shape, generator=generator) * 0.1
        else:
            value = (torch.randn(tensor.shape, generator=generator) * 0.1).half()
        state[name] = value
    eager.load_state_dict(state)
    triton.load_state_dict(state)
    return eager.cuda().eval(), triton.cuda().eval()


def _error_ratio(expected: torch.Tensor, actual: torch.Tensor) -> float:
    expected_f32 = expected.float()
    actual_f32 = actual.float()
    error = (actual_f32 - expected_f32).abs()
    if expected.dtype == torch.bfloat16 and error.numel():
        # Compare against the visible BF16 output; one output ULP is the
        # mandatory rounding step, not an arithmetic regression.
        step = (torch.nextafter(expected, actual).float() - expected.float()).abs()
        error = (error - step).clamp_min(0)
    tolerance = 2e-3 + 2e-3 * expected_f32.abs()
    return float((error / tolerance).max())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--target-bits", type=float, default=1.5)
    parser.add_argument("--envelope-rank", type=int, default=2)
    parser.add_argument("--paths", type=int, default=1)
    parser.add_argument(
        "--dtypes",
        default="float16,bfloat16,float32",
        help="comma-separated activation dtypes",
    )
    parser.add_argument(
        "--batches",
        default="1,4,16,512,2048",
        help="comma-separated token counts",
    )
    parser.add_argument(
        "--baselines",
        default="triton,eager",
        help="comma-separated baselines: triton,eager",
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--iters-decode", type=int, default=10)
    parser.add_argument("--iters-prefill", type=int, default=5)
    parser.add_argument("--warm-gpu-seconds", type=float, default=1.0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("this benchmark requires a CUDA or ROCm GPU")
    if not mdbf_native_hip.available():
        parser.error("the gfx1200/gfx1201 native MDBF HIP extension is unavailable")

    batches = [int(value) for value in args.batches.split(",")]
    dtypes = [_DTYPES[value.strip()] for value in args.dtypes.split(",")]
    baselines = [value.strip() for value in args.baselines.split(",")]
    for name in baselines:
        if name not in {"triton", "eager"}:
            parser.error(f"unsupported baseline: {name}")

    device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    print(
        f"device={device_name} torch={torch.__version__} "
        f"ROCBLAS_USE_HIPBLASLT={os.environ.get('ROCBLAS_USE_HIPBLASLT')}"
    )

    probe_a = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    probe_b = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    control = self_check(
        lambda: probe_a @ probe_b,
        rounds=args.rounds,
        iters=args.iters_decode,
        warm_gpu_seconds=args.warm_gpu_seconds,
    )
    print(format_result("self-check", control))

    with torch.inference_mode():
        for dtype in dtypes:
            eager_module, triton = _build_modules(
                args.in_features,
                args.out_features,
                target_bits=args.target_bits,
                envelope_rank=args.envelope_rank,
                paths=args.paths,
            )
            print(
                f"dtype={dtype} native=mdbf_native_hip.linear "
                f"triton={type(triton).__name__} "
                f"eager={type(eager_module).__name__}"
            )
            for batch in batches:
                inputs = torch.randn(batch, args.in_features, dtype=dtype, device="cuda")

                def native_call():
                    return mdbf_native_hip.linear(
                        inputs,
                        triton.mdbf_u_signs,
                        triton.mdbf_u_row,
                        triton.mdbf_u_rank,
                        triton.mdbf_v_signs,
                        triton.mdbf_v_row,
                        triton.mdbf_v_rank,
                        triton.bias,
                        use_fp16=dtype == torch.float16,
                    )

                calls = {
                    "triton": lambda: triton(inputs),
                    "eager": lambda: eager_module(inputs),
                }
                iterations = args.iters_decode if batch <= 16 else args.iters_prefill
                for baseline_name in baselines:
                    baseline_call = calls[baseline_name]
                    expected = baseline_call()
                    actual = native_call()
                    error_ratio = _error_ratio(expected, actual)
                    result = ab(
                        baseline_call,
                        native_call,
                        rounds=args.rounds,
                        iters=iterations,
                        warmup=2,
                        warm_gpu_seconds=0.0,
                    )
                    print(
                        format_result(
                            f"{str(dtype).removeprefix('torch.')} M={batch} vs {baseline_name}",
                            result,
                        )
                    )
                    print(
                        json.dumps(
                            {
                                "dtype": str(dtype).removeprefix("torch."),
                                "M": batch,
                                "baseline": baseline_name,
                                "baseline_ms": result.baseline.median,
                                "native_ms": result.candidate.median,
                                "speedup": result.speedup,
                                "noise_pct": result.noise_floor * 100.0,
                                "verdict": result.verdict(),
                                "max_tolerance_ratio": error_ratio,
                            }
                        )
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
