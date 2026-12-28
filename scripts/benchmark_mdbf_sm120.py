#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Interleaved A/B benchmark for the native SM120 MDBF inference path."""

from __future__ import annotations

import argparse
import json

import torch

from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
from gptqmodel.nn_modules.qlinear.mdbf_triton import MDBFTritonLinear
from gptqmodel.utils import mdbf_native_sm120 as native
from scripts.bench_ab import ab, format_result, self_check


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _state(
    in_features: int,
    out_features: int,
    *,
    target_bits: float,
    envelope_rank: int,
    paths: int,
):
    reference = MDBFLinear(
        1,
        in_features,
        out_features,
        bias=True,
        target_bits=target_bits,
        envelope_rank=envelope_rank,
        paths=paths,
        admm_steps=0,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(0)
    state = {}
    for name, tensor in reference.named_buffers():
        if tensor is None:
            continue
        if "signs" in name:
            state[name] = torch.randint(0, 256, tensor.shape, generator=generator, dtype=torch.uint8)
        elif name == "bias":
            state[name] = torch.randn(tensor.shape, generator=generator) * 0.1
        else:
            state[name] = (torch.randn(tensor.shape, generator=generator) * 0.1).half()
    return state


def _build_baseline(
    in_features: int,
    out_features: int,
    *,
    target_bits: float,
    envelope_rank: int,
    paths: int,
    state: dict,
):
    baseline = MDBFTritonLinear(
        1,
        in_features,
        out_features,
        bias=True,
        target_bits=target_bits,
        envelope_rank=envelope_rank,
        paths=paths,
        admm_steps=0,
        register_buffers=True,
    )
    baseline.load_state_dict(state)
    return baseline.cuda().eval()


def _arguments(module):
    return (
        module.mdbf_u_signs,
        module.mdbf_u_row,
        module.mdbf_u_rank,
        module.mdbf_v_signs,
        module.mdbf_v_row,
        module.mdbf_v_rank,
        module.bias,
    )


def _error_ratio(reference, candidate, inputs):
    expected = reference(inputs)
    actual = candidate(inputs)
    error = (actual.float() - expected.float()).abs()
    if expected.dtype == torch.bfloat16 and error.numel():
        # Compare against the visible BF16 output; one output ULP is the
        # mandatory rounding step, not an arithmetic regression.
        step = (torch.nextafter(expected, actual).float() - expected.float()).abs()
        error = (error - step).clamp_min(0)
    tolerance = 2e-3 + 2e-3 * expected.float().abs()
    if error.numel() == 0:
        return 0.0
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
        default="1,4,8,9,16,512,2048",
        help="comma-separated token counts",
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters-decode", type=int, default=10)
    parser.add_argument("--iters-prefill", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=1.0)
    parser.add_argument("--self-check-only", action="store_true")
    args = parser.parse_args()

    if not native.supported():
        parser.error("this benchmark requires an NVIDIA SM120 device")
    if not native.ready():
        parser.error(f"the native SM120 extension could not load: {native._EXTENSION.last_error_message()}")

    batches = [int(value) for value in args.batches.split(",")]
    dtypes = [_DTYPES[value.strip()] for value in args.dtypes.split(",")]
    device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    print(f"device={device_name} torch={torch.__version__}")

    probe_a = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    probe_b = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    control = self_check(
        lambda: probe_a @ probe_b,
        rounds=args.rounds,
        iters=args.iters_decode,
        warm_gpu_seconds=args.warm_gpu_seconds,
    )
    print(format_result("self-check", control))
    if args.self_check_only:
        return 0

    state = _state(
        args.in_features,
        args.out_features,
        target_bits=args.target_bits,
        envelope_rank=args.envelope_rank,
        paths=args.paths,
    )
    with torch.inference_mode():
        for dtype in dtypes:
            baseline = _build_baseline(
                args.in_features,
                args.out_features,
                target_bits=args.target_bits,
                envelope_rank=args.envelope_rank,
                paths=args.paths,
                state=state,
            )
            arguments = _arguments(baseline)

            def candidate(inputs, _arguments=arguments):
                return native.linear(inputs, *_arguments, use_fp16_factors=True, mode=0)

            print(f"dtype={dtype} baseline={type(baseline).__name__} candidate=MDBFSM120Native")
            for batch in batches:
                inputs = torch.randn(batch, args.in_features, dtype=dtype, device="cuda")
                error_ratio = _error_ratio(baseline, candidate, inputs)
                iterations = args.iters_decode if batch <= 16 else args.iters_prefill
                result = ab(
                    lambda: baseline(inputs),
                    lambda: candidate(inputs),
                    rounds=args.rounds,
                    iters=iterations,
                    warmup=args.warmup,
                    warm_gpu_seconds=0.0,
                )
                print(
                    json.dumps(
                        {
                            "dtype": str(dtype).replace("torch.", ""),
                            "M": batch,
                            "baseline_ms": result.baseline.median,
                            "candidate_ms": result.candidate.median,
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
