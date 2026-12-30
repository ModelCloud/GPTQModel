#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure fused Tetra CUDA staging scratch and latency on strided activations.

The legacy forward flattened non-contiguous activations with
``x.reshape(-1, in_features).contiguous()``, allocating a full activation-sized
staging copy before every launch.  The candidate forward hands the activation
layout to the kernel, which reads contiguous, row-strided and non-viewable row
layouts directly.  Both arms run in one process; outputs are checked bitwise
before timing.  Peak memory is the CUDA allocator peak above the resident
activations and packed buffers; latency uses the alternating protocol from
``scripts/bench_ab.py``.

Run from the repository root:

    python -m scripts.bench_tetra_cuda_strided_scratch --device cuda:0
"""

from __future__ import annotations

import argparse

import torch

from gptqmodel.nn_modules.qlinear.tetra_cuda import TetraCudaLinear
from gptqmodel.quantization.tetra import TetraQuantResult, TetraRotation
from gptqmodel.quantization.tetra_cuda_kernel import tetra_cuda_supported
from gptqmodel.utils.backend import BACKEND
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _build(in_features: int, out_features: int, dtype: torch.dtype, device: torch.device):
    torch.manual_seed(0)
    rotation = TetraRotation(in_features, 0)
    result = TetraQuantResult(
        codes=torch.randint(0, 256, (out_features, in_features // 24, 6), dtype=torch.uint8),
        row_scales=torch.rand(out_features).float() + 0.5,
        gain_centroids=torch.rand(2).float() + 0.5,
        tail=torch.randn(out_features, in_features % 24).float() if in_features % 24
        else torch.empty(out_features, 0),
        rotation_signs=rotation.signs,
        rotation_small=rotation.small,
        rotation_m=rotation.m,
        rotation_k=rotation.k,
    )
    module = TetraCudaLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        backend=BACKEND.TETRA_CUDA,
        dtype=dtype,
    )
    module.pack(tetra_result=result)
    return module.to(device)


def _legacy_forward(module: TetraCudaLinear, x: torch.Tensor) -> torch.Tensor:
    """Pre-change forward: flatten through a contiguous staging copy.

    The copy happens before the same module forward, so both arms run the
    module's dispatch checks and only the activation staging differs.
    """

    flat = x.reshape(-1, module.in_features).contiguous()
    out = module(flat)
    return out.reshape(*x.shape[:-1], module.out_features)


def _peak_bytes(fn) -> int:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


def _inputs(rows: int, width: int, layout: str, dtype: torch.dtype, device: torch.device):
    if layout == "row_strided":
        # A 2-D view whose column stride is two elements: ``x[:, ::2]``.
        source = torch.randn(rows, width * 2, device=device, dtype=dtype)
        return source[:, ::2]
    # A transposed 3-D tensor whose leading dims cannot collapse into one
    # strided row dimension, forcing the row-offset kernel mode.  Requires at
    # least four rows so both leading dims are larger than one.
    half = rows // 2
    base = torch.randn(half, 2, width, device=device, dtype=dtype)
    return base.transpose(0, 1)


def _run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for the peak-allocation measurements")
    if not tetra_cuda_supported(args.in_features):
        raise SystemExit(
            f"in_features={args.in_features} is outside the fused kernel domain; "
            "choose a supported width"
        )
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dtype = _DTYPES[args.dtype]
    module = _build(args.in_features, args.out_features, dtype, device)
    print(
        f"device={device} class={type(module).__name__} "
        f"shape={args.out_features}x{args.in_features} dtype={args.dtype}"
    )
    print(
        f"{'layout':>11} {'rows':>6} {'peak_before_MiB':>16} {'peak_after_MiB':>15} "
        f"{'delta_MiB':>10} {'median_before_ms':>18} {'median_after_ms':>17} "
        f"{'speedup':>8} {'noise_floor':>11} {'verdict':>13}"
    )
    for layout in ("row_strided", "transposed_3d"):
        for rows in args.rows:
            if layout == "transposed_3d" and (rows < 4 or rows % 2):
                continue
            activations = _inputs(rows, args.in_features, layout, dtype, device)
            with torch.inference_mode():
                expected = _legacy_forward(module, activations)
                actual = module(activations)
            if not torch.equal(expected, actual):
                raise SystemExit(f"{layout} rows={rows}: candidate output differs from baseline")
            del expected, actual
            torch.cuda.empty_cache()

            before = _peak_bytes(lambda: _legacy_forward(module, activations))
            after = _peak_bytes(lambda: module(activations))
            result = ab(
                lambda: _legacy_forward(module, activations),
                lambda: module(activations),
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=args.warm_gpu_seconds,
                sync=torch.cuda.synchronize,
            )
            print(
                f"{layout:>11} {rows:6d} {before / _MIB:16.1f} {after / _MIB:15.1f} "
                f"{(before - after) / _MIB:10.1f} "
                f"{result.baseline.median:18.3f} {result.candidate.median:17.3f} "
                f"{result.speedup:8.2f} {result.noise_floor * 100:10.1f}% "
                f"{result.verdict():>13}"
            )
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 16, 512, 2048])
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=1.0)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
