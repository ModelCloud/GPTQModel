#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Tetra CUDA deep-rank and small-batch staging scratch and latency.

The base forward flattened non-viewable activations with fewer than 32 rows
or more than four leading dimensions through
``x.reshape(-1, in_features).contiguous()`` before the launch.  The candidate
compresses the leading dimensions and resolves each row's storage offset in
the kernel, without a staging copy.  Both arms run in one process; outputs are
checked bitwise before timing.  Peak memory is the CUDA allocator peak above
the resident activations and packed buffers; latency uses the alternating
protocol from ``scripts/bench_ab.py``.

Run from the repository root:

    python -m scripts.bench_tetra_cuda_deep_layout_scratch --device cuda:0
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
        tail=torch.randn(out_features, in_features % 24).float() if in_features % 24 else torch.empty(out_features, 0),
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
    """Base forward: flatten through a contiguous staging copy before launch."""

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
    if layout == "small_3d":
        # Non-viewable leading dims on a small decode batch; rows must be even.
        return torch.randn(rows // 2, 2, width, device=device, dtype=dtype).transpose(0, 1)
    if layout == "deep_rank":
        if rows < 16 or rows % 16:
            raise AssertionError("deep_rank requires a multiple of 16 rows")
        inner = rows // 16
        return torch.randn(2, 2, 2, 2, inner, width, device=device, dtype=dtype).permute(1, 0, 3, 2, 4, 5)
    raise AssertionError(layout)


def _run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for the peak-allocation measurements")
    if not tetra_cuda_supported(args.in_features):
        raise SystemExit(
            f"in_features={args.in_features} is outside the fused kernel domain; choose a supported width"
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
        f"{'layout':>10} {'rows':>6} {'peak_before_MiB':>18} {'peak_after_MiB':>17} "
        f"{'delta_MiB':>10} {'median_before_ms':>18} {'median_after_ms':>17} "
        f"{'speedup':>8} {'noise_floor':>11} {'verdict':>13}"
    )
    for layout in ("small_3d", "deep_rank"):
        for rows in args.rows:
            # Only cells where the base layout still staged a copy: small
            # non-viewable batches (below 32 rows) and deeper leading ranks
            # (more than four leading dimensions).
            if layout == "small_3d" and (rows < 2 or rows % 2 or rows >= 32):
                continue
            if layout == "deep_rank" and (rows < 16 or rows % 16):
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
                f"{layout:>10} {rows:6d} {before / _MIB:18.3f} {after / _MIB:17.3f} "
                f"{(before - after) / _MIB:10.3f} "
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
    parser.add_argument("--rows", type=int, nargs="+", default=[4, 16, 32, 512, 2048])
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=1.0)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
