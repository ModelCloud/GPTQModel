#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B SpQR portable forward scratch and latency.

Both arms share the same packed SpQR layer and decode codec in one process.
The baseline arm is the pre-tiling forward: one full FP32 activation copy, a
full FP32 output plane, and a final cast to the activation dtype.  The
candidate arm is ``SpQRLinear.forward``: output is written directly in the
activation dtype and activation rows are cast in bounded chunks.

Run from the repository root:

    python -m scripts.bench_spqr_forward_scratch --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
from functools import partial

import torch

from gptqmodel.nn_modules.qlinear.spqr import SpQRLinear
from gptqmodel.quantization.spqr import fit_spqr_weight
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def baseline_forward(module: SpQRLinear, x: torch.Tensor) -> torch.Tensor:
    empty = module.empty_linear_output(x)
    if empty is not None:
        return empty
    rows = module.input_rows(x)
    dtype = x.dtype
    rows_per_tile = max(1, module.DECODE_TILE_VALUES // max(1, module.in_features))
    flat = x.reshape(rows, module.in_features).to(torch.float32)
    out = torch.empty((rows, module.out_features), dtype=torch.float32, device=x.device)
    for start in range(0, module.out_features, rows_per_tile):
        stop = min(start + rows_per_tile, module.out_features)
        weight = module._decoded_rows(start, stop)
        tile = torch.nn.functional.linear(flat, weight)
        out[:, start:stop].copy_(tile)
        del weight, tile
    if module.bias is not None:
        out.add_(module.bias)
    return out.reshape(*x.shape[:-1], module.out_features).to(dtype)


def _build_layer(
    in_features: int,
    out_features: int,
    device: torch.device,
    dtype: torch.dtype,
) -> SpQRLinear:
    generator = torch.Generator(device=device).manual_seed(0)
    weight = (
        torch.randn((out_features, in_features), generator=generator, device=device, dtype=dtype)
        * 0.2
    )
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    linear = torch.nn.Linear(in_features, out_features, bias=True, device=device, dtype=dtype)
    with torch.no_grad():
        linear.bias.copy_(torch.randn(out_features, generator=generator, device=device) * 0.1)
    module = SpQRLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        row_group_size=result.row_group_size,
        layout_version=result.layout_version,
        dtype=dtype,
    ).to(device)
    module.pack(linear=linear, spqr_result=result)
    module.eval()
    return module


def _peak_bytes(fn, *, sync) -> int:
    fn()
    sync()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    sync()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


def _workspace_bytes(sync) -> int:
    a = torch.randn(1, 16, device="cuda")
    b = torch.randn(16, 16, device="cuda")
    return _peak_bytes(lambda: torch.mm(a, b), sync=sync)


def _report(name: str, before: int, after: int, result, workspace: int) -> None:
    print(
        f"{name:38s} {(before - workspace) / _MIB:9.1f} {(after - workspace) / _MIB:9.1f} "
        f"{result.baseline.median:9.3f} {result.candidate.median:9.3f} "
        f"{result.speedup:6.2f}x {result.noise_floor * 100:5.1f}% {result.verdict()}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--in-features", type=int, default=2048)
    parser.add_argument("--out-features", type=int, default=2048)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 512, 2048])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.2)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = _DTYPES[args.dtype]
    is_cuda = device.type == "cuda"
    sync = torch.cuda.synchronize if is_cuda else (lambda: None)
    if is_cuda:
        torch.cuda.set_device(device)
    print(
        f"device={device} torch={torch.__version__} cuda={torch.version.cuda} "
        f"layer={args.out_features}x{args.in_features} dtype={args.dtype}"
    )
    module = _build_layer(args.in_features, args.out_features, device, dtype)
    workspace = _workspace_bytes(sync) if is_cuda else 0
    print(
        f"{'case':38s} {'before':>9s} {'after':>9s} {'base_ms':>9s} "
        f"{'cand_ms':>9s} {'speedup':>7s} {'noise':>6s} verdict"
    )
    print(
        f"(memory columns are MiB tensor scratch above resident inputs; "
        f"cuBLAS workspace {workspace / _MIB:.1f} MiB excluded)"
    )
    for rows in args.rows:
        x = torch.randn(rows, args.in_features, device=device, dtype=dtype)
        with torch.inference_mode():
            base_fn = partial(baseline_forward, module, x)
            cand_fn = partial(module, x)
            base_out = base_fn()
            cand_out = cand_fn()
            if not torch.equal(base_out, cand_out):
                diff = (base_out.float() - cand_out.float()).abs().max().item()
                raise SystemExit(
                    f"forward M={rows} arms differ by {diff}; expected identical values"
                )
            before = _peak_bytes(base_fn, sync=sync) if is_cuda else 0
            after = _peak_bytes(cand_fn, sync=sync) if is_cuda else 0
            result = ab(
                base_fn,
                cand_fn,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=args.warm_gpu_seconds if is_cuda else 0.0,
                sync=sync,
            )
        _report(f"spqr_forward M={rows}", before, after, result, workspace)
        del x
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
