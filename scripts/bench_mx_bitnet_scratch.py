#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Same-process A/B peak-memory and latency benchmark for MX and BitNet helpers.

The baseline arm reproduces the pre-change full-plane formulas in this process,
so both arms share device, allocator and clock state.  ``scripts/bench_ab.py``
alternates the arm order each round and reports the measured noise floor.

    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_mx_bitnet_scratch.py --rounds 5 --iters 20 --warmup 5
    PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_mx_bitnet_scratch.py --device cpu --rounds 5 --iters 5 --warmup 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_ab
from bench_torch_helpers_scratch import _LiveBytesProbe


MIB = 1024 * 1024
_BITNET_TILE_ELEMENTS = 1 << 21
_BITNET_ACTIVATION_TILE_ELEMENTS = 1 << 23
_BITNET_WIDE_AMAX_ELEMENTS = 1 << 22
_MX_ROUND_TILE_ELEMENTS = 1 << 22
_BOUNDARIES = (
    (0.25, 0.5, False), (0.75, 1.0, True), (1.25, 1.5, False),
    (1.75, 2.0, True), (2.5, 3.0, False), (3.5, 4.0, True), (5.0, 6.0, False),
)


def _baseline_ternary_weights(weight):
    if weight.ndim == 0:
        scale = weight.float().abs().mean().clamp_min(1e-5).reciprocal()
        return ((weight.float() * scale).round().clamp(-1, 1) / scale).to(weight.dtype)
    if weight.numel() == 0:
        return torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    values = weight.to(torch.float32, copy=True)
    values.abs_()
    scale = values.mean().clamp_min(1e-5).reciprocal()
    del values
    out = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    row_elements = weight.numel() // weight.shape[0]
    chunk_rows = max(1, _BITNET_TILE_ELEMENTS // max(1, row_elements))
    for start in range(0, weight.shape[0], chunk_rows):
        stop = min(weight.shape[0], start + chunk_rows)
        tile = weight[start:stop].to(torch.float32, copy=True)
        tile.mul_(scale).round_().clamp_(-1, 1).div_(scale)
        out[start:stop].copy_(tile)
        del tile
    return out


def _baseline_quantize_online_tile(tile, use_abs):
    value = tile.to(torch.float32, copy=True)
    if use_abs:
        bound = value.abs().amax(-1, keepdim=True)
    else:
        bound = torch.maximum(value.amax(-1, keepdim=True), -value.amin(-1, keepdim=True))
    scale = 127 / bound.clamp_min(1e-5)
    value.mul_(scale).round_().clamp_(-128, 127).div_(scale)
    return value


def _baseline_bitnet_input(x, online):
    if not online:
        return x
    if x.numel() == 0:
        return x + (x - x).detach() if torch.is_grad_enabled() and x.requires_grad else x.clone()
    cols = x.shape[-1] if x.ndim else 1
    rows = x.numel() // cols
    chunk_rows = max(1, _BITNET_ACTIVATION_TILE_ELEMENTS // max(1, cols))
    use_abs = x.numel() <= _BITNET_WIDE_AMAX_ELEMENTS
    if rows <= chunk_rows:
        with torch.no_grad():
            out = _baseline_quantize_online_tile(x, use_abs).to(x.dtype)
    else:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        x_rows = x.reshape(rows, cols)
        out_rows = out.view(rows, cols)
        with torch.no_grad():
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                value = _baseline_quantize_online_tile(x_rows[start:stop], use_abs)
                out_rows[start:stop].copy_(value)
                del value
    if torch.is_grad_enabled() and x.requires_grad:
        out.sub_(x.detach())
        out.add_(x)
    return out


def _baseline_nearest_e2m1(x):
    out_dtype = torch.promote_types(x.dtype, torch.float32)
    out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
    if out.numel() == 0:
        return out
    if x.ndim == 0:
        magnitude = x.abs().clamp(max=6.0)
        result = torch.zeros_like(magnitude, dtype=out_dtype)
        for boundary, code_value, ties_up in _BOUNDARIES:
            mask = magnitude >= boundary if ties_up else magnitude > boundary
            result.masked_fill_(mask, code_value)
        return result.copysign_(x)
    row_elements = x.numel() // x.shape[0]
    chunk_rows = max(1, _MX_ROUND_TILE_ELEMENTS // max(1, row_elements))
    for start in range(0, x.shape[0], chunk_rows):
        stop = min(x.shape[0], start + chunk_rows)
        part = x[start:stop]
        magnitude = part.abs().clamp(max=6.0)
        result = torch.zeros_like(magnitude, dtype=out_dtype)
        for boundary, code_value, ties_up in _BOUNDARIES:
            mask = magnitude >= boundary if ties_up else magnitude > boundary
            result.masked_fill_(mask, code_value)
        result.copysign_(part)
        out[start:stop].copy_(result)
        del magnitude, result
    return out


def _measure_peak(run, ignore, *, cuda):
    run()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    probe = _LiveBytesProbe(ignore=ignore)
    with probe:
        output = run()
    if cuda:
        torch.cuda.synchronize()
        cuda_peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    else:
        cuda_peak = None
    del output
    return probe.peak / MIB, cuda_peak


def _compare_outputs(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False, float("inf")
    if left.numel() == 0:
        return True, 0.0
    max_diff = (left.float() - right.float()).abs().max().item()
    integer = torch.int64 if left.dtype == torch.float64 else (
        torch.int32 if left.dtype == torch.float32 else torch.int16
    )
    equal = torch.equal(
        left.detach().cpu().contiguous().view(integer),
        right.detach().cpu().contiguous().view(integer),
    )
    return equal, max_diff


def _cases(bitnet, mx, device):
    generator = torch.Generator(device=device)
    cases = []
    for rows, cols in ((4096, 4096), (14336, 4096)):
        generator.manual_seed(15 + rows)
        weight = torch.randn((rows, cols), generator=generator, device=device, dtype=torch.bfloat16)
        cases.append((
            f"bitnet_ternary_bf16_{rows}x{cols}",
            (weight,),
            lambda weight=weight: _baseline_ternary_weights(weight),
            lambda weight=weight: bitnet.ternary_weights(weight),
        ))
    for rows in (1, 16, 512, 2048, 8192):
        generator.manual_seed(20 + rows)
        x = torch.randn((1, rows, 4096), generator=generator, device=device, dtype=torch.bfloat16)
        cases.append((
            f"bitnet_input_bf16_m{rows}",
            (x,),
            lambda x=x: _baseline_bitnet_input(x, True),
            lambda x=x: bitnet.bitnet_input(x, True),
        ))
    for rows in (1, 16, 512, 2048, 4096):
        generator.manual_seed(30 + rows)
        values = torch.randn((rows, 4096), generator=generator, device=device, dtype=torch.float32) * 4
        cases.append((
            f"mx_nearest_e2m1_fp32_m{rows}",
            (values,),
            lambda values=values: _baseline_nearest_e2m1(values),
            lambda values=values: mx.nearest_e2m1(values),
        ))
    return cases


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cases", default="all", help="comma-separated case names, or all")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--skip-latency", action="store_true")
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for --device cuda")
    import gptqmodel_torch.bitnet_ops as bitnet
    import gptqmodel_torch.mx as mx

    device = (
        torch.device("cuda", torch.cuda.current_device())
        if args.device == "cuda"
        else torch.device("cpu")
    )
    cases = _cases(bitnet, mx, device)
    if args.cases != "all":
        selected = [name for name in args.cases.split(",") if name]
        known = {name for name, _, _, _ in cases}
        unknown = [name for name in selected if name not in known]
        if unknown:
            raise SystemExit(f"Unknown cases: {unknown}; available: {sorted(known)}")
        cases = [case for case in cases if case[0] in selected]
    results = []
    for name, ignore, baseline, candidate in cases:
        reference = baseline()
        actual = candidate()
        equal, max_diff = _compare_outputs(reference, actual)
        del reference, actual
        before_live, before_cuda = _measure_peak(baseline, ignore, cuda=args.device == "cuda")
        after_live, after_cuda = _measure_peak(candidate, ignore, cuda=args.device == "cuda")
        row = {
            "name": name,
            "bitwise_equal": equal,
            "max_abs_diff": max_diff,
            "peak_live_before_mib": round(before_live, 3),
            "peak_live_after_mib": round(after_live, 3),
        }
        if args.device == "cuda":
            row["cuda_peak_before_mib"] = round(before_cuda, 3)
            row["cuda_peak_after_mib"] = round(after_cuda, 3)
        if not args.skip_latency:
            result = bench_ab.ab(
                baseline,
                candidate,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=1.0 if args.device == "cuda" else 0.0,
                sync=None if args.device == "cuda" else (lambda: None),
            )
            row.update({
                "baseline_ms": round(result.baseline.median, 5),
                "candidate_ms": round(result.candidate.median, 5),
                "speedup": round(result.speedup, 4),
                "noise_floor": round(result.noise_floor, 4),
                "verdict": result.verdict(),
            })
        results.append(row)
        print(json.dumps(row), flush=True)
    print(json.dumps({
        "device": torch.cuda.get_device_name(device) if args.device == "cuda" else "cpu",
        "torch": torch.__version__,
        "cases": results,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
