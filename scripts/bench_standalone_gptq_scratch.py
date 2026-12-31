#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak scratch and latency A/B for standalone GPTQ forward and packing.

Both arms run in one process so they share device state.  The baseline arm
reproduces the pre-change staged output group and float-dtype code plane; the
candidate arm calls the current ``gptqmodel_torch.gptq`` helpers.  Memory uses
a ``TorchDispatchMode`` live-storage probe excluding resident inputs and module
buffers, and latency uses the alternating ``scripts/bench_ab.py`` protocol.

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_standalone_gptq_scratch.py --rounds 5 --iters 20
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_ab
from bench_torch_helpers_scratch import _LiveBytesProbe


MIB = 1024 * 1024


def _baseline_forward(layer, x):
    import gptqmodel_torch.gptq as gptq
    from gptqmodel_torch.nn import fixed_row_projection

    tile = max(8, 8 * ((2**20 // layer.in_features) // 8))
    groups = layer.g_idx.long()
    bound = layer._weight_bound()
    decode_dtype = (
        torch.float64 if bound > torch.finfo(torch.float32).max or x.dtype == torch.float64 else torch.float32
    )
    operand_dtype = decode_dtype if bound > torch.finfo(x.dtype).max else x.dtype
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=layer.qweight.device)
    if layer.out_features == 0:
        return torch.empty((*x.shape[:-1], 0), dtype=x.dtype, device=x.device)
    single = layer.out_features <= tile
    output = None if single else torch.empty((*x.shape[:-1], layer.out_features), dtype=x.dtype, device=x.device)
    pending = []
    pending_start = 0
    for start in range(0, layer.out_features, tile):
        end = min(start + tile, layer.out_features)
        weight = layer._decode_tile(start, end, shifts, groups, decode_dtype, operand_dtype)
        bias = layer.bias[start:end] if layer.bias is not None else None
        project = partial(gptq._gptq_linear, weight=weight, bias=bias)
        tile_output = fixed_row_projection(x, project, layer.row_tile_size)
        if single:
            return tile_output
        pending.append(tile_output)
        del weight, project, tile_output
        if len(pending) >= 8 or end == layer.out_features:
            if torch.is_grad_enabled():
                combined = pending[0] if len(pending) == 1 else torch.cat(pending, dim=-1)
                output[..., pending_start:end].copy_(combined)
                del combined
            else:
                torch.cat(pending, dim=-1, out=output[..., pending_start:end])
            pending.clear()
            pending_start = end
    return output


def _baseline_quantize(gptq, weight, *, group_size=128, checkpoint_format="gptq_v2"):
    out_features, in_features = weight.shape
    group = in_features if group_size == -1 else group_size
    grouped = weight.reshape(-1, group)
    codes, scales, zeros = gptq._quantize_affine_groups(grouped, 4)
    if not gptq._all_finite_tiled(grouped):
        raise ValueError("Weights and their decoded grid values must be finite")
    code_min, code_max = codes.aminmax(dim=1, keepdim=True)
    if not (
        ((code_min - zeros) * scales).isfinite().all()
        and ((code_max - zeros) * scales).isfinite().all()
    ):
        raise ValueError("Weights and their decoded grid values must be finite")
    zeros = zeros.reshape(out_features, -1).T.int()
    if checkpoint_format == "gptq":
        zeros = (zeros - 1) & 15
    return {
        "qweight": gptq._pack_last(codes.reshape_as(weight)).T.contiguous(),
        "qzeros": gptq._pack_last(zeros).contiguous(),
        "scales": scales.reshape(out_features, -1).T.contiguous(),
        "g_idx": torch.arange(in_features, device=weight.device, dtype=torch.int32) // group,
    }


def _make_layer(gptq, device, in_features, out_features, rows, seed, row_tile=0):
    layer = gptq.GPTQLinear(
        in_features, out_features, 128, False, checkpoint_format="gptq_v2", row_tile_size=row_tile
    ).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    layer.qweight.copy_(
        torch.randint(0, 2**31 - 1, layer.qweight.shape, generator=generator, device=device, dtype=torch.int32)
    )
    layer.qzeros.copy_(
        torch.randint(0, 2**31 - 1, layer.qzeros.shape, generator=generator, device=device, dtype=torch.int32)
    )
    layer.scales.copy_(torch.randn(layer.scales.shape, generator=generator, device=device) * 0.01)
    x = torch.randn(
        (rows, in_features),
        generator=torch.Generator(device=device).manual_seed(seed + rows),
        device=device,
        dtype=torch.bfloat16,
    )
    return layer, x


def _bitwise_equal(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_bitwise_equal(left[k], right[k]) for k in left)
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left.numel() == 0:
        return True
    return torch.equal(
        left.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        right.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _peak_memory(run, ignore):
    run()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    probe = _LiveBytesProbe(ignore=ignore)
    with probe:
        output = run()
    torch.cuda.synchronize()
    cuda_peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del output
    return probe.peak / MIB, cuda_peak


def _cases(gptq, device):
    cases = []
    for rows in (1, 16, 512, 2048, 8192):
        layer, x = _make_layer(gptq, device, 4096, 14336, rows, 1700 + rows)
        ignore = (layer.qweight, layer.qzeros, layer.scales, layer.g_idx, x)
        cases.append((
            f"gptq_forward_4096x14336_m{rows}",
            ignore,
            lambda layer=layer, x=x: _baseline_forward(layer, x),
            lambda layer=layer, x=x: layer(x),
        ))
    layer, x = _make_layer(gptq, device, 1024, 9216, 512, 1720, row_tile=8)
    ignore = (layer.qweight, layer.qzeros, layer.scales, layer.g_idx, x)
    cases.append((
        "gptq_forward_rowtile8_1024x9216_m512",
        ignore,
        lambda layer=layer, x=x: _baseline_forward(layer, x),
        lambda layer=layer, x=x: layer(x),
    ))
    for rows, cols in ((2048, 4096), (8192, 2048), (14336, 4096)):
        weight = torch.randn((rows, cols), generator=torch.Generator().manual_seed(rows + cols), dtype=torch.bfloat16).to(device)
        cases.append((
            f"gptq_quantize_{rows}x{cols}",
            (weight,),
            lambda weight=weight: _baseline_quantize(gptq, weight),
            lambda weight=weight: gptq.quantize_gptq_weight(weight, group_size=128, checkpoint_format="gptq_v2"),
        ))
    return cases


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default="all", help="comma-separated case names, or all")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--skip-latency", action="store_true")
    return parser.parse_args()


def main():
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    import gptqmodel_torch.gptq as gptq

    device = torch.device("cuda")
    cases = _cases(gptq, device)
    if args.cases != "all":
        selected = [name for name in args.cases.split(",") if name]
        known = {name for name, _, _, _ in cases}
        unknown = [name for name in selected if name not in known]
        if unknown:
            raise SystemExit(f"Unknown cases: {unknown}; available: {sorted(known)}")
        cases = [case for case in cases if case[0] in selected]
    results = []
    for name, ignore, baseline, candidate in cases:
        with torch.inference_mode():
            reference = baseline()
            actual = candidate()
            equal = _bitwise_equal(reference, actual)
            del reference, actual
        before_live, before_cuda = _peak_memory(baseline, ignore)
        after_live, after_cuda = _peak_memory(candidate, ignore)
        row = {
            "name": name,
            "bitwise_equal": equal,
            "peak_live_before_mib": round(before_live, 3),
            "peak_live_after_mib": round(after_live, 3),
            "cuda_peak_before_mib": round(before_cuda, 3),
            "cuda_peak_after_mib": round(after_cuda, 3),
        }
        if not args.skip_latency:
            result = bench_ab.ab(
                baseline, candidate, rounds=args.rounds, iters=args.iters, warmup=args.warmup
            )
            row.update({
                "baseline_ms": round(result.baseline.median, 5),
                "candidate_ms": round(result.candidate.median, 5),
                "speedup": round(result.speedup, 4),
                "noise_floor": round(result.noise_floor, 4),
                "verdict": result.verdict(),
            })
        results.append(row)
        print(json.dumps(row))
    print("SUMMARY", json.dumps(results))


if __name__ == "__main__":
    main()
