#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B memory and latency for the BitNet activation and GPTQ finite-check tiles.

The baseline arm emulates the pre-change full-plane operations in one process
so both arms share the device and clock state.  ``scripts/bench_ab.py`` times
the two arms in alternating order and reports the measured noise floor.

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_torch_helpers_scratch_round2.py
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


def _baseline_bitnet_input(x, online):
    if not online:
        return x
    if x.numel() == 0:
        return x + (x - x).detach() if torch.is_grad_enabled() and x.requires_grad else x.clone()
    with torch.no_grad():
        value = x.to(torch.float32, copy=True)
        scale = 127 / value.abs().amax(-1, keepdim=True).clamp_min(1e-5)
        value.mul_(scale).round_().clamp_(-128, 127).div_(scale)
        out = value.to(x.dtype)
    if torch.is_grad_enabled() and x.requires_grad:
        out.sub_(x.detach())
        out.add_(x)
    return out


def _baseline_quantize_gptq_weight(gptq, weight, *, group_size=128, checkpoint_format="gptq_v2"):
    out_features, in_features = weight.shape
    group = in_features if group_size == -1 else group_size
    grouped = weight.reshape(-1, group)
    codes, scales, zeros = gptq._quantize_affine_groups(grouped, 4)
    if not torch.isfinite(grouped).all():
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


def _cases(bitnet, gptq, device):
    generator = torch.Generator(device=device)
    cases = []
    for rows in (1, 16, 512, 2048, 8192):
        generator.manual_seed(16 + rows)
        x = torch.randn((1, rows, 4096), generator=generator, device=device, dtype=torch.bfloat16)
        cases.append((
            f"bitnet_input_m{rows}",
            (x,),
            lambda x=x: _baseline_bitnet_input(x, True),
            lambda x=x: bitnet.bitnet_input(x, True),
        ))
    for out_features, in_features in ((2048, 4096), (8192, 2048), (14336, 4096)):
        generator.manual_seed(1000 + out_features + in_features)
        weight = torch.randn((out_features, in_features), generator=generator, device=device, dtype=torch.bfloat16)
        cases.append((
            f"gptq_quantize_{out_features}x{in_features}",
            (weight,),
            lambda weight=weight: _baseline_quantize_gptq_weight(gptq, weight),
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
    import gptqmodel_torch.bitnet_ops as bitnet
    import gptqmodel_torch.gptq as gptq

    device = torch.device("cuda")
    cases = _cases(bitnet, gptq, device)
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
                baseline,
                candidate,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
            )
            row.update({
                "baseline_ms": round(result.baseline.median, 5),
                "candidate_ms": round(result.candidate.median, 5),
                "speedup": round(result.speedup, 4),
                "noise_floor": round(result.noise_floor, 4),
                "verdict": result.verdict(),
            })
        results.append(row)
    print(json.dumps({
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "cases": results,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
