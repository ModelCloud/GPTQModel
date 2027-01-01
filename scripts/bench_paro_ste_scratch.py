#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Paro STE transient scratch and training-step latency A/B.

The benchmark loads the baseline ``ste.py`` from ``--baseline-root`` (a
checkout at the base commit) and alternates baseline and candidate arms in one
process for both peak device memory and latency.

Run from the candidate checkout:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_paro_ste_scratch.py \
        --baseline-root /path/to/base-checkout --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import statistics
import sys
from pathlib import Path

import torch

from scripts.bench_ab import ab


MIB = 1024 * 1024


def _load_baseline(root: Path):
    path = root / "gptqmodel/quantization/paro/modules/ste.py"
    spec = importlib.util.spec_from_file_location(
        "gptqmodel.quantization.paro.modules._baseline_ste", path
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.quantization.paro.modules"
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _peak_once(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del result
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return peak


def _peak_pair(base_fn, cand_fn, *, runs=3):
    base, cand = [], []
    for round_index in range(runs):
        if round_index % 2 == 0:
            base.append(_peak_once(base_fn))
            cand.append(_peak_once(cand_fn))
        else:
            cand.append(_peak_once(cand_fn))
            base.append(_peak_once(base_fn))
    return statistics.median(base), statistics.median(cand)


def _parse_shapes(raw: str) -> list[tuple[int, int]]:
    shapes = []
    for item in raw.split(","):
        rows, columns = item.lower().split("x")
        shapes.append((int(rows), int(columns)))
    return shapes


def _step_fns(module, node_name, w, s, z, upstream, *, qmin, qmax, group_size, sym=False):
    if node_name == "sym":
        def fn():
            out = module._SymQuantDequantCudaSTE.apply(w, s, qmin, qmax, group_size)
            return torch.autograd.grad(out, [w, s], grad_outputs=upstream)
    else:
        node = {
            "hybrid": module._AffineQuantDequantHybridSTE,
            "cuda": module._AffineQuantDequantCudaSTE,
        }[node_name]

        def fn():
            out = node.apply(w, s, z, qmin, qmax, group_size)
            return torch.autograd.grad(out, [w, s, z], grad_outputs=upstream)
    return fn


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shapes", default="4096x4096,4096x14336")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    baseline_root = Path(args.baseline_root).resolve()
    base_ste = _load_baseline(baseline_root)
    from gptqmodel.quantization.paro.modules import ste as cand_ste

    print("path,shape,peak_base_mib,peak_candidate_mib,latency_base_ms,"
          "latency_candidate_ms,speedup,noise_pct,verdict,digest_equal")
    for rows, cols in _parse_shapes(args.shapes):
        torch.manual_seed(0)
        group_size = args.group_size
        groups = rows * cols // group_size
        weight = torch.randn(rows, cols, device=device, dtype=torch.float32) * 0.02
        scale = torch.rand(groups, 1, device=device, dtype=torch.float32) * 0.01 + 1e-3
        zero_point = torch.randn(groups, 1, device=device, dtype=torch.float32) * 0.3
        upstream = torch.randn(rows, cols, device=device, dtype=torch.float32)

        cases = (
            ("cuda", "hybrid", False, (0, 15)),
            ("cuda", "cuda", False, (0, 15)),
            ("cuda", "sym", True, (-8, 7)),
        )
        for path, node_name, sym, (lo, hi) in cases:
            w = weight.clone().requires_grad_(True)
            s = scale.clone().requires_grad_(True)
            z = zero_point.clone().requires_grad_(True)
            kwargs = {
                "qmin": lo,
                "qmax": hi,
                "group_size": group_size,
                "sym": sym,
            }
            base_fn = _step_fns(base_ste, node_name, w, s, z, upstream, **kwargs)
            cand_fn = _step_fns(cand_ste, node_name, w, s, z, upstream, **kwargs)

            out_b = base_fn()
            out_c = cand_fn()
            digest_b = _digest(*out_b)
            digest_c = _digest(*out_c)
            del out_b, out_c

            peak_b, peak_c = _peak_pair(base_fn, cand_fn)
            result = ab(base_fn, cand_fn, rounds=args.rounds, iters=args.iters, warmup=3)
            print(
                f"{path},{rows}x{cols},{peak_b:.1f},{peak_c:.1f},"
                f"{result.baseline.median:.4f},{result.candidate.median:.4f},"
                f"{result.speedup:.2f},{result.noise_floor * 100:.1f},"
                f"{result.verdict()},{digest_b == digest_c}"
            )
            del w, s, z
        del weight, scale, zero_point, upstream
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
