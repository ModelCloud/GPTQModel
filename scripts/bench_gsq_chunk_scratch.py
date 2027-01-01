#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure residual GSQ chunk-output, step-plane and Paro replay scratch.

Loads baseline copies of ``gsq_scalar``, ``gsq_qqq`` and ``gsq_paro`` from
``--baseline-root`` (a checkout at the base commit) and alternates baseline and
candidate arms in one process through ``scripts/bench_ab.py``.

Example:

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_gsq_chunk_scratch.py \
        --baseline-root /root/gptqmodel-agents/r25/aqlm_gsq_base \
        --device cuda:0 --rounds 6 --iters 4
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import statistics
import sys
from pathlib import Path

import torch

from gptqmodel.quantization import GSQConfig
from gptqmodel.quantization import gsq_paro as cand_paro
from gptqmodel.quantization import gsq_qqq as cand_qqq
from gptqmodel.quantization import gsq_scalar as cand_scalar
from gptqmodel.quantization.paro.optimization import ParoOptimizationResult
from scripts.bench_ab import ab


MIB = 1024 * 1024


def _load_baseline(root: Path, relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, root / relative)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.quantization"
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _UseScalar:
    """Resolve a baseline module's deferred ``.gsq_scalar`` imports."""

    def __init__(self, module):
        self.module = module

    def __enter__(self):
        sys.modules["gptqmodel.quantization.gsq_scalar"] = self.module

    def __exit__(self, *args):
        sys.modules["gptqmodel.quantization.gsq_scalar"] = cand_scalar


def _digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _result_digest(result) -> str:
    digest = hashlib.sha256()
    digest.update(_digest(result.weight, result.scales).encode())
    digest.update(repr((result.before, result.after, result.history)).encode())
    return digest.hexdigest()[:12]


def _qqq_digest(result) -> str:
    digest = hashlib.sha256()
    digest.update(_digest(result[0]).encode())
    digest.update(repr((result[1], result[2], result[3])).encode())
    return digest.hexdigest()[:12]


def _paro_digest(result) -> str:
    digest = hashlib.sha256()
    digest.update(_digest(*(result[key] for key in (
        "pack_weight", "pseudo_weight", "q_scales", "q_zeros",
    ))).encode())
    digest.update(repr((result["before"], result["after"], result["history"])).encode())
    return digest.hexdigest()[:12]


def _peak_once(fn):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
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


def _paro_fixture(out_features, in_features, tokens, *, group=128, krot=8, seed=0,
                  device="cuda"):
    generator = torch.Generator().manual_seed(seed)
    weight = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(device)
    inputs = torch.randn(tokens, in_features, generator=generator).to(device)
    pairs = torch.argsort(
        torch.rand(krot, in_features // group, group, generator=generator), dim=-1,
    ).reshape(krot, in_features).to(device=device, dtype=torch.int64)
    theta = (torch.rand(krot, in_features // 2, generator=generator) * 0.2 - 0.1).to(device)
    channel = (torch.rand(in_features, generator=generator) * 0.5 + 0.75).to(device)
    groups = in_features // group
    pack = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(
        device=device, dtype=torch.float16,
    )
    pseudo = torch.randn(out_features, in_features, generator=generator).to(device)
    q_scales = (torch.rand(out_features, groups, generator=generator) * 0.02 + 0.01).to(device)
    q_zeros = torch.randint(0, 16, (out_features, groups), generator=generator).float().to(device)
    return ParoOptimizationResult(
        pseudo, pack, q_scales, q_zeros, pairs, theta, channel, 0.0, 0.0, False,
    ), weight, inputs


def _replay_paro_fixture(out_features, in_features, tokens, *, group=128, krot=8,
                         seed=0, device="cuda"):
    """Fixture whose initial codes are far enough to accept GSQ and replay."""
    generator = torch.Generator().manual_seed(seed)
    weight = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(device)
    inputs = torch.randn(tokens, in_features, generator=generator).to(device)
    pairs = torch.argsort(
        torch.rand(krot, in_features // group, group, generator=generator), dim=-1,
    ).reshape(krot, in_features).to(device=device, dtype=torch.int64)
    theta = (torch.rand(krot, in_features // 2, generator=generator) * 0.2 - 0.1).to(device)
    channel = (torch.rand(in_features, generator=generator) * 0.5 + 0.75).to(device)
    groups = in_features // group
    q_scales = torch.full(
        (out_features, groups), 0.02, device=device, dtype=torch.float16,
    )
    q_zeros = torch.full((out_features, groups), 8.0, device=device)
    pack = torch.zeros((out_features, in_features), device=device, dtype=torch.float16)
    pseudo = torch.zeros((out_features, in_features), device=device, dtype=torch.float32)
    return ParoOptimizationResult(
        pseudo, pack, q_scales, q_zeros, pairs, theta, channel, 0.0, 0.0, False,
    ), weight, inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=4)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    baseline_root = Path(args.baseline_root).resolve()
    base_scalar = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_scalar.py",
        "gptqmodel.quantization._baseline_gsq_scalar",
    )
    base_qqq = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_qqq.py",
        "gptqmodel.quantization._baseline_gsq_qqq",
    )
    base_paro = _load_baseline(
        baseline_root, "gptqmodel/quantization/gsq_paro.py",
        "gptqmodel.quantization._baseline_gsq_paro",
    )

    print("stage,shape,peak_base_mib,peak_candidate_mib,latency_base_ms,"
          "latency_candidate_ms,speedup,noise_pct,verdict,digest_equal")

    def report(stage, shape, base_fn, cand_fn, base_digest, cand_digest, *, iters=None):
        peak_base, peak_cand = _peak_pair(base_fn, cand_fn)
        timing = ab(
            base_fn, cand_fn, rounds=args.rounds,
            iters=iters or args.iters, warmup=2, warm_gpu_device=device,
        )
        print(
            f"{stage},{shape},{peak_base:.1f},{peak_cand:.1f},"
            f"{timing.baseline.median:.4f},{timing.candidate.median:.4f},"
            f"{timing.speedup:.3f},{timing.noise_floor * 100:.1f},{timing.verdict()},"
            f"{base_digest == cand_digest}",
            flush=True,
        )

    torch.manual_seed(0)

    rows, width = 2048, 4096
    weight = (torch.randn(rows, width, device=device) * 0.1).to(torch.float16)
    target = (torch.randn(rows, width, device=device) * 0.1).to(torch.float16)
    scales = torch.rand(rows, width // 64, device=device, dtype=torch.float32) + 0.5
    zeros = torch.full_like(scales, 8)
    groups = (torch.arange(width, device=device) // 64).to(torch.int32)
    factor = torch.eye(width, device=device, dtype=torch.float32)
    config = GSQConfig(
        enabled=True, steps=1, candidates=4, max_candidate_bytes=64 * MIB, seed=7,
    )

    def base_affine_fn():
        return base_scalar.refine_affine_scalar(
            weight, scales, zeros, groups, target=target, bits=4, config=config,
            hessian=factor, packing="gptq", scale_dtype=torch.float16,
            _metric=(factor, None),
        )

    def cand_affine_fn():
        return cand_scalar.refine_affine_scalar(
            weight, scales, zeros, groups, target=target, bits=4, config=config,
            hessian=factor, packing="gptq", scale_dtype=torch.float16,
            _metric=(factor, None),
        )

    report("affine_refinement", f"{rows}x{width} candidates=4",
           base_affine_fn, cand_affine_fn, _result_digest(base_affine_fn()),
           _result_digest(cand_affine_fn()))
    weight = target = scales = zeros = groups = factor = None
    torch.cuda.empty_cache()

    rows, width = 2048, 2048
    codes = torch.randint(0, 16, (rows, width), device=device, dtype=torch.int64)
    scales = torch.rand(rows, width // 64, device=device, dtype=torch.float32) + 0.5
    channel = torch.rand(rows, device=device, dtype=torch.float32) + 0.5
    target = torch.randn(rows, width, device=device, dtype=torch.float32) * 0.1
    factor = torch.eye(width, device=device, dtype=torch.float32)
    cross = torch.zeros(width, width, device=device, dtype=torch.float32)
    config = GSQConfig(
        enabled=True, steps=1, candidates=16, max_candidate_bytes=64 * MIB, seed=7,
    )

    def base_qqq_fn():
        with _UseScalar(base_scalar):
            return base_qqq.refine_qqq_codes(
                codes, scales, target=target, group_size=64, hessian=factor,
                cross_moment=cross, channel_scales=channel, config=config, _factor=factor,
            )

    def cand_qqq_fn():
        with _UseScalar(cand_scalar):
            return cand_qqq.refine_qqq_codes(
                codes, scales, target=target, group_size=64, hessian=factor,
                cross_moment=cross, channel_scales=channel, config=config, _factor=factor,
            )

    report("qqq_refinement", f"{rows}x{width} candidates=16",
           base_qqq_fn, cand_qqq_fn, _qqq_digest(base_qqq_fn()), _qqq_digest(cand_qqq_fn()))
    codes = scales = channel = target = factor = cross = None
    torch.cuda.empty_cache()

    for max_candidate_bytes, label in (
        (64 * MIB, "candidates=4 budget=64MiB"),
    ):
        result, teacher, inputs = _paro_fixture(14336, 4096, 512, device=device)
        config = GSQConfig(
            enabled=True, steps=1, candidates=4, learning_rate=0.1, seed=3,
            max_candidate_bytes=max_candidate_bytes,
        )

        def base_paro_fn():
            with _UseScalar(base_scalar):
                return base_paro.refine_paro_export(
                    result, teacher=teacher, inputs=inputs, group_size=128,
                    config=config, storage_dtype=torch.float16,
                )

        def cand_paro_fn():
            with _UseScalar(cand_scalar):
                return cand_paro.refine_paro_export(
                    result, teacher=teacher, inputs=inputs, group_size=128,
                    config=config, storage_dtype=torch.float16,
                )

        report("paro_refine_export", f"14336x4096 tokens=512 {label}",
               base_paro_fn, cand_paro_fn, _paro_digest(base_paro_fn()),
               _paro_digest(cand_paro_fn()),
               iters=max(2, args.iters // 2))
        del result, teacher, inputs
        torch.cuda.empty_cache()

    result, teacher, inputs = _replay_paro_fixture(4096, 4096, 512, device=device)
    config = GSQConfig(
        enabled=True, steps=5, candidates=4, learning_rate=0.1, seed=3,
        max_candidate_bytes=8 * MIB,
    )

    def base_replay_fn():
        with _UseScalar(base_scalar):
            return base_paro.refine_paro_export(
                result, teacher=teacher, inputs=inputs, group_size=128,
                config=config, storage_dtype=torch.float16,
            )

    def cand_replay_fn():
        with _UseScalar(cand_scalar):
            return cand_paro.refine_paro_export(
                result, teacher=teacher, inputs=inputs, group_size=128,
                config=config, storage_dtype=torch.float16,
            )

    report("paro_replay_export", "4096x4096 tokens=512 budget=8MiB steps=5",
           base_replay_fn, cand_replay_fn, _paro_digest(base_replay_fn()),
           _paro_digest(cand_replay_fn()), iters=max(2, args.iters // 2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
