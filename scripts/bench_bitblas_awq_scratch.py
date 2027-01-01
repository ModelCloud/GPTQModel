#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ BitBLAS transform-fallback scratch and latency before/after.

Usage:
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD /root/venv/bin/python \
        scripts/bench_bitblas_awq_scratch.py \
        --baseline-root /path/to/base-checkout

``--baseline-root`` must be a checkout at the same base commit with
``gptqmodel/nn_modules/qlinear/bitblas_awq.py`` reverted to the baseline (for
example a detached git worktree).  Both arms run in one process through
``scripts/bench_ab.py`` so clock drift is shared.  Peak is the synchronized
``torch.cuda.max_memory_allocated`` delta around one call after warm-up;
latency is the alternating round median.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel.nn_modules.qlinear.bitblas import BitblasQuantizationConfig
from gptqmodel.nn_modules.qlinear.bitblas_awq import AWQBitBlasKernel
from scripts.bench_ab import ab, format_result, self_check


def _load_baseline(root: str):
    path = (
        Path(root).resolve()
        / "gptqmodel/nn_modules/qlinear/bitblas_awq.py"
    )
    name = "gptqmodel.nn_modules.qlinear._baseline_bitblas_awq"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.nn_modules.qlinear"
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.AWQBitBlasKernel


def _make_target(cls, *, bits, group_size, device, weight_transform):
    module = object.__new__(cls)
    torch.nn.Module.__init__(module)
    module.bits = bits
    module.group_size = group_size
    module.TORCH_DTYPE = torch.float16
    module._compute_dtype = torch.float16
    module.quant_config = BitblasQuantizationConfig(
        bits, group_size, False, False, torch_dtype=torch.float16,
    )
    module.bitblas_matmul = SimpleNamespace(weight_transform=weight_transform)
    module.bias = None
    module.adapter = None
    module.register_buffer("qweight", torch.empty(0, dtype=torch.int8, device=device))
    module.register_buffer("scales", torch.empty(0, dtype=torch.float16, device=device))
    module.register_buffer("qzeros", torch.empty(0, dtype=torch.int8, device=device))
    return module


def _make_awq_source(*, in_features, out_features, group_size, device):
    groups = in_features // group_size
    gen = torch.Generator().manual_seed(17)
    qweight = torch.randint(
        -(1 << 31), (1 << 31) - 1,
        (in_features, out_features // 8), generator=gen, dtype=torch.int32,
    ).to(device)
    qzeros = torch.randint(
        -(1 << 31), (1 << 31) - 1,
        (groups, out_features // 8), generator=gen, dtype=torch.int32,
    ).to(device)
    scales = torch.rand(
        groups, out_features, generator=gen, dtype=torch.float32,
    ).half().to(device)
    return SimpleNamespace(qweight=qweight, qzeros=qzeros, scales=scales, bias=None)


def _peak_mib(fn, *, warmups=2):
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    torch.cuda.set_device(torch.device(args.device))
    device = torch.device(args.device)

    baseline_cls = _load_baseline(args.baseline_root)
    candidate_cls = AWQBitBlasKernel
    print(
        f"device={torch.cuda.get_device_name()} torch={torch.__version__}"
    )

    # A/A self-check before comparing arms.
    a = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    b = torch.randn(2048, 2048, device=device, dtype=torch.float16)

    def aa_work():
        return a @ b

    print(format_result(
        "A/A",
        self_check(
            aa_work, rounds=args.rounds, iters=20,
            warmup=5, warm_gpu_seconds=0.5, warm_gpu_device=device,
        ),
    ))
    del aa_work
    a = None
    b = None
    torch.cuda.empty_cache()

    shapes = [(4096, 4096), (4096, 14336)]
    group_size = 128
    for in_features, out_features in shapes:
        groups = in_features // group_size
        scales = torch.full(
            (out_features, groups), 0.25, dtype=torch.float16, device=device,
        )
        zeros = torch.zeros(
            (out_features, groups), dtype=torch.int32, device=device,
        )
        linear = nn.Linear(
            in_features, out_features, bias=False, dtype=torch.float16, device=device,
        )

        def pack_run(cls):
            def run():
                module = _make_target(
                    cls, bits=4, group_size=group_size, device=device,
                    weight_transform=lambda codes: codes,
                )
                module.pack(linear, scales, zeros)
                return module
            return run

        base_pack = pack_run(baseline_cls)
        cand_pack = pack_run(candidate_cls)
        base_peak = _peak_mib(base_pack)
        cand_peak = _peak_mib(cand_pack)
        res = ab(
            base_pack, cand_pack, rounds=args.rounds, iters=args.iters,
            warmup=args.warmup, warm_gpu_seconds=0.5, warm_gpu_device=device,
        )
        print(
            f"pack transform fallback {in_features}x{out_features}: "
            f"peak {base_peak:.2f} -> {cand_peak:.2f} MiB; "
            + format_result("latency", res)
        )

        source = _make_awq_source(
            in_features=in_features, out_features=out_features,
            group_size=group_size, device=device,
        )

        def repack_run(cls):
            def run():
                module = _make_target(
                    cls, bits=4, group_size=group_size, device=device,
                    weight_transform=lambda codes: codes,
                )
                module.repack_from_awq(source)
                return module
            return run

        base_repack = repack_run(baseline_cls)
        cand_repack = repack_run(candidate_cls)
        base_peak = _peak_mib(base_repack)
        cand_peak = _peak_mib(cand_repack)
        res = ab(
            base_repack, cand_repack, rounds=args.rounds, iters=args.iters,
            warmup=args.warmup, warm_gpu_seconds=0.5, warm_gpu_device=device,
        )
        print(
            f"repack transform fallback {in_features}x{out_features}: "
            f"peak {base_peak:.2f} -> {cand_peak:.2f} MiB; "
            + format_result("latency", res)
        )


if __name__ == "__main__":
    main()
