#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GPTQ small-M split-K scratch and latency before/after.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD /root/venv/bin/python \
        scripts/bench_gptq_triton_scratch.py \
        --baseline-root /path/to/base-checkout

``--baseline-root`` must be a checkout at the same base commit with only the
``gptq_gemm.py`` change reverted (for example a detached git worktree).  Both
arms run in one process through ``scripts/bench_ab.py`` so clock drift is
shared.  Peak memory is the synchronized ``torch.cuda.max_memory_allocated``
delta around one call after warm-up; latency is the alternating round median.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.triton_utils.gptq_gemm import gptq_gemm as candidate_gemm
from gptqmodel.nn_modules.triton_utils.gptq_gemm import split_k_for
from gptqmodel.quantization import FORMAT


def _load_baseline_gemm(root: str):
    """Load ``gptq_gemm.py`` from another checkout for interleaved A/B timing."""

    path = Path(root).resolve() / "gptqmodel/nn_modules/triton_utils/gptq_gemm.py"
    name = "gptqmodel.nn_modules.triton_utils._baseline_gptq_gemm"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.nn_modules.triton_utils"
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.gptq_gemm


def _make_module(in_features, out_features, dtype):
    module = (
        TorchLinear(
            bits=4,
            group_size=128,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            pack_dtype=torch.int32,
            bias=False,
            format=FORMAT.GPTQ_V2,
            register_buffers=True,
        )
        .cuda()
        .to(dtype)
        .eval()
    )
    module.optimize = lambda *args, **kwargs: None
    module.qzero_format(format=2)
    with torch.no_grad():
        module.qweight.copy_(torch.randint(-(2**31), 2**31, module.qweight.shape, device="cuda", dtype=torch.int32))
        module.qzeros.copy_(torch.randint(-(2**31), 2**31, module.qzeros.shape, device="cuda", dtype=torch.int32))
        module.scales.uniform_(0.001, 0.02)
    module.post_init()
    return module


def _peak_mib(fn, *, warmups=3) -> float:
    with torch.inference_mode():
        for _ in range(warmups):
            fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--baseline-root",
        help="checkout path containing the pre-change gptq_gemm.py for A/B timing",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--out-dtype",
        choices=("visible", "fp32", "both"),
        default="visible",
        help="requested gptq_gemm output dtype (visible = activation dtype)",
    )
    args = parser.parse_args()
    torch.cuda.set_device(torch.device(args.device))

    baseline_gemm = _load_baseline_gemm(args.baseline_root) if args.baseline_root else None
    if baseline_gemm is not None:
        from scripts.bench_ab import ab, format_result

    print(
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} "
        f"baseline={'yes' if baseline_gemm is not None else 'no'}"
    )

    out_dtypes = {
        "visible": [None],
        "fp32": [torch.float32],
        "both": [None, torch.float32],
    }[args.out_dtype]

    shapes = [
        (4096, 4096, [2, 16, 64]),
        (4096, 11008, [2, 16, 64]),
        (14336, 4096, [2, 16, 64]),
    ]
    dtypes = [torch.float16, torch.bfloat16]

    for dtype in dtypes:
        for in_features, out_features, rows in shapes:
            module = _make_module(in_features, out_features, dtype)
            for m in rows:
                x = torch.randn(m, in_features, device="cuda", dtype=dtype)
                split_k = split_k_for(m, in_features)
                for out_dtype in out_dtypes:
                    label = f"{str(dtype)[6:]} M={m} K={in_features} N={out_features} split={split_k} out={out_dtype}"

                    def candidate_run(out_dtype=out_dtype):
                        return candidate_gemm(
                            x,
                            module.qweight,
                            module.scales,
                            module.qzeros,
                            module.g_idx,
                            out_dtype=out_dtype,
                            bits=4,
                            uniform_group=module._gptq_gemm_uniform_group,
                        )

                    if baseline_gemm is None:
                        peak = _peak_mib(candidate_run)
                        print(f"{label}: peak {peak:.2f} MiB")
                        continue

                    def baseline_run(out_dtype=out_dtype):
                        return baseline_gemm(
                            x,
                            module.qweight,
                            module.scales,
                            module.qzeros,
                            module.g_idx,
                            out_dtype=out_dtype,
                            bits=4,
                            uniform_group=module._gptq_gemm_uniform_group,
                        )

                    with torch.inference_mode():
                        baseline_out = baseline_run()
                        candidate_out = candidate_run()
                    parity = torch.equal(baseline_out, candidate_out)
                    if not parity:
                        max_diff = (baseline_out.float() - candidate_out.float()).abs().max().item()
                        parity_text = f"DIFF max={max_diff:.3e}"
                    else:
                        parity_text = "bitwise"
                    del baseline_out, candidate_out

                    peak_before = _peak_mib(baseline_run)
                    peak_after = _peak_mib(candidate_run)
                    result = ab(
                        baseline_run,
                        candidate_run,
                        rounds=args.rounds,
                        iters=args.iters,
                        warmup=3,
                        warm_gpu_seconds=0.5,
                    )
                    print(
                        format_result(label, result),
                        f"peak {peak_before:.2f} -> {peak_after:.2f} MiB",
                        f"parity={parity_text}",
                    )


if __name__ == "__main__":
    main()
