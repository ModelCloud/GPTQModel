#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure VPTQ CUDA dense prefill product-plane scratch and latency.

The baseline arm replays the pre-change single-GEMM dense path (one full FP32
reduction product over all token rows) for prefill batches; decode and FP32
activations are identical in both arms.  The candidate arm runs the shipped
bounded row chunks.  Both arms run in one process with alternating order via
``scripts.bench_ab`` and report its measured noise floor.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_vptq_cuda_prefill_scratch.py \
        --in-features 14336 --out-features 4096 --rows 1,8,64,2048,8192
"""

from __future__ import annotations

import argparse

import torch

import gptqmodel.nn_modules.qlinear.vptq_cuda as vptq_cuda_module
from gptqmodel.nn_modules.qlinear._numerics import (
    codebook_rounding_dtype,
    linear_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.utils.vptq import pack_vptq_indices
from scripts.bench_ab import ab, format_result


_MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _build_module(args, device):
    module = VPTQCudaLinear(
        bits=4,
        in_features=args.in_features,
        out_features=args.out_features,
        bias=True,
        vector_lens=(-1, args.vector_len),
        num_centroids=(-1, args.num_centroids),
        num_res_centroids=(-1, args.num_res_centroids),
        group_size=args.in_features,
        dtype=_DTYPES[args.codebook_dtype],
    ).to(device).eval()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        if args.wide:
            module.centroids.weight.fill_(40000.0)
            module.res_centroids.weight.fill_(40000.0)
        else:
            module.centroids.weight.copy_(
                (
                    torch.randn(
                        module.centroids.weight.shape,
                        generator=generator,
                        device=device,
                    )
                    * 0.2
                ).to(module.centroids.weight.dtype)
            )
            module.res_centroids.weight.copy_(
                (
                    torch.randn(
                        module.res_centroids.weight.shape,
                        generator=generator,
                        device=device,
                    )
                    * 0.05
                ).to(module.res_centroids.weight.dtype)
            )
        module.bias.fill_(0.5)
        for group in range(module.group_num):
            main = torch.randint(
                0,
                module.num_centroids,
                (module.num_indices, module.group_size),
                generator=generator,
                device=device,
                dtype=torch.int64,
            )
            residual = torch.randint(
                0,
                module.num_res_centroids,
                main.shape,
                generator=generator,
                device=device,
                dtype=torch.int64,
            )
            module.indices[group].copy_(
                pack_vptq_indices(
                    main,
                    module.index_bits,
                    res_indices=residual,
                    res_bits=module.res_index_bits,
                )
            )
    module.post_init()
    return module


def _chunk_applies(module, x, rows):
    if rows == 0 or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    rounding_dtype = codebook_rounding_dtype(
        x.dtype, module.centroids.weight.dtype
    )
    if torch.float16 in (x.dtype, rounding_dtype) and not module._cuda_half_range_fits():
        return False
    return (
        vptq_cuda_module._vptq_cuda_prefill_chunk_rows(module, x, rows)
        is not None
    )


def _baseline_dense(module, x):
    rounding_dtype = codebook_rounding_dtype(
        x.dtype, module.centroids.weight.dtype
    )
    weight = module._dequantize_cuda(
        out_dtype=x.dtype,
        preserve_half_range=rounding_dtype != x.dtype,
    )
    return linear_fp32_reduce(x, weight, getattr(module, "bias", None))


def _arm_fns(module, x):
    rows = module.input_rows(x)
    if not _chunk_applies(module, x, rows):
        def same():
            return module(x)

        return same, same
    return (
        lambda: _baseline_dense(module, x),
        lambda: module(x),
    )


def _peak_mib(fn, rounds):
    peak = 0.0
    with torch.inference_mode():
        for _ in range(rounds):
            fn()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            output = fn()
            torch.cuda.synchronize()
            peak = max(
                peak, (torch.cuda.max_memory_allocated() - baseline) / _MIB
            )
            del output
    torch.cuda.empty_cache()
    return peak


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in-features", type=int, default=14336)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", default="1,8,64,512,2048,4096,8192")
    parser.add_argument(
        "--activation-dtype", choices=sorted(_DTYPES), default="float16"
    )
    parser.add_argument(
        "--codebook-dtype", choices=sorted(_DTYPES), default="float16"
    )
    parser.add_argument("--vector-len", type=int, default=8)
    parser.add_argument("--num-centroids", type=int, default=16)
    parser.add_argument("--num-res-centroids", type=int, default=4)
    parser.add_argument(
        "--wide",
        action="store_true",
        help="fill codebooks so FP16 codebook sums overflow",
    )
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--peak-rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=6101)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the VPTQ prefill scratch benchmark.")
    module = _build_module(args, args.device)
    activation_dtype = _DTYPES[args.activation_dtype]
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    print(
        f"shape out={args.out_features} in={args.in_features} "
        f"activation={args.activation_dtype} codebook={args.codebook_dtype} "
        f"wide={args.wide}"
    )
    for rows in (int(v) for v in args.rows.split(",") if v):
        x = torch.randn(
            rows,
            args.in_features,
            generator=generator,
            device=args.device,
            dtype=activation_dtype,
        )
        baseline, candidate = _arm_fns(module, x)
        baseline_peak = _peak_mib(baseline, args.peak_rounds)
        candidate_peak = _peak_mib(candidate, args.peak_rounds)
        result = ab(
            baseline,
            candidate,
            rounds=args.rounds,
            iters=args.iters,
            warmup=1,
            warm_gpu_seconds=0.5,
        )
        print(
            f"rows={rows:5d} peak={baseline_peak:8.2f}->{candidate_peak:8.2f} MiB "
            f"({baseline_peak - candidate_peak:+7.2f}) "
            + format_result("", result)
        )


if __name__ == "__main__":
    main()
