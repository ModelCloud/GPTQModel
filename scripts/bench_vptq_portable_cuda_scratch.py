#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure VPTQ portable CUDA decode/prefill scratch and latency.

``--op group-major`` compares the plain-codebook group-major decode before
and after removing the full FP32 weight plane. ``--op prefill`` compares the
single full FP32 product plane with the bounded row-chunk reduction. Both
arms alternate inside one process through ``scripts/bench_ab.py``.
"""

from __future__ import annotations

import argparse

import torch

from gptqmodel.nn_modules.qlinear._numerics import (
    codebook_rounding_dtype,
    linear_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.utils.vptq import pack_vptq_indices, unpack_vptq_indices
from scripts.bench_ab import ab, format_result


_MIB = 1024 * 1024
_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def _build_module(args, device):
    module = VPTQLinear(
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
        module.centroids.weight.copy_(
            (
                torch.randn(
                    module.centroids.weight.shape, generator=generator, device=device
                )
                * 0.2
            ).to(module.centroids.weight.dtype)
        )
        if module.enable_residual:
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
        main = torch.randint(
            0,
            module.num_centroids,
            (module.num_indices, module.group_size),
            generator=generator,
            device=device,
            dtype=torch.int64,
        )
        residual = None
        if module.enable_residual:
            residual = torch.randint(
                0,
                module.num_res_centroids,
                (module.num_indices, module.group_size),
                generator=generator,
                device=device,
                dtype=torch.int64,
            )
        module.indices[0].copy_(
            pack_vptq_indices(
                main,
                module.index_bits,
                res_indices=residual,
                res_bits=module.res_index_bits,
            )
        )
        module.bias.fill_(0.5)
    module._refresh_codebook_bound()
    module.optimized = True
    return module


def _old_group_major(module, dtype):
    """Pre-change group-major gather: FP32 intermediate then cast."""

    device = module.centroids.weight.device
    flat_centroids = module.centroids.weight.view(-1, module.vector_len)
    indices, _ = unpack_vptq_indices(
        module.indices, module.index_bits, module.group_size
    )
    offsets = torch.arange(module.group_num, device=device, dtype=torch.int64)[:, None]
    offsets = offsets * module.num_centroids
    selected = flat_centroids[indices.reshape(module.group_num, -1) + offsets]
    selected = selected.view(
        module.group_num, module.num_indices, module.group_size, module.vector_len
    ).permute(0, 1, 3, 2)
    arithmetic_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    weight = selected.to(arithmetic_dtype).reshape(
        module.group_num, -1, module.group_size
    )
    weight = weight.permute(1, 0, 2).reshape(-1, module.group_num * module.group_size)
    if module.row_padding:
        weight = weight[:-module.row_padding]
    return weight[:, : module.in_features].to(dtype)


def _arms(module, x, op):
    rounding_dtype = codebook_rounding_dtype(x.dtype, module.centroids.weight.dtype)
    if op == "group-major":
        def baseline():
            weight = _old_group_major(module, rounding_dtype).to(dtype=x.dtype)
            bias = module._promote_stored_bias(x, module.bias)
            return linear_fp32_reduce(x, weight, bias)

        def candidate():
            return module(x)

        return baseline, candidate

    def baseline():
        weight = module.dequantize(dtype=rounding_dtype).to(dtype=x.dtype)
        bias = module._promote_stored_bias(x, module.bias)
        return linear_fp32_reduce(x, weight, bias)

    def candidate():
        return module(x)

    return baseline, candidate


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
    parser.add_argument("--op", choices=("group-major", "prefill"), required=True)
    parser.add_argument("--in-features", type=int, default=None)
    parser.add_argument("--out-features", type=int, default=None)
    parser.add_argument("--rows", default="1,8")
    parser.add_argument("--vector-len", type=int, default=8)
    parser.add_argument("--num-centroids", type=int, default=16)
    parser.add_argument("--num-res-centroids", type=int, default=-1)
    parser.add_argument("--codebook-dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--activation-dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--peak-rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=6101)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")
    if args.op == "group-major":
        args.in_features = args.in_features or 4096
        args.out_features = args.out_features or 4096
        args.num_centroids = args.num_centroids or 4096
        args.num_res_centroids = -1
    else:
        args.in_features = args.in_features or 1024
        args.out_features = args.out_features or 14336
        args.num_res_centroids = args.num_res_centroids if args.num_res_centroids > 1 else 4

    module = _build_module(args, args.device)
    activation_dtype = _DTYPES[args.activation_dtype]
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    print(
        f"op={args.op} shape={args.out_features}x{args.in_features} "
        f"activation={args.activation_dtype} codebook={args.codebook_dtype} "
        f"residual={module.enable_residual}"
    )
    for rows in (int(v) for v in args.rows.split(",") if v):
        x = torch.randn(
            rows,
            args.in_features,
            generator=generator,
            device=args.device,
            dtype=activation_dtype,
        )
        baseline, candidate = _arms(module, x, args.op)
        with torch.inference_mode():
            out_baseline = baseline()
            out_candidate = candidate()
        assert torch.equal(out_baseline, out_candidate), "arms changed the output"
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
