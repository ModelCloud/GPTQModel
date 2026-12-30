#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure VPTQ CUDA dense-path transient weight scratch and latency.

Run this script from two checkouts (or put one checkout first on
``PYTHONPATH``) to compare the before/after table in ``docs/vptq.md`` and
``docs/kernel-scratch-lifecycle.md``.  Peak is the
``torch.cuda.max_memory_allocated`` delta above the module's packed weights;
latency is the median CUDA-event time of a single forward.
"""

from __future__ import annotations

import argparse
import statistics

import torch

from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.utils.vptq import pack_vptq_indices


MIB = 1024 * 1024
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
        bias=False,
        vector_lens=(-1, args.vector_len),
        num_centroids=(-1, args.num_centroids),
        num_res_centroids=(-1, args.num_res_centroids),
        group_size=args.in_features,
        dtype=_DTYPES[args.codebook_dtype],
    ).to(device).eval()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        if args.wide:
            # 40000 + 40000 overflows FP16 but stays finite in FP32.
            module.centroids.weight.fill_(40000.0)
            if module.enable_residual:
                module.res_centroids.weight.fill_(40000.0)
        else:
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
                    ).to(module.centroids.weight.dtype)
                )
        for group in range(module.group_num):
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


def _measure(module, x, iters):
    with torch.inference_mode():
        for _ in range(2):
            module(x)
        torch.cuda.synchronize()
        peaks = []
        times = []
        digest = None
        for _ in range(iters):
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out = module(x)
            end.record()
            torch.cuda.synchronize()
            peaks.append(torch.cuda.max_memory_allocated() - base)
            times.append(start.elapsed_time(end))
            if digest is None:
                digest = float(out.float().sum().item())
    return min(peaks) / MIB, statistics.median(times), digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-features", type=int, default=14336)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", default="1,8,64,512")
    parser.add_argument(
        "--activation-dtype",
        choices=sorted(_DTYPES),
        default="float16",
    )
    parser.add_argument(
        "--codebook-dtype",
        choices=sorted(_DTYPES),
        default="float16",
    )
    parser.add_argument("--vector-len", type=int, default=8)
    parser.add_argument("--num-centroids", type=int, default=16)
    parser.add_argument("--num-res-centroids", type=int, default=4)
    parser.add_argument(
        "--wide",
        action="store_true",
        help="fill codebooks so FP16 codebook sums overflow (needs residual)",
    )
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=6101)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.wide and args.num_res_centroids <= 0:
        parser.error("--wide needs --num-res-centroids > 0 to form a finite FP16 overflow")

    module = _build_module(args, args.device)
    rows = [int(value) for value in args.rows.split(",") if value]
    activation_dtype = _DTYPES[args.activation_dtype]
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    for count in rows:
        x = torch.randn(
            count,
            args.in_features,
            generator=generator,
            device=args.device,
            dtype=activation_dtype,
        )
        if args.wide and activation_dtype in (torch.float16, torch.bfloat16):
            x.mul_(1e-6)
        peak, latency, digest = _measure(module, x, args.iters)
        print(
            f"rows={count:5d}  peak={peak:8.2f} MiB  "
            f"latency={latency:8.3f} ms  sum={digest:.6g}"
        )


if __name__ == "__main__":
    main()
