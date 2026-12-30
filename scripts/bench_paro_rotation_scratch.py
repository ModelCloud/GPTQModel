#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Paro native rotation scratch, peak memory and latency.

Runs the native forward rotation (`rotate`) and the reverse rotation sweep
with its angle gradient (`rotate_pair_grad`) over decode (M = 1..16) and
prefill (M = 512..8192) row counts.  Peak memory is the delta of
``torch.cuda.max_memory_allocated`` around one call above the caller's inputs;
for ``rotate_pair_grad`` the script also reports the transient scratch left
after subtracting the required outputs (rotated x, rotated grad and the angle
gradient).  Latency is the median CUDA-event time after warmup, and a digest of
the output bits is printed so baseline and candidate runs can be compared.

Run the same command on the baseline and candidate trees:

    PYTHONPATH=. /root/venv/bin/python scripts/bench_paro_rotation_scratch.py \\
        --device cuda:0 --dtype fp32 --hidden 8192 --rows 1,16,512,2048,8192
"""

from __future__ import annotations

import argparse
import hashlib
import statistics

import torch

from gptqmodel.utils.paro import (
    _paro_rotation_op,
    prewarm_paro_rotation_extension,
)


MIB = 1024 * 1024
_DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


def _digest(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:12]


def _pairs_and_theta(hidden: int, krot: int, group_size: int, dtype, device):
    pair_generator = torch.Generator(device="cpu").manual_seed(11)
    pairs = torch.stack(
        [
            torch.cat(
                [
                    torch.randperm(group_size, generator=pair_generator).to(torch.int16)
                    for _ in range(hidden // group_size)
                ]
            )
            for _ in range(krot)
        ]
    ).to(device=device)
    generator = torch.Generator(device=device).manual_seed(17)
    theta = (
        (torch.rand(krot, hidden // 2, generator=generator, device=device) * 0.5 - 0.25).to(dtype=dtype).contiguous()
    )
    return pairs, theta


def _measure(fn, *, iters: int, warmup: int):
    for _ in range(warmup):
        out = fn()
        del out
    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    digest = _digest(*(out if isinstance(out, tuple) else (out,)))
    del out
    torch.cuda.synchronize()

    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del out
    torch.cuda.synchronize()
    return peak, statistics.median(samples), digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="fp32")
    parser.add_argument("--hidden", type=int, default=8192)
    parser.add_argument("--krot", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--rows", default="1,16,512,2048,8192")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--cta-m", type=int, default=8)
    parser.add_argument("--row-pad", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dtype = _DTYPES[args.dtype]
    if not prewarm_paro_rotation_extension(
        fused_rotation=True,
        group_size=args.group_size,
        krot=args.krot,
        device=device,
    ):
        raise RuntimeError("Paro rotation extension is unavailable")
    rotate = _paro_rotation_op("rotate")
    pair_grad = _paro_rotation_op("rotate_pair_grad")

    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    pairs, theta = _pairs_and_theta(args.hidden, args.krot, args.group_size, dtype, device)
    generator = torch.Generator(device=device).manual_seed(29)
    print(
        f"device={torch.cuda.get_device_name(device)} torch={torch.__version__} "
        f"dtype={args.dtype} hidden={args.hidden} krot={args.krot} "
        f"group_size={args.group_size} cta_m={args.cta_m} row_pad={args.row_pad}"
    )

    for rows in (int(item) for item in args.rows.split(",")):
        x = torch.randn(rows, args.hidden, generator=generator, device=device, dtype=torch.float32).to(dtype=dtype)
        grad = torch.randn(rows, args.hidden, generator=generator, device=device, dtype=torch.float32).to(dtype=dtype)

        forward_out_bytes = rows * args.hidden * elem_bytes
        fwd_peak, fwd_ms, fwd_digest = _measure(
            lambda: rotate(x, pairs, theta, None, args.group_size, args.cta_m, args.row_pad, 0),
            iters=args.iters,
            warmup=args.warmup,
        )
        print(
            f"forward rows={rows} peak_mib={fwd_peak / MIB:.3f} "
            f"scratch_mib={(fwd_peak - forward_out_bytes) / MIB:.3f} "
            f"median_ms={fwd_ms:.4f} digest={fwd_digest}"
        )

        required_output_bytes = 2 * rows * args.hidden * elem_bytes + (args.krot * (args.hidden // 2) * 4)
        grad_peak, grad_ms, grad_digest = _measure(
            lambda: pair_grad(x, grad, pairs, theta, args.group_size, args.cta_m, args.row_pad),
            iters=args.iters,
            warmup=args.warmup,
        )
        print(
            f"pair_grad rows={rows} peak_mib={grad_peak / MIB:.3f} "
            f"scratch_mib={(grad_peak - required_output_bytes) / MIB:.3f} "
            f"median_ms={grad_ms:.4f} digest={grad_digest}"
        )


if __name__ == "__main__":
    main()
