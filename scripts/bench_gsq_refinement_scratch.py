#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GSQ local-refinement candidate scratch and latency.

Run the same command on a baseline checkout and the candidate checkout. Peak
memory is the synchronized ``torch.cuda.max_memory_allocated`` delta around one
call; latency is the median of synchronized calls. The metric factor is
precomputed outside the measured window so the numbers isolate the candidate
bank and its relaxation planes.

Example:

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python scripts/bench_gsq_refinement_scratch.py \
        --device cuda:0 --shape 256x4096 --steps 2
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from functools import partial

import torch

from gptqmodel.quantization import GSQConfig
from gptqmodel.quantization.gsq_qqq import qqq_candidate_values, refine_qqq_codes
from gptqmodel.quantization.gsq_scalar import refine_affine_scalar


MIB = 1024 * 1024


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_delta(device, function):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _sync(device)
    baseline = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    result = function()
    _sync(device)
    peak = (
        torch.cuda.max_memory_allocated(device) - baseline
        if device.type == "cuda" else 0
    )
    return peak, result


def _median_ms(device, function, *, warmup=1, iters=5):
    for _ in range(warmup):
        result = function()
        del result
    samples = []
    for _ in range(iters):
        _sync(device)
        start = time.perf_counter()
        result = function()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
        del result
    return statistics.median(samples)


def _parse_shape(value):
    rows, columns = value.lower().split("x")
    return int(rows), int(columns)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shape", default="256x4096", help="output x input shape")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA device requested but CUDA is unavailable")
    rows, width = _parse_shape(args.shape)
    if width % args.group_size:
        parser.error(f"{args.shape} input width is not divisible by group size {args.group_size}")

    torch.manual_seed(0)
    codes = torch.randint(0, 16, (rows, width), device=device, dtype=torch.int64)
    candidates = torch.randint(0, 16, (rows, width, 16), device=device, dtype=torch.int64)
    scales = torch.rand(rows, width // args.group_size, device=device, dtype=torch.float32) + 0.5
    channel = torch.ones(rows, device=device)
    weight = torch.randn(rows, width, device=device, dtype=torch.float32) * 0.1
    zeros = torch.full_like(scales, 8)
    groups = torch.arange(width, device=device, dtype=torch.int64) // args.group_size
    target = torch.randn(rows, width, device=device, dtype=torch.float32) * 0.1
    factor = torch.eye(width, device=device, dtype=torch.float32)
    cross = torch.zeros(width, width, device=device, dtype=torch.float32)
    config = GSQConfig(
        enabled=True, steps=args.steps, candidates=16, max_candidate_bytes=64 * MIB,
    )

    cases = [
        (
            "candidate_decode_grouped",
            partial(
                qqq_candidate_values, candidates, scales, group_size=args.group_size,
                in_features=width, channel_scales=channel,
            ),
        ),
        (
            "candidate_decode_channelwise",
            partial(qqq_candidate_values, candidates, scales[:, :1], group_size=-1, in_features=width),
        ),
        (
            "qqq_refinement",
            partial(
                refine_qqq_codes, codes, scales, target=target, group_size=args.group_size,
                hessian=factor, cross_moment=cross, channel_scales=channel, config=config,
                _factor=factor,
            ),
        ),
        (
            "affine_refinement",
            partial(
                refine_affine_scalar, weight, scales, zeros, groups, target=target, bits=4,
                config=config, hessian=factor, cross_moment=cross, _metric=(factor, None),
            ),
        ),
    ]
    for name, function in cases:
        peak, result = _peak_delta(device, function)
        del result
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        latency = _median_ms(device, function, iters=args.iters)
        print(
            f"{name}: shape={rows}x{width} peak={peak / MIB:.1f} MiB "
            f"latency={latency:.2f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
