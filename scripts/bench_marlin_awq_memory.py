#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ-Marlin preparation scratch, peak memory and latency.

Run the same command on the baseline and candidate checkouts.  Peak deltas use
``torch.cuda.max_memory_allocated``; timings use CUDA events or synchronized
host timers.  Output SHA-256 values are printed so a baseline/candidate pair
can be checked for bitwise parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from functools import partial

import torch

from gptqmodel.nn_modules.qlinear.marlin_awq import AwqMarlinLinear
from gptqmodel.utils import marlin as marlin_utils
from gptqmodel.utils.backend import BACKEND


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_delta(device: torch.device, fn):
    _sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = fn()
        _sync(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        return peak, result
    result = fn()
    _sync(device)
    return 0, result


def _time_cuda_events(device: torch.device, fn, warmup: int, iters: int):
    if device.type != "cuda":
        for _ in range(warmup):
            fn()
        _sync(device)
        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            fn()
            _sync(device)
            samples.append((time.perf_counter() - start) * 1000.0)
        return statistics.median(samples)

    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def _time_post_init(args, device, dtype, warmup: int, iters: int) -> float:
    samples = []
    for index in range(warmup + iters):
        layer = _build_layer(args, device, dtype)
        _sync(device)
        start = time.perf_counter()
        layer.post_init()
        _sync(device)
        if index >= warmup:
            samples.append((time.perf_counter() - start) * 1000.0)
        del layer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return statistics.median(samples)


def _time_wall(device: torch.device, fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _build_layer(args, device: torch.device, dtype: torch.dtype):
    layer = AwqMarlinLinear(
        bits=args.bits,
        group_size=args.group_size,
        desc_act=False,
        sym=False,
        in_features=args.in_features,
        out_features=args.out_features,
        bias=True,
        dtype=dtype,
        backend=BACKEND.MARLIN,
        register_buffers=True,
    ).to(device)
    generator = torch.Generator().manual_seed(args.seed)
    with torch.no_grad():
        layer.qweight.copy_(
            torch.randint(
                -(2**31),
                2**31 - 1,
                layer.qweight.shape,
                dtype=torch.int32,
                generator=generator,
            ).to(device)
        )
        layer.qzeros.copy_(
            torch.randint(
                -(2**31),
                2**31 - 1,
                layer.qzeros.shape,
                dtype=torch.int32,
                generator=generator,
            ).to(device)
        )
        layer.scales.copy_(
            (torch.rand(layer.scales.shape, generator=generator) * 0.01)
            .to(dtype)
            .to(device)
        )
        layer.bias.copy_(
            (torch.randn(layer.bias.shape, generator=generator) * 0.01)
            .to(dtype)
            .to(device)
        )
    return layer


def _digest(tensor: torch.Tensor) -> str:
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=11008)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--prefill-rows", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()

    # Prewarm the JIT extension before measuring post_init.
    marlin_utils.prewarm_marlin_extension(dtype)

    # Peak and timing for one fresh layer's post_init.
    layer = _build_layer(args, device, dtype)
    peak_layer, _ = _peak_delta(device, layer.post_init)
    post_init_ms = _time_post_init(
        args, device, dtype, args.warmup, max(3, args.iters // 5)
    )

    groups = (
        args.in_features // args.group_size
        if args.group_size > 0
        else 1
    )
    pack_factor = 32 // args.bits
    del layer
    torch.cuda.empty_cache()

    # Zero-point helper peak and latency on a packed AWQ input.
    packed_qzeros = torch.randint(
        0,
        1 << 30,
        (groups, args.out_features // pack_factor),
        dtype=torch.int32,
        device=device,
    )
    peak_zp, zp_output = _peak_delta(
        device,
        partial(
            marlin_utils.awq_to_marlin_zero_points,
            packed_qzeros,
            groups,
            args.out_features,
            args.bits,
        ),
    )
    del zp_output
    zero_point_fn = partial(
        marlin_utils.awq_to_marlin_zero_points,
        packed_qzeros,
        groups,
        args.out_features,
        args.bits,
    )
    zp_ms = _time_wall(
        device, zero_point_fn, args.warmup, args.iters
    )
    del packed_qzeros

    # Scale exactness check on FP32 scales, matching a checkpoint before cast.
    fp32_scales = (
        torch.randn(groups, args.out_features, dtype=torch.float32, device=device)
        .to(dtype)
        .to(torch.float32)
    )
    peak_scale, exact = _peak_delta(
        device,
        partial(marlin_utils.marlin_scale_cast_is_exact, fp32_scales, dtype),
    )
    scale_fn = partial(marlin_utils.marlin_scale_cast_is_exact, fp32_scales, dtype)
    scale_ms = _time_wall(
        device, scale_fn, args.warmup, args.iters
    )
    del fp32_scales

    # Rebuild and repack a layer for forward latency and output hashes.
    layer = _build_layer(args, device, dtype)
    layer.post_init()
    layer.eval()
    decode_x = torch.randn(
        args.rows, args.in_features, dtype=dtype, device=device
    )
    prefill_x = torch.randn(
        args.prefill_rows, args.in_features, dtype=dtype, device=device
    )
    with torch.inference_mode():
        decode_out = layer(decode_x)
        prefill_out = layer(prefill_x)
        decode_ms = _time_cuda_events(
            device, partial(layer, decode_x), args.warmup, args.iters
        )
        prefill_ms = _time_cuda_events(
            device, partial(layer, prefill_x), args.warmup, max(5, args.iters // 3)
        )
        torch.cuda.synchronize(device)
        decode_hash = _digest(decode_out)
        prefill_hash = _digest(prefill_out)

    record = {
        "device": str(device),
        "in_features": args.in_features,
        "out_features": args.out_features,
        "group_size": args.group_size,
        "bits": args.bits,
        "dtype": args.dtype,
        "post_init_peak_bytes": peak_layer,
        "post_init_ms": post_init_ms,
        "zero_point_peak_bytes": peak_zp,
        "zero_point_ms": zp_ms,
        "scale_check_peak_bytes": peak_scale,
        "scale_check_ms": scale_ms,
        "scale_cast_exact": bool(exact),
        "decode_rows": args.rows,
        "decode_ms": decode_ms,
        "prefill_rows": args.prefill_rows,
        "prefill_ms": prefill_ms,
        "decode_sha256": decode_hash,
        "prefill_sha256": prefill_hash,
    }
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
