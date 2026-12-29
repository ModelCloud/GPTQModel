#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ activation-scaling scratch and latency.

Run the same command in a checkout before and after the change to compare the
shipped ``ScaledActivation`` path in fresh processes. ``--compare-baseline``
adds the pre-change out-of-place formula as a same-process A/B control. On
CUDA the script also records the AWQ Triton GEMV peak so the packed-only audit
claim has a number.

    PYTHONPATH=. python scripts/bench_awq_triton_rest_memory.py --device cpu
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
        python scripts/bench_awq_triton_rest_memory.py --device cuda:0
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

from gptqmodel.quantization.awq.modules.act import ScaledActivation


MIB = 1024 * 1024


class _BaselineScaledActivation(nn.Module):
    """The pre-change out-of-place activation scaling."""

    def __init__(self, module, scales):
        super().__init__()
        self.act = module
        self.scales = nn.Parameter(scales.data)

    def forward(self, x):
        return self.act(x) / self.scales.view(1, 1, -1).to(x.device)


def _cpu_peak_bytes(fn):
    """Return peak live CPU bytes and the output for one call."""

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        out = fn()
    live = 0
    peak = 0
    for event in prof.events():
        live += getattr(event, "self_cpu_memory_usage", 0) or 0
        if live > peak:
            peak = live
    return peak, out


def _cuda_peak_bytes(fn, device):
    """Return ``torch.cuda.max_memory_allocated`` delta and the output."""

    fn()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    out = fn()
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) - baseline, out


def _median_ms(call, *, device, rounds, reps, warmups=3):
    """Median per-call latency in milliseconds after warmups."""

    samples = []
    for _ in range(rounds):
        for _ in range(warmups):
            call()
        if device is not None:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(reps):
            call()
        if device is not None:
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0 / reps)
    return statistics.median(samples)


def _shape(text):
    values = tuple(int(part) for part in text.split(","))
    if len(values) != 3 or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("shape must be a positive 3-D tuple HxWxC")
    return values


def _measure(fn, *, device, rounds, reps):
    if device.type == "cuda":
        peak, out = _cuda_peak_bytes(fn, device)
    else:
        peak, out = _cpu_peak_bytes(fn)
    del out
    latency = _median_ms(fn, device=device if device.type == "cuda" else None, rounds=rounds, reps=reps)
    return peak, latency


def _activation_fixture(shape, dtype, device):
    torch.manual_seed(20261229)
    x = torch.randn(shape, dtype=dtype, device=device)
    scales = torch.rand(shape[-1], dtype=dtype, device=device) + 0.5
    return x, scales


def _measure_activation(args, device):
    dtype = getattr(torch, args.dtype)
    x, scales = _activation_fixture(tuple(args.shape), dtype, device)
    module = ScaledActivation(nn.GELU(), scales.clone()).to(device)
    plane = x.numel() * x.element_size()

    def call():
        with torch.inference_mode():
            return module(x)

    with torch.inference_mode():
        for _ in range(3):
            out = module(x)
            del out
    peak, latency = _measure(call, device=device, rounds=args.rounds, reps=args.reps)
    print(
        f"scaled_activation device={device} dtype={dtype} shape={tuple(args.shape)} "
        f"plane={plane / MIB:.2f} MiB peak={peak / MIB:.2f} MiB "
        f"median={latency:.3f} ms"
    )

    if args.compare_baseline:
        baseline = _BaselineScaledActivation(nn.GELU(), scales.clone()).to(device)

        def baseline_call():
            with torch.inference_mode():
                return baseline(x)

        with torch.inference_mode():
            for _ in range(3):
                out = baseline(x)
                del out
        base_peak, base_latency = _measure(baseline_call, device=device, rounds=args.rounds, reps=args.reps)
        with torch.inference_mode():
            exact = torch.equal(module(x), baseline(x))
        print(
            f"baseline_ab peak={base_peak / MIB:.2f} -> {peak / MIB:.2f} MiB "
            f"median={base_latency:.3f} -> {latency:.3f} ms bitwise={exact}"
        )


def _measure_gemv(device):
    try:
        from gptqmodel.quantization.awq.modules.triton.gemv import awq_gemv_triton
    except ImportError as exc:
        print(f"awq_gemv_triton skipped: {exc}")
        return

    rows, in_features, out_features, group_size = 4, 1024, 1024, 128
    torch.manual_seed(19)
    x = torch.randn(rows, in_features, dtype=torch.float16, device=device)
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (out_features, in_features // 8),
        device=device,
        dtype=torch.int32,
    )
    groups = in_features // group_size
    qzeros = torch.randint(
        -(2**31),
        2**31 - 1,
        (out_features, (groups + 7) // 8),
        device=device,
        dtype=torch.int32,
    )
    scales = torch.rand((out_features, groups), device=device, dtype=torch.float16).mul_(0.02).add_(0.01)

    def call():
        with torch.inference_mode():
            return awq_gemv_triton(x, qweight, scales, qzeros, group_size)

    peak, latency = _measure(call, device=device, rounds=3, reps=10)
    with torch.inference_mode():
        out = call()
    out_plane = out.numel() * out.element_size()
    print(
        f"awq_gemv_triton shape=({rows},{out_features},{in_features}) "
        f"output={out_plane / MIB:.3f} MiB peak={peak / MIB:.3f} MiB "
        f"median={latency:.3f} ms"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shape", type=_shape, default=_shape("2,1024,4096"))
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--compare-baseline", action="store_true")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"torch={torch.__version__} threads={torch.get_num_threads()} device={device} name={name}")
    _measure_activation(args, device)
    if device.type == "cuda":
        _measure_gemv(device)


if __name__ == "__main__":
    main()
