#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure transient CPU memory and latency of the AVX512 INT4 recovery path.

Run the same command on the baseline and candidate checkouts.  Peak transient
memory is sampled from ``VmRSS`` while one call runs, after ``malloc_trim`` so
freed large allocations are returned to the OS.  Latencies are medians of
synchronized wall-clock calls with a fixed CPU thread count.  The output
SHA-256 lets a baseline/candidate pair be checked for bitwise parity.

``subnormal`` and ``overflow`` inputs force the FP64 recovery path; ``normal``
keeps the AVX512-BF16 fast path as a control.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import os
import platform
import statistics
import sys
import threading
import time

import torch

from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.cpu_features import has_avx512_bf16


MIB = 1024 * 1024
BITS = 4
GROUP_SIZE = 128

CLASSES = {
    "gptq": TorchCpuAvx512Linear,
    "awq": TorchCpuAvx512AwqLinear,
}

# (name, rows, in_features, out_features, trigger)
CASES = (
    ("decode_subnormal", 1, 4096, 4096, "subnormal"),
    ("decode_overflow", 1, 4096, 4096, "overflow"),
    ("prefill512_subnormal", 512, 4096, 4096, "subnormal"),
    ("prefill512_overflow", 512, 4096, 4096, "overflow"),
    ("prefill2048_subnormal", 2048, 4096, 4096, "subnormal"),
    ("prefill2048_overflow", 2048, 4096, 4096, "overflow"),
    ("prefill2048_n512_subnormal", 2048, 4096, 512, "subnormal"),
    ("prefill2048_n512_overflow", 2048, 4096, 512, "overflow"),
    ("prefill4096_n512_subnormal", 4096, 4096, 512, "subnormal"),
    ("prefill4096_n512_overflow", 4096, 4096, 512, "overflow"),
    ("normal_prefill512", 512, 4096, 4096, "normal"),
)


def _rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def _peak_rss_delta(fn) -> tuple[int, object]:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("RSS sampling requires Linux /proc")
    libc = ctypes.CDLL("libc.so.6")
    gc.collect()
    libc.malloc_trim(0)

    start = threading.Event()
    stop = threading.Event()
    peak = [0]

    def sample():
        start.wait()
        while not stop.is_set():
            value = _rss_bytes()
            if value > peak[0]:
                peak[0] = value
            time.sleep(0.0002)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    time.sleep(0.01)
    baseline = _rss_bytes()
    peak[0] = baseline
    start.set()
    try:
        result = fn()
    finally:
        stop.set()
        sampler.join(timeout=2)
    return max(0, peak[0] - baseline), result


def _median_latency(fn, *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _digest(tensor: torch.Tensor) -> str:
    if tensor.numel() == 0:
        return "empty"
    raw = tensor.detach().cpu().contiguous().view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()[:16]


def _build(cls, awq: bool, *, in_features: int, out_features: int, trigger: str):
    kwargs = {
        "bits": BITS,
        "group_size": GROUP_SIZE,
        "sym": not awq,
        "desc_act": False,
        "in_features": in_features,
        "out_features": out_features,
        "bias": False,
        "pack_dtype": torch.int32,
        "register_buffers": True,
    }
    if not awq:
        kwargs["format"] = FORMAT.GPTQ_V2
    module = cls(**kwargs)
    groups = in_features // GROUP_SIZE
    if trigger == "subnormal":
        module.qweight.fill_(0x77777777)
        module.qzeros.fill_(0x66666666)
        scales = torch.full((groups, out_features), 0.5, dtype=torch.float32)
        scales[0].fill_(2.0 ** (126 if awq else 15))
    elif trigger == "overflow":
        module.qweight.fill_(-1)
        module.qzeros.fill_(0)
        scales = torch.full((groups, out_features), 0.0625, dtype=torch.float32)
    else:
        module.qweight.fill_(0x77777777)
        module.qzeros.fill_(0x66666666)
        scales = torch.full((groups, out_features), 0.5, dtype=torch.float32)
    module.scales = scales
    if not awq:
        module.g_idx.zero_()
    module.post_init()
    module.eval()
    with torch.inference_mode():
        module(torch.zeros(2, in_features, dtype=torch.bfloat16))
    return module


def _activation(trigger: str, rows: int, in_features: int) -> torch.Tensor:
    x = torch.zeros(rows, in_features, dtype=torch.bfloat16)
    if trigger == "subnormal":
        x[0, 0] = torch.tensor(2.0**-127, dtype=torch.bfloat16)
    elif trigger == "overflow":
        x[0, 0] = torch.finfo(torch.bfloat16).max
    else:
        x[0, 0] = 1.0
    return x


def _warm_runtime():
    """Initialize the extension and its thread pool before timing a case."""
    module = _build(
        TorchCpuAvx512Linear,
        False,
        in_features=512,
        out_features=64,
        trigger="normal",
    )
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    with torch.inference_mode():
        for _ in range(3):
            module(x)


def _run_case(case, family, *, warmup: int, iters: int, peak_repeats: int):
    name, rows, in_features, out_features, trigger = case
    cls = CLASSES[family]
    available, error = cls.cached_validate_once()
    if not available:
        raise RuntimeError(f"{cls.__name__} unavailable: {error}")
    module = _build(
        cls,
        family == "awq",
        in_features=in_features,
        out_features=out_features,
        trigger=trigger,
    )
    x = _activation(trigger, rows, in_features)

    def call():
        with torch.inference_mode():
            return module(x)

    call()
    peak_samples = []
    for _ in range(peak_repeats):
        peak, result = _peak_rss_delta(call)
        peak_samples.append(peak)
        del result
    peak = statistics.median(peak_samples)
    result = call()
    digest = _digest(result)
    del result
    gc.collect()
    latency = _median_latency(call, warmup=warmup, iters=iters)
    return {
        "case": name,
        "class": family,
        "shape": f"{rows}x{in_features}->{out_features}",
        "trigger": trigger,
        "peak_mib": peak / MIB,
        "latency_ms": latency,
        "sha": digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", default=",".join(CLASSES))
    parser.add_argument(
        "--cases", default=",".join(case[0] for case in CASES)
    )
    parser.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--peak-repeats", type=int, default=3)
    args = parser.parse_args()

    if not has_avx512_bf16():
        raise SystemExit("AVX512-BF16 is required for this benchmark")
    classes = [name.strip() for name in args.classes.split(",") if name.strip()]
    case_names = [name.strip() for name in args.cases.split(",") if name.strip()]
    by_name = {case[0]: case for case in CASES}
    unknown = [name for name in classes if name not in CLASSES]
    unknown += [name for name in case_names if name not in by_name]
    if unknown:
        raise SystemExit(f"unknown class or case: {', '.join(unknown)}")

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _warm_runtime()
    # One discarded call lets the allocator and the FP64 GEMM thread pool
    # settle before either arm's first measured case.
    if case_names and classes:
        _run_case(
            by_name[case_names[0]],
            classes[0],
            warmup=1,
            iters=1,
            peak_repeats=1,
        )

    print(f"host={platform.platform()}")
    print(
        f"torch={torch.__version__} threads={torch.get_num_threads()} "
        f"avx512_bf16={has_avx512_bf16()} warmup={args.warmup} iters={args.iters}"
    )
    print("case,class,shape,trigger,peak_MiB,latency_ms,sha256_16")
    for case_name in case_names:
        for family in classes:
            result = _run_case(
                by_name[case_name],
                family,
                warmup=args.warmup,
                iters=args.iters,
                peak_repeats=args.peak_repeats,
            )
            print(
                f"{result['case']},{result['class']},{result['shape']},"
                f"{result['trigger']},{result['peak_mib']:.2f},"
                f"{result['latency_ms']:.2f},{result['sha']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
