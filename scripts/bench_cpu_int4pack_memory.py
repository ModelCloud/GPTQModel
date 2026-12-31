#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure transient CPU memory and latency of the portable int4pack linears.

Run the same command on the baseline and candidate checkouts. Peak transient
memory is sampled from ``VmRSS`` while one call runs, after ``malloc_trim`` so
freed large allocations are returned to the OS. Timings are the median of
synchronized wall-clock calls with a fixed CPU thread count. The output SHA-256
lets a baseline/candidate pair be checked for bitwise parity.

The script covers the three scratch paths changed by the CPU int4pack memory
work:

* ``bias_*``: biased forward epilogues (FP32/BF16/FP16 activation);
* ``cast_bf16``: the BF16-activation/FP16-scale casting int4pack path;
* ``decode`` and ``grad_forward``: the dense runtime decode used by grad
  fallbacks (and AVX512 export/fallback) across GPTQ and AWQ.
* ``checkpoint_decode``, ``grad_decode_cold`` and ``grad_prefill_cold``: the
  checkpoint-layout dense decode used before the fused runtime layout is
  installed, at pure decode and small/large batch.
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

from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import int4pack_decode_dtype
from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.cpu_features import has_avx512_bf16


MIB = 1024 * 1024
BITS = 4
GROUP_SIZE = 128
BIAS_IN = 1024
WORK_IN = 2048
OUT = 4096

FAMILIES = {
    "fused": TorchFusedLinear,
    "aten": TorchAtenLinear,
    "avx": TorchCpuAvx512Linear,
    "fused_awq": TorchFusedAwqLinear,
    "aten_awq": TorchAtenAwqLinear,
    "avx_awq": TorchCpuAvx512AwqLinear,
}
CASES = (
    "bias_bf16_prefill",
    "bias_bf16_decode",
    "bias_fp32_prefill",
    "bias_fp32_decode",
    "cast_bf16_prefill",
    "cast_bf16_decode",
    "decode",
    "grad_forward",
    "checkpoint_decode",
    "grad_decode_cold",
    "grad_prefill_cold",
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


def _build(family: str, *, in_features: int, bias: bool):
    generator = torch.Generator().manual_seed(17)
    cls = FAMILIES[family]
    if family.endswith("_awq"):
        module = cls(
            bits=BITS,
            group_size=GROUP_SIZE,
            sym=False,
            desc_act=False,
            in_features=in_features,
            out_features=OUT,
            bias=bias,
            pack_dtype=torch.int32,
            register_buffers=True,
        )
        module.qweight.copy_(
            torch.randint(
                0, 2**31, module.qweight.shape, generator=generator, dtype=torch.int64
            ).to(torch.int32)
        )
        module.qzeros.copy_(
            torch.randint(
                0, 2**31, module.qzeros.shape, generator=generator, dtype=torch.int64
            ).to(torch.int32)
        )
        module.scales.copy_(
            ((torch.rand(module.scales.shape, generator=generator) * 0.25) + 0.5).to(
                torch.float16
            )
        )
    else:
        module = cls(
            bits=BITS,
            group_size=GROUP_SIZE,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=OUT,
            bias=bias,
            pack_dtype=torch.int32,
            register_buffers=True,
            format=FORMAT.GPTQ_V2,
        )
        module.qweight.copy_(
            torch.randint(
                0, 2**31, module.qweight.shape, generator=generator, dtype=torch.int64
            ).to(torch.int32)
        )
        module.qzeros.copy_(
            torch.randint(
                0, 2**31, module.qzeros.shape, generator=generator, dtype=torch.int64
            ).to(torch.int32)
        )
        module.scales.copy_(
            ((torch.rand(module.scales.shape, generator=generator) * 0.25) + 0.5).to(
                torch.float16
            )
        )
        module.g_idx.zero_()
    if bias:
        module.bias.copy_(
            (torch.randn(module.bias.shape, generator=generator) * 0.1).to(
                module.bias.dtype
            )
        )
    module.post_init()
    module.eval()
    return module


def _decode_call(module, family: str, activation_dtype: torch.dtype):
    if family == "avx":
        dtype = int4pack_decode_dtype(module, activation_dtype)
        return lambda: module.dequantize_weight(dtype=dtype)
    if family == "avx_awq":
        dtype = module._decode_dtype_for_activation(module._dequant_scales_dtype)
        return lambda: module.dequantize_weight(dtype=dtype)
    return lambda: module._runtime_dense_weight(
        activation_dtype, use_zero_codes=False
    )


def _run_case(case: str, family: str, *, warmup: int, iters: int, peak_repeats: int):
    if case.startswith("bias_fp32") and family not in ("fused", "fused_awq"):
        return None
    if case.startswith("cast_") and family not in (
        "fused",
        "aten",
        "fused_awq",
        "aten_awq",
    ):
        return None
    if case.startswith("bias_"):
        dtype = torch.float32 if "fp32" in case else torch.bfloat16
        rows = 1 if case.endswith("_decode") else 2048
        module = _build(family, in_features=BIAS_IN, bias=True)
        torch.manual_seed(1234)
        x = torch.randn(rows, BIAS_IN, dtype=dtype)
        fn = lambda: module(x)  # noqa: E731
        scope = torch.no_grad
        shape = f"{rows}x{BIAS_IN}->{OUT}"
    elif case.startswith("cast_"):
        rows = 1 if case.endswith("_decode") else 2048
        module = _build(family, in_features=WORK_IN, bias=False)
        torch.manual_seed(1234)
        x = torch.randn(rows, WORK_IN, dtype=torch.bfloat16)
        fn = lambda: module(x)  # noqa: E731
        scope = torch.no_grad
        shape = f"{rows}x{WORK_IN}->{OUT}"
    elif case == "decode":
        rows = 0
        module = _build(family, in_features=WORK_IN, bias=False)
        fn = None
        scope = torch.no_grad
        shape = f"decode {WORK_IN}->{OUT}"
    elif case == "checkpoint_decode":
        rows = 0
        module = _build(family, in_features=WORK_IN, bias=False)
        torch.manual_seed(1234)
        x = torch.randn(1, module.in_features, dtype=torch.bfloat16)
        fn = lambda: module._dense_weight_for_activation(x)  # noqa: E731
        scope = torch.no_grad
        shape = f"checkpoint decode {WORK_IN}->{OUT}"
    elif case in ("grad_decode_cold", "grad_prefill_cold"):
        rows = 1 if case == "grad_decode_cold" else 2048
        module = _build(family, in_features=WORK_IN, bias=False)
        torch.manual_seed(1234)
        x = torch.randn(rows, WORK_IN, dtype=torch.bfloat16, requires_grad=True)
        fn = lambda: module(x)  # noqa: E731
        scope = torch.enable_grad
        shape = f"{rows}x{WORK_IN}->{OUT} cold grad"
    else:  # grad_forward
        rows = 2048
        module = _build(family, in_features=WORK_IN, bias=False)
        torch.manual_seed(1234)
        x = torch.randn(rows, WORK_IN, dtype=torch.bfloat16, requires_grad=True)
        fn = lambda: module(x)  # noqa: E731
        scope = torch.enable_grad
        shape = f"{rows}x{WORK_IN}->{OUT} grad"

    cold_cases = (
        "checkpoint_decode",
        "grad_decode_cold",
        "grad_prefill_cold",
    )
    if case not in cold_cases:
        # Install the runtime layout once before measuring either path.
        probe_dtype = torch.float32 if case.startswith("bias_fp32") else torch.bfloat16
        with torch.no_grad():
            torch.manual_seed(1234)
            probe_rows = max(1, rows)
            module(torch.randn(probe_rows, module.in_features, dtype=probe_dtype))
    if fn is None:
        fn = _decode_call(module, family, torch.bfloat16)

    def call():
        with scope():
            return fn()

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
        "case": case,
        "family": family,
        "shape": shape,
        "peak_mib": peak / MIB,
        "latency_ms": latency,
        "sha": digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--peak-repeats", type=int, default=3)
    args = parser.parse_args()

    families = [name.strip() for name in args.families.split(",") if name.strip()]
    cases = [name.strip() for name in args.cases.split(",") if name.strip()]
    unknown = [name for name in families + cases if name not in FAMILIES and name not in CASES]
    if unknown:
        raise SystemExit(f"unknown family or case: {', '.join(unknown)}")

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print(f"host={platform.platform()}")
    print(
        f"torch={torch.__version__} threads={torch.get_num_threads()} "
        f"avx512_bf16={has_avx512_bf16()} warmup={args.warmup} iters={args.iters}"
    )
    print("case,family,shape,peak_MiB,latency_ms,sha256_16")
    for case in cases:
        for family in families:
            result = _run_case(
                case,
                family,
                warmup=args.warmup,
                iters=args.iters,
                peak_repeats=args.peak_repeats,
            )
            if result is None:
                continue
            print(
                f"{result['case']},{result['family']},{result['shape']},"
                f"{result['peak_mib']:.2f},{result['latency_ms']:.2f},{result['sha']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
