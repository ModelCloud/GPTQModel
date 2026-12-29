#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure the utils Triton prescale and BitBLAS conversion scratch.

The BitBLAS runtime cannot load on every host (it needs the matching CUDA
NVRTX libraries), so the conversion measurement uses stand-in modules that
allocate one tensor per layer.  The real ``convert_to_bitblas`` loop is
exercised; only the BitBLAS kernel class is replaced.

Run with a clean checkout to compare against a baseline worktree:

    PYTHONPATH=. python scripts/bench_utils_triton_scratch.py --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
import statistics
import threading
import time

import torch
from torch import nn

from gptqmodel.quantization import FORMAT, METHOD, QuantizeConfig
from gptqmodel.utils import bitblas as bitblas_utils
from gptqmodel.utils.fp8_lean_triton import (
    TRITON_AVAILABLE,
    _prescale_bf16_rows,
    fp8_lean_prescale,
)


MIB = 1024 * 1024
PRESCALE_SHAPES = [(1, 14336), (1024, 4096), (1024, 14336), (4096, 32768)]
SAFE_EXPONENT = 100
MIN_ACTIVATION = 1e-3


def _rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def _peak_cpu_bytes(fn):
    gc.collect()
    baseline = _rss_bytes()
    peak = [baseline]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            value = _rss_bytes()
            if value > peak[0]:
                peak[0] = value
            time.sleep(0.001)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        result = fn()
    finally:
        stop.set()
        sampler.join(timeout=1)
    return result, peak[0] - baseline


def _peak_cuda_bytes(fn):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return result, peak


def _bench_prescale(device: torch.device):
    if not TRITON_AVAILABLE or device.type != "cuda":
        print("prescale: Triton CUDA unavailable")
        return
    for rows, features in PRESCALE_SHAPES:
        x = torch.randn((rows, features), dtype=torch.bfloat16, device=device)
        for _ in range(10):
            fp8_lean_prescale(x, safe_exponent=SAFE_EXPONENT, min_activation=MIN_ACTIVATION)
        torch.cuda.synchronize()
        iterations = 500 if rows * features < 20_000_000 else 40
        samples = []
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                fp8_lean_prescale(x, safe_exponent=SAFE_EXPONENT, min_activation=MIN_ACTIVATION)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) / iterations)
        print(f"prescale {rows}x{features}: median {statistics.median(samples):.5f} ms")
        del x
    metadata = []
    for device_cache in _prescale_bf16_rows.device_caches.values():
        for compiled in device_cache[0].values():
            metadata.append(
                {
                    "regs": compiled.n_regs,
                    "spills": compiled.n_spills,
                    "warps": compiled.metadata.num_warps,
                }
            )
    print(f"prescale kernels: {metadata}")


class _SourceLayer(nn.Module):
    def __init__(self, layer_bytes: int, device: torch.device):
        super().__init__()
        self.in_features = 32
        self.out_features = 64
        self.bias = None
        self.weight = torch.ones(layer_bytes, dtype=torch.uint8, device=device)


class _ReplacementLayer(nn.Module):
    def __init__(self, layer_bytes: int, device: torch.device, **kwargs):
        super().__init__()
        self.in_features = kwargs["in_features"]
        self.out_features = kwargs["out_features"]
        self.bias = None
        self.packed = torch.ones(layer_bytes, dtype=torch.uint8, device=device)


def _convert_mock(layers: int, layer_bytes: int, device: torch.device):
    model = nn.Module()
    for index in range(layers):
        setattr(model, f"proj{index}", _SourceLayer(layer_bytes, device))
    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=True,
        format=FORMAT.BITBLAS,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
    )
    original = bitblas_utils._select_bitblas_kernel_class
    bitblas_utils._select_bitblas_kernel_class = lambda qcfg: (
        lambda **kwargs: _ReplacementLayer(layer_bytes, device, **kwargs)
    )
    try:
        return bitblas_utils.convert_to_bitblas(model, _SourceLayer, qcfg, repack=False, dtype=torch.bfloat16)
    finally:
        bitblas_utils._select_bitblas_kernel_class = original


def _bench_bitblas(device: torch.device):
    # ``torch_empty_cache`` runs a full GC after every layer, which is an
    # unrelated per-layer cost; keep the conversion loop itself.
    original_empty_cache = bitblas_utils.torch_empty_cache
    bitblas_utils.torch_empty_cache = lambda *args, **kwargs: None
    try:
        layers, layer_bytes = 8, 8 * MIB
        _, cpu_peak = _peak_cpu_bytes(lambda: _convert_mock(layers, layer_bytes, torch.device("cpu")))
        print(f"bitblas convert CPU peak delta: {cpu_peak / MIB:.2f} MiB")
        if device.type == "cuda" and torch.cuda.is_available():
            _, cuda_peak = _peak_cuda_bytes(lambda: _convert_mock(layers, layer_bytes, device))
            print(f"bitblas convert CUDA peak delta: {cuda_peak / MIB:.2f} MiB")
        samples = []
        for _ in range(10):
            start = time.perf_counter()
            _convert_mock(16, 1024, torch.device("cpu"))
            samples.append(time.perf_counter() - start)
        print(f"bitblas convert 16 layers: median {statistics.median(samples) * 1e3:.3f} ms")
    finally:
        bitblas_utils.torch_empty_cache = original_empty_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    _bench_prescale(device)
    _bench_bitblas(device)


if __name__ == "__main__":
    main()
