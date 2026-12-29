#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ packing, rounding and repacking scratch and latency.

Run the same command on the baseline and candidate checkouts.  Peak memory is
the synchronized ``torch.cuda.max_memory_allocated`` delta on CUDA and the
live-storage peak of a ``TorchDispatchMode`` allocation probe on CPU (inputs
excluded).  Latency is the median wall-clock per call.

Usage:
    PYTHONPATH=. /root/venv/bin/python scripts/bench_awq_utils_memory.py --device cpu --size 2048
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python scripts/bench_awq_utils_memory.py --device cuda:0 --size 4096
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.awq.utils.packing_utils import pack_exllama, unpack_reorder_pack
from gptqmodel_torch.awq import (
    AWQ_ORDER,
    _awq_round_quotient,
    _pack_contiguous,
    awq_affine_codes,
    pack_awq_columns,
)
from gptqmodel_torch.awq_quantize import (
    _awq_bound_affine_codes,
    _awq_round_affine_codes,
    quantize_awq_weight,
)


class _AllocationProbe(TorchDispatchMode):
    """Track the peak live bytes of newly allocated storages."""

    def __init__(self, inputs):
        super().__init__()
        self._existing = {tensor.untyped_storage().data_ptr() for tensor in inputs if isinstance(tensor, torch.Tensor)}
        self._live = {}
        self.peak_bytes = 0

    def _live_bytes(self):
        total = 0
        dead = []
        for ptr, (ref, nbytes) in self._live.items():
            if ref() is None:
                dead.append(ptr)
            else:
                total += nbytes
        for ptr in dead:
            del self._live[ptr]
        return total

    def _record(self, value):
        if not isinstance(value, torch.Tensor):
            return
        storage = value.untyped_storage()
        ptr = storage.data_ptr()
        if ptr == 0 or ptr in self._existing or ptr in self._live:
            return
        self._live[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        values = out if isinstance(out, tuple) else (out,)
        for value in values:
            self._record(value)
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())
        return out


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_bytes(device, inputs, fn):
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = fn()
        _sync(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del result
        return peak
    with _AllocationProbe(inputs) as probe:
        result = fn()
    del result
    return probe.peak_bytes


def _median_ms(device, fn, warmup, iters):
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


def _benchmark_cases(size, device):
    """Return ``(name, inputs, fn)`` tuples for the shared AWQ helpers."""

    group = 128 if size % 128 == 0 else size
    rows = size
    columns = size
    groups = max(1, columns // group)
    dtype = torch.float16

    weight = torch.randn(rows, columns, dtype=dtype, device=device)
    codes = torch.randint(0, 16, (rows, columns), dtype=torch.int32, device=device)
    codes64 = codes.to(torch.int64)
    zeros = torch.randint(0, 16, (rows // group, columns), dtype=torch.int32, device=device)
    qweight = torch.randint(-(2**31), 2**31 - 1, (rows, columns // 8), dtype=torch.int32, device=device)
    qzeros = torch.randint(-(2**31), 2**31 - 1, (rows // group, columns // 8), dtype=torch.int32, device=device)

    flat_weight = weight.reshape(-1, group)
    flat_scales = torch.rand(flat_weight.shape[0], 1, dtype=dtype, device=device) + 0.5
    flat_zeros = torch.randint(0, 16, (flat_weight.shape[0], 1), dtype=torch.int32, device=device).to(dtype)

    bound_codes = torch.randint(0, 16, (rows, columns), dtype=torch.int32, device=device).to(dtype)
    bound_zeros = torch.randint(0, 17, (rows, 1), dtype=torch.int32, device=device).to(dtype)
    bound_scales = torch.rand(rows, 1, dtype=dtype, device=device) + 0.5
    bound_scales[::7] = torch.tensor(torch.finfo(dtype).max / 15, dtype=dtype, device=device)

    affine_scales = torch.rand(rows, groups, dtype=dtype, device=device) + 0.5
    affine_zeros = torch.randint(0, 16, (rows, groups), dtype=torch.int32, device=device).to(dtype)
    group_index = torch.randint(0, groups, (columns,), dtype=torch.int64, device=device)

    quotient_rows = max(1025, size // 2 + 1)
    quotient_columns = max(1024, size // 2)
    numerator = torch.randn(quotient_rows, quotient_columns, dtype=torch.float32, device=device)
    divisor = torch.rand(quotient_rows, 1, dtype=torch.float32, device=device) + 0.5

    return [
        ("quantize_awq_weight 4b g128", (weight,), lambda: quantize_awq_weight(weight, bits=4, group_size=group)),
        ("quantize_awq_weight 8b g128", (weight,), lambda: quantize_awq_weight(weight, bits=8, group_size=group)),
        ("pack_awq_columns 4b int32", (codes,), lambda: pack_awq_columns(codes, 4, order=AWQ_ORDER)),
        ("_pack_contiguous 8b int32", (codes,), lambda: _pack_contiguous(codes, 8)),
        ("_pack_contiguous 8b int64", (codes64,), lambda: _pack_contiguous(codes64, 8)),
        (
            "unpack_reorder_pack 4b",
            (qweight, qzeros),
            lambda: unpack_reorder_pack(qweight, qzeros, 4),
        ),
        ("pack_exllama 4b int32", (codes, zeros), lambda: pack_exllama(codes, zeros, 4)),
        (
            "_awq_round_affine_codes fp16",
            (flat_weight, flat_scales, flat_zeros),
            lambda: _awq_round_affine_codes(flat_weight, flat_scales, flat_zeros, 15),
        ),
        (
            "_awq_bound_affine_codes fp16",
            (bound_codes, bound_zeros, bound_scales),
            lambda: _awq_bound_affine_codes(bound_codes, bound_zeros, bound_scales, 15),
        ),
        (
            "awq_affine_codes regular group",
            (weight, affine_scales, affine_zeros),
            lambda: awq_affine_codes(weight, affine_scales, affine_zeros, group, 15),
        ),
        (
            "awq_affine_codes irregular group",
            (weight, affine_scales, affine_zeros, group_index),
            lambda: awq_affine_codes(weight, affine_scales, affine_zeros, group_index, 15),
        ),
        (
            "_awq_round_quotient fp32",
            (numerator, divisor),
            lambda: _awq_round_quotient(numerator, divisor),
        ),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()

    torch.manual_seed(20261229)
    load = os.getloadavg() if hasattr(os, "getloadavg") else ()
    print(
        f"# device={device} size={args.size} torch={torch.__version__} "
        f"cuda={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'n/a'} "
        f"threads={torch.get_num_threads()} loadavg={load}"
    )
    print(f"{'operation':44s} {'peak MiB':>10s} {'latency ms':>12s}")

    for name, inputs, fn in _benchmark_cases(args.size, device):
        peak = _peak_bytes(device, inputs, fn)
        latency = _median_ms(device, fn, args.warmup, args.iters)
        print(f"{name:44s} {peak / (1024 * 1024):10.2f} {latency:12.3f}")
        del inputs, fn


if __name__ == "__main__":
    main()
