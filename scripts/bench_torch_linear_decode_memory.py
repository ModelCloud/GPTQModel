#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure TorchLinear non-contiguous decode peak memory and latency.

Both arms run in one process so they share the runtime, allocator and device.
The baseline arm reproduces the pre-change full-plane gather formula.

    PYTHONPATH=. python scripts/bench_torch_linear_decode_memory.py --device cpu
    PYTHONPATH=. python scripts/bench_torch_linear_decode_memory.py --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.torch import (
    _decode_248_weight,
    _decode_248_work_dtype,
    _right_shift_unpack,
)


MIB = 1024 * 1024
DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live CPU tensor storage produced during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _operands(args):
    device = torch.device(args.device)
    generator = torch.Generator().manual_seed(args.seed)
    pack_factor = 32 // args.bits
    maxq = (1 << args.bits) - 1
    dequant_dtype = torch.int16 if args.bits == 8 else torch.int8
    rows = (args.in_features + pack_factor - 1) // pack_factor
    groups = (args.in_features + args.group_size - 1) // args.group_size

    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (rows, args.out_features),
        generator=generator,
        dtype=torch.int32,
    ).to(device)
    zeros = torch.randint(
        0,
        maxq + 1,
        (groups, args.out_features),
        generator=generator,
        dtype=dequant_dtype,
    ).to(device)
    scales = (
        torch.rand(groups, args.out_features, generator=generator) * 0.02 + 1e-4
    ).to(torch.float16).to(device)
    g_idx = (
        torch.randperm(args.in_features, generator=generator) // args.group_size
    ).to(torch.int64).to(device)
    shifts = torch.arange(
        0, 32, args.bits, dtype=torch.int32
    ).reshape(1, pack_factor, 1).to(device)
    return qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype


def _baseline_decode(
    qweight,
    zeros,
    g_idx,
    scales,
    *,
    pack_factor,
    shifts,
    dequant_dtype,
    maxq,
    in_features,
    decode_dtype,
):
    """Pre-change full-plane gather formula, kept only for the A/B harness."""

    weight = torch.bitwise_and(
        _right_shift_unpack(
            qweight.unsqueeze(1).expand(-1, pack_factor, -1),
            shifts,
            dequant_dtype,
        ),
        maxq,
    )
    weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])
    wide = decode_dtype != scales.dtype
    if wide:
        work_dtype = _decode_248_work_dtype(scales.dtype, decode_dtype)
        zeros = zeros.to(work_dtype)
        diff = weight[:in_features] - zeros[g_idx]
        return (
            scales.to(work_dtype)[g_idx] * diff.to(work_dtype)
        ).to(decode_dtype)
    return scales[g_idx] * (weight[:in_features] - zeros[g_idx])


def _measure(fn, args, ignore):
    with torch.inference_mode():
        warm = fn()
    del warm
    gc.collect()

    if args.device.startswith("cuda"):
        device = torch.device(args.device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        with torch.inference_mode():
            output = fn()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        output_bytes = output.untyped_storage().nbytes()
        del output
    else:
        gc.collect()
        probe = _LiveBytesProbe(ignore=ignore)
        with torch.inference_mode(), probe:
            output = fn()
        peak = probe.peak
        output_bytes = output.untyped_storage().nbytes()
        del output

    samples = []
    with torch.inference_mode():
        for _ in range(args.iters):
            started = time.perf_counter()
            output = fn()
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(args.device))
            samples.append((time.perf_counter() - started) * 1000.0)
            del output
    return peak, output_bytes, samples


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:N")
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--bits", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument(
        "--decode-dtype",
        choices=sorted(DTYPES),
        default="bfloat16",
    )
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main():
    args = _parse_args()
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")

    decode_dtype = DTYPES[args.decode_dtype]
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = (
        _operands(args)
    )
    kwargs = {
        "pack_factor": pack_factor,
        "wf_unsqueeze_neg_one": shifts,
        "dequant_dtype": dequant_dtype,
        "maxq": maxq,
        "in_features": args.in_features,
        "decode_dtype": decode_dtype,
        "num_itr": 1,
        "contiguous_group_size": None,
    }
    def baseline():
        return _baseline_decode(
            qweight,
            zeros,
            g_idx,
            scales,
            pack_factor=pack_factor,
            shifts=shifts,
            dequant_dtype=dequant_dtype,
            maxq=maxq,
            in_features=args.in_features,
            decode_dtype=decode_dtype,
        )

    def candidate():
        return _decode_248_weight(qweight, zeros, g_idx, scales, **kwargs)

    with torch.inference_mode():
        expected = baseline()
        actual = candidate()
        if not torch.equal(expected, actual):
            raise SystemExit("candidate decode is not bitwise equal to baseline")
    del expected, actual

    ignore = (qweight, zeros, g_idx, scales, shifts)
    for name, fn in (("baseline", baseline), ("candidate", candidate)):
        peak, output_bytes, samples = _measure(fn, args, ignore)
        print(
            f"{name}: peak={peak / MIB:.2f} MiB "
            f"output={output_bytes / MIB:.2f} MiB "
            f"median={statistics.median(samples):.3f} ms "
            f"min={min(samples):.3f} ms max={max(samples):.3f} ms"
        )


if __name__ == "__main__":
    main()
