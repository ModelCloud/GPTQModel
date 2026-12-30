#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure planar packing transient storage and latency before and after tiling.

The baseline arm emulates the pre-fix implementation that widened the entire
input and output to int64 and then copied the result to int32.  The candidate
arm uses the shipped int32 tile loop.  Both arms run in one process with
alternating order through ``scripts/bench_ab.py``.  Peak memory is the
``torch.cuda.max_memory_allocated`` delta on CUDA or live tensor storage from a
``TorchDispatchMode`` probe on CPU, measured around one call.

Usage:
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_planar_pack_scratch.py --device cuda
    PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_planar_pack_scratch.py --device cpu
"""

from __future__ import annotations

import argparse
import functools
import sys
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab

from gptqmodel.utils import planar_packing
from gptqmodel.utils.planar_packing import planar_pack_cols, planar_pack_rows


MIB = 1024 * 1024
_MASK32 = (1 << 32) - 1


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live CPU tensor storage allocated during one call."""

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
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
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
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _legacy_pack_rows(
    values: torch.Tensor,
    bits: int,
    *,
    pack_dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    n, cols = values.shape
    blocks = n // planar_packing._WORD_BITS
    x = values.to(torch.int64).reshape(blocks, planar_packing._WORD_BITS, cols)
    out = torch.empty((blocks, bits, cols), dtype=torch.int64, device=values.device)
    row = 0
    for width, offset in planar_packing._PLANES[bits]:
        pack_factor = planar_packing._WORD_BITS // width
        plane = (x >> offset) & ((1 << width) - 1)
        reshaped = plane.reshape(blocks, width, pack_factor, cols)
        shifts = torch.arange(pack_factor, dtype=torch.int64, device=values.device).view(1, 1, pack_factor, 1) * width
        out[:, row : row + width] = (reshaped << shifts).sum(dim=2, dtype=torch.int64)
        row += width
    return ((out & _MASK32).reshape(blocks * bits, cols)).to(pack_dtype)


def _legacy_pack_cols(
    values: torch.Tensor,
    bits: int,
    *,
    pack_dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    packed = _legacy_pack_rows(values.transpose(0, 1).contiguous(), bits, pack_dtype=pack_dtype)
    return packed.transpose(0, 1).contiguous()


def _gpu_peak_mib(fn) -> float:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del out
    return peak


def _cpu_peak_mib(fn, ignore=()) -> float:
    probe = _LiveBytesProbe(ignore)
    with probe:
        out = fn()
    peak = probe.peak / MIB
    del out
    return peak


def _parse_shape(value: str) -> tuple[int, int]:
    rows, cols = value.lower().split("x")
    return int(rows), int(cols)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--shapes", nargs="+", default=["4096x4096", "4096x14336"])
    parser.add_argument("--bits", nargs="+", type=int, default=[3, 5, 7])
    parser.add_argument("--orientations", nargs="+", choices=("rows", "cols"), default=["rows", "cols"])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for --device cuda")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(0)
        print(f"GPU={torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)
    else:
        print(f"device=cpu torch={torch.__version__}", flush=True)

    for shape_text in args.shapes:
        rows, cols = _parse_shape(shape_text)
        for bits in args.bits:
            generator = torch.Generator(device=device).manual_seed(20261230 + bits)
            codes = torch.randint(
                0,
                1 << bits,
                (rows, cols),
                generator=generator,
                dtype=torch.int32,
                device=device,
            )
            for orientation in args.orientations:
                if orientation == "rows":
                    legacy = functools.partial(_legacy_pack_rows, codes, bits)
                    shipped = functools.partial(planar_pack_rows, codes, bits)
                else:
                    legacy = functools.partial(_legacy_pack_cols, codes, bits)
                    shipped = functools.partial(planar_pack_cols, codes, bits)

                parity = torch.equal(legacy(), shipped())
                if device.type == "cuda":
                    peak_before = _gpu_peak_mib(legacy)
                    peak_after = _gpu_peak_mib(shipped)
                    result = ab(
                        legacy,
                        shipped,
                        rounds=args.rounds,
                        iters=args.iters,
                        warmup=args.warmup,
                    )
                else:
                    peak_before = _cpu_peak_mib(legacy, ignore=(codes,))
                    peak_after = _cpu_peak_mib(shipped, ignore=(codes,))
                    result = ab(
                        legacy,
                        shipped,
                        rounds=args.rounds,
                        iters=args.iters,
                        warmup=args.warmup,
                        warm_gpu_seconds=0,
                        sync=lambda: None,
                    )
                print(
                    f"shape={rows}x{cols} bits={bits} {orientation} "
                    f"peak {peak_before:8.2f}->{peak_after:8.2f} MiB "
                    f"median {result.baseline.median:8.4f}->{result.candidate.median:8.4f} ms "
                    f"ratio {result.speedup:6.2f}x noise {result.noise_floor * 100:5.1f}% "
                    f"{result.verdict()} bitwise={parity}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
