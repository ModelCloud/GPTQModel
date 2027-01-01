#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ packing and repacking scratch and latency.

The baseline arm reproduces the previous ``_pack_contiguous``, ``pack_exllama``
and ``unpack_reorder_pack`` implementations.  The candidate arm calls the
installed helpers.  Both arms run in one process; latency alternates through
``scripts/bench_ab.py`` and peak memory uses ``torch.cuda.max_memory_allocated``
on CUDA or the live-storage peak of a ``TorchDispatchMode`` probe on CPU.

Usage:
    PYTHONPATH=. /root/venv/bin/python scripts/bench_awq_packing_memory.py \
        --device cpu --size 4096 --threads 8
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_awq_packing_memory.py --device cuda:0 --size 4096
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.awq.utils.packing_utils import (
    pack_exllama,
    unpack_reorder_pack,
)
from gptqmodel_torch.awq import _derive_awq_shifts, _pack_contiguous, _unpack_columnwise


def _base_pack_contiguous(values: torch.Tensor, bits: int) -> torch.Tensor:
    """The pre-change full-field packing path from origin/main."""
    count = values.shape[-1]
    blocks = math.ceil(count / 32)
    leading = values.shape[:-1]
    words = torch.empty((*leading, blocks, bits), dtype=torch.int32, device=values.device)
    if count == 0:
        return torch.empty((*leading, 0), dtype=torch.int32, device=values.device)
    full_blocks, remainder = divmod(count, 32)
    s_last = values.stride(-1)
    full_codes = (
        torch.as_strided(
            values,
            (*leading, full_blocks, 32),
            (*values.stride()[:-1], 32 * s_last, s_last),
            values.storage_offset(),
        )
        if full_blocks
        else None
    )
    tail_codes = None
    if remainder:
        tail_codes = torch.zeros((*leading, 32), dtype=torch.int32, device=values.device)
        tail_codes[..., :remainder] = values[..., full_blocks * 32 :]
    mask = (1 << bits) - 1
    for word in range(bits):
        bit_start = word * 32
        first_code = bit_start // bits
        last_code = math.ceil((bit_start + 32) / bits)
        shifts = torch.arange(first_code, last_code, dtype=torch.int32, device=values.device)
        shifts.mul_(bits).sub_(bit_start)
        left = shifts.clamp_min(0)
        right = (-shifts).clamp_min(0)
        word_out = words[..., word]
        if full_codes is not None:
            fields = full_codes[..., first_code:last_code].to(dtype=torch.int32, copy=True)
            fields.bitwise_and_(mask)
            fields.bitwise_left_shift_(left)
            fields.bitwise_right_shift_(right)
            torch.sum(fields, dim=-1, dtype=torch.int32, out=word_out[..., :full_blocks])
            del fields
        if tail_codes is not None:
            fields = tail_codes[..., first_code:last_code].clone()
            fields.bitwise_and_(mask)
            fields.bitwise_left_shift_(left)
            fields.bitwise_right_shift_(right)
            torch.sum(fields, dim=-1, dtype=torch.int32, out=word_out[..., full_blocks])
            del fields
    return words.flatten(-2)[..., : math.ceil(count * bits / 32)].contiguous()


def _base_pack_exllama(iweights: torch.Tensor, izeros: torch.Tensor, bits: int):
    """The pre-change ExLlama packer from origin/main."""
    if bits == 4:
        iweights = iweights.view(iweights.shape[0] // 8, 8, -1)
        qweight = torch.zeros(
            (iweights.shape[0], iweights.shape[2]), dtype=torch.int32, device=iweights.device
        )
        for lane in range(8):
            shifted = iweights[:, lane, :].to(dtype=torch.int32, copy=True)
            shifted.bitwise_left_shift_(lane * bits)
            qweight.add_(shifted)
            del shifted
        izeros = izeros.view(-1, izeros.shape[1] // 8, 8)
        qzeros = torch.zeros(
            (izeros.shape[0], izeros.shape[1]), dtype=torch.int32, device=izeros.device
        )
        for lane in range(8):
            shifted = izeros[:, :, lane].to(dtype=torch.int32, copy=True)
            shifted.bitwise_left_shift_(lane * bits)
            qzeros.add_(shifted)
            del shifted
        return qweight, qzeros
    return (
        _base_pack_contiguous(iweights.T, bits).T.contiguous(),
        _base_pack_contiguous(izeros, bits),
    )


def _base_unpack_reorder_pack(qweight, qzeros, bits):
    """The pre-change unpack/reorder/repack path from origin/main."""
    shifts = _derive_awq_shifts(qweight.device, bits) if bits == 4 else None
    iweight = _unpack_columnwise(qweight, bits, dtype=torch.int32, shifts=shifts)
    izeros = (
        _unpack_columnwise(qzeros, bits, dtype=torch.int32, shifts=shifts)
        if qzeros is not None
        else qzeros
    )
    return _base_pack_exllama(iweight, izeros, bits)


class _AllocationProbe(TorchDispatchMode):
    """Track the peak live bytes of storages allocated after the inputs."""

    def __init__(self, inputs=()):
        super().__init__()
        self._existing = {
            tensor.untyped_storage().data_ptr()
            for tensor in inputs
            if isinstance(tensor, torch.Tensor)
        }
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


def _make_module(device):
    module = AwqTorchLinear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=4096,
        out_features=4096,
        bias=True,
        dtype=torch.float16,
        register_buffers=True,
    ).to(device=device)
    generator = torch.Generator(device=device).manual_seed(17)
    module.qweight.copy_(
        torch.randint(
            -(2**31),
            2**31 - 1,
            module.qweight.shape,
            dtype=torch.int32,
            device=device,
            generator=generator,
        )
    )
    module.qzeros.zero_()
    module.scales.copy_(
        torch.rand(module.scales.shape, dtype=torch.float16, device=device, generator=generator) * 0.05
        + 0.01
    )
    module.bias.copy_(
        torch.randn(module.bias.shape, dtype=torch.float16, device=device, generator=generator) * 0.05
    )
    module.post_init()
    module.eval()
    return module


def _benchmark_cases(size, device):
    torch.manual_seed(20261231)
    group = 128 if size % 128 == 0 else size
    codes_u8 = torch.randint(0, 256, (size, size), dtype=torch.uint8, device=device).T
    cases = []
    for bits in (2, 4):
        cases.append(
            (
                f"_pack_contiguous {bits}-bit uint8",
                (codes_u8,),
                lambda bits=bits: _base_pack_contiguous(codes_u8, bits),
                lambda bits=bits: _pack_contiguous(codes_u8, bits),
            )
        )
    for bits in (2, 4, 8):
        codes = torch.randint(0, 1 << bits, (size, size), dtype=torch.int32, device=device)
        zeros = torch.randint(
            0, 1 << bits, (max(1, size // group), size), dtype=torch.int32, device=device
        )
        cases.append(
            (
                f"pack_exllama {bits}-bit int32",
                (codes, zeros),
                lambda codes=codes, zeros=zeros, bits=bits: _base_pack_exllama(codes, zeros, bits),
                lambda codes=codes, zeros=zeros, bits=bits: pack_exllama(codes, zeros, bits),
            )
        )
    for bits in range(2, 9):
        words = math.ceil(size * bits / 32)
        qweight = torch.randint(
            -(2**31), 2**31 - 1, (size, words), dtype=torch.int32, device=device
        )
        qzeros = torch.randint(
            -(2**31), 2**31 - 1, (max(1, size // group), words), dtype=torch.int32, device=device
        )
        cases.append(
            (
                f"unpack_reorder_pack {bits}-bit",
                (qweight, qzeros),
                lambda qweight=qweight, qzeros=qzeros, bits=bits: _base_unpack_reorder_pack(qweight, qzeros, bits),
                lambda qweight=qweight, qzeros=qzeros, bits=bits: unpack_reorder_pack(qweight, qzeros, bits),
            )
        )
    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--skip-helpers", action="store_true")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--infer-rows", default="1,8,512,2048")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
    load = tuple(round(value, 2) for value in os.getloadavg()) if hasattr(os, "getloadavg") else ()
    print(
        f"# device={device} size={args.size} torch={torch.__version__} "
        f"cuda={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'n/a'} "
        f"loadavg={load}"
    )

    if not args.skip_helpers:
        print(f"{'operation':34s} {'peak before':>11s} {'peak after':>10s}  latency")
        for name, inputs, base_fn, cand_fn in _benchmark_cases(args.size, device):
            before = _peak_bytes(device, inputs, base_fn)
            after = _peak_bytes(device, inputs, cand_fn)
            result = ab(
                base_fn,
                cand_fn,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=1.5 if device.type == "cuda" else 0.0,
                sync=lambda: _sync(device),
            )
            print(
                f"{name:34s} {before / 1048576:8.2f} MiB {after / 1048576:7.2f} MiB  "
                f"{format_result('latency', result)}"
            )
            del inputs

    if args.skip_infer or device.type != "cuda":
        return 0

    module = _make_module(device)
    for rows in (int(item) for item in args.infer_rows.split(",") if item):
        x = torch.randn(rows, 4096, dtype=torch.float16, device=device)

        def forward(x=x, module=module):
            return module(x)

        result = ab(
            forward,
            forward,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=1.5,
            sync=lambda: _sync(device),
        )
        print(
            f"AwqTorchLinear forward 4096x4096 rows={rows}: "
            f"median={result.baseline.median:.3f} ms noise={result.noise_floor * 100:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
