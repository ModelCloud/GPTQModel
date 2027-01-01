#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure MDBF Triton split helper scratch and latency before/after.

The baseline arm keeps the old ``projection.abs().amax()`` max-abs scan; the
candidate arm calls the shipped helper.  Both arms launch the same Triton
kernel in one process with alternating order through ``scripts/bench_ab.py``.

Usage:
    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_mdbf_kernel_scratch.py --rows 1,16,512,2048
"""

from __future__ import annotations

import argparse
import weakref

import torch
import triton
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.mdbf_triton_kernel import (
    _DEFAULT_BLOCK,
    mdbf_triton_split_or_accumulate,
)
from scripts.bench_ab import ab


MIB = 1024 * 1024


class _AllocProbe(TorchDispatchMode):
    """Track peak live and total allocated storage bytes from Torch ops."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self.allocated = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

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
            self.allocated += storage.nbytes()
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _launch(projection, output, signs, row_envelopes, rank_envelopes, *, old):
    total = projection.numel()
    if old:
        max_abs = projection.abs().amax()
    else:
        max_abs = torch.linalg.vector_norm(projection, ord=float("inf"))
    pair = torch.empty((2, *projection.shape), dtype=torch.float16, device=projection.device)
    outputs = 4
    wide_programs = min(triton.cdiv(output.numel(), outputs), 128)
    programs = max(triton.cdiv(total, _DEFAULT_BLOCK), wide_programs)
    from gptqmodel.quantization.mdbf_triton_kernel import _mdbf_split_or_accumulate_kernel

    _mdbf_split_or_accumulate_kernel[(programs,)](
        projection,
        signs,
        row_envelopes,
        rank_envelopes,
        max_abs,
        pair,
        output,
        total,
        output.numel(),
        output.shape[1],
        projection.shape[1],
        wide_programs,
        ENVELOPES=row_envelopes.shape[1],
        SPLIT_BLOCK=_DEFAULT_BLOCK,
        OUTPUTS=outputs,
        RANK_BLOCK=32,
        num_warps=4,
    )
    return pair


def _measure_memory(fn, ignore):
    probe = _AllocProbe(ignore=ignore)
    with probe:
        result = fn()
    torch.cuda.synchronize()
    return result, probe.peak, probe.allocated


def _setup(tokens, columns, rank, envelopes):
    generator = torch.Generator().manual_seed(0)
    projection = torch.randn(tokens, rank, generator=generator, dtype=torch.float32).cuda()
    output = torch.zeros(tokens, columns, dtype=torch.float32, device="cuda")
    signs = torch.randint(
        0,
        256,
        ((columns * rank + 7) // 8,),
        generator=generator,
        dtype=torch.uint8,
    ).cuda()
    row_envelopes = (torch.randn(columns, envelopes, generator=generator) * 0.1).half().cuda()
    rank_envelopes = (torch.randn(rank, envelopes, generator=generator) * 0.1).half().cuda()
    return projection, output, signs, row_envelopes, rank_envelopes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1,16,512,2048")
    parser.add_argument("--columns", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=3016)
    parser.add_argument("--envelopes", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warm-gpu-seconds", type=float, default=1.0)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("this benchmark requires a CUDA or ROCm GPU")

    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}")
    print(
        f"{'M':6} {'baseline_alloc_MiB':18} {'candidate_alloc_MiB':19} "
        f"{'baseline_peak_MiB':18} {'candidate_peak_MiB':19} "
        f"{'baseline_us':12} {'candidate_us':13} {'speedup':8} {'noise':6} verdict"
    )
    for tokens in (int(value) for value in args.rows.split(",")):
        projection, output, signs, row_envelopes, rank_envelopes = _setup(
            tokens, args.columns, args.rank, args.envelopes
        )
        ignore = (projection, output, signs, row_envelopes, rank_envelopes)

        def baseline():
            return _launch(projection, output, signs, row_envelopes, rank_envelopes, old=True)

        def candidate():
            return mdbf_triton_split_or_accumulate(projection, output, signs, row_envelopes, rank_envelopes)

        # Warm the Triton specialization and verify bitwise parity before timing.
        expected = baseline()
        actual = candidate()
        if not torch.equal(expected, actual):
            raise RuntimeError(f"split pair differs at M={tokens}")
        torch.cuda.synchronize()

        _, base_peak, base_alloc = _measure_memory(baseline, ignore)
        _, cand_peak, cand_alloc = _measure_memory(candidate, ignore)
        result = ab(
            baseline,
            candidate,
            rounds=args.rounds,
            iters=args.iters,
            warm_gpu_seconds=args.warm_gpu_seconds,
        )
        print(
            f"{tokens:6} {base_alloc / MIB:18.2f} {cand_alloc / MIB:19.2f} "
            f"{base_peak / MIB:18.2f} {cand_peak / MIB:19.2f} "
            f"{result.baseline.median * 1000:12.1f} "
            f"{result.candidate.median * 1000:13.1f} "
            f"{result.speedup:8.2f} {result.noise_floor * 100:5.1f}% {result.verdict()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
