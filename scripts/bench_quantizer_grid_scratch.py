#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare shrink-grid workspace and latency at the legacy and bounded budgets.

Run on the baseline and candidate checkouts with the same command.  The
baseline arm asks for the previous device-derived default explicitly (256 MiB
on GPU, 16 MiB on CPU); the candidate arm uses the checkout's default (32 MiB
on GPU, 16 MiB on CPU after this change).  Both arms run in one process with
the alternating A/B protocol
from ``scripts/bench_ab.py``, and their selected scale/zero grids are compared
bitwise.  CPU peaks use a ``TorchDispatchMode`` live-storage probe that ignores
the resident input; CUDA peaks use synchronized ``max_memory_allocated`` deltas.

Example on an idle GPU::

    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_quantizer_grid_scratch.py --device cuda --iters 3
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import sys
import weakref
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.config import MSEConfig, QuantizeConfig
from gptqmodel.quantization.quantizer import FitLimits, Quantizer
from scripts.bench_ab import ab, format_result


MIB = 1024 * 1024


def _legacy_budget(device: torch.device) -> int:
    """The previous device-derived default: 16 MiB CPU, 256 MiB GPU."""
    return (16 if device.type == "cpu" else 256) << 20


class _LiveBytesProbe(TorchDispatchMode):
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
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _live_peak_mib(fn, ignore):
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = fn()
    peak = probe.peak
    del result
    gc.collect()
    return peak / MIB


def _cuda_peak_mib(fn, device):
    fn()
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - before
    del result
    gc.collect()
    torch.cuda.empty_cache()
    return peak / MIB


def _make_quantizer(bits, sym, group_size, budget):
    qcfg = QuantizeConfig(
        bits=bits,
        group_size=group_size,
        sym=sym,
        mse=MSEConfig(norm=2.0, grid_budget=budget),
    )
    quantizer = Quantizer(qcfg)
    quantizer.configure(perchannel=True, grid=100, maxshrink=0.8)
    return quantizer


def _digest(grid):
    parts = []
    for name, value in (
        ("scale", grid.scale),
        ("zero", grid.zero),
        ("lo", grid.code_lo),
        ("hi", grid.code_hi),
    ):
        if value is None:
            parts.append(f"{name}:none")
        else:
            raw = (
                value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
                .numpy().tobytes()
            )
            parts.append(f"{name}:{len(raw)}:{hashlib.sha256(raw).hexdigest()}")
    return "|".join(parts)


def _cases(device):
    cuda = device.type == "cuda"
    return [
        (
            "group4",
            (8192 if cuda else 4096, 128),
            (4, True, 128),
            False,
        ),
        (
            "group2asym",
            (11008 if cuda else 4096, 128),
            (2, False, 128),
            False,
        ),
        (
            "group8",
            (8192 if cuda else 4096, 128),
            (8, True, 128),
            False,
        ),
        (
            "full4",
            (4096 if cuda else 2048, 4096 if cuda else 2048),
            (4, True, -1),
            False,
        ),
        (
            "strided4",
            (8192 if cuda else 4096, 128),
            (4, True, 128),
            True,
        ),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA device requested but unavailable")
    limits = FitLimits.for_module(torch.nn.Linear(1, 1, bias=False).to(device))

    for name, (rows, columns), (bits, sym, group_size), strided in _cases(device):
        torch.manual_seed(23)
        if strided:
            backing = torch.randn(columns * 2, rows, device=device, dtype=torch.float32)
            x = backing.t()[:, :columns]
        else:
            x = torch.randn(rows, columns, device=device, dtype=torch.float32)

        baseline_q = _make_quantizer(bits, sym, group_size, _legacy_budget(device))
        candidate_q = _make_quantizer(bits, sym, group_size, None)

        def run_baseline(quantizer=baseline_q, weight=x):
            return quantizer.fit_weight(weight, limits)

        def run_candidate(quantizer=candidate_q, weight=x):
            return quantizer.fit_weight(weight, limits)

        # Bitwise parity of the selected grid between the legacy and default budgets.
        base_grid = run_baseline()
        cand_grid = run_candidate()
        if _digest(base_grid) != _digest(cand_grid):
            raise AssertionError(f"{name}: selected grid differs between budgets")

        if device.type == "cuda":
            peak_base = _cuda_peak_mib(run_baseline, device)
            peak_cand = _cuda_peak_mib(run_candidate, device)
        else:
            peak_base = _live_peak_mib(run_baseline, [x])
            peak_cand = _live_peak_mib(run_candidate, [x])

        result = ab(
            run_baseline,
            run_candidate,
            rounds=args.rounds,
            iters=args.iters,
            warmup=1,
            warm_gpu_seconds=0.5 if device.type == "cuda" else 0.0,
            warm_gpu_device=device if device.type == "cuda" else None,
            sync=(lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else None,
        )
        print(
            f"case={name} device={device.type} shape={rows}x{columns} "
            f"bits={bits} sym={sym} gs={group_size} "
            f"peak_before={peak_base:.2f}MiB peak_after={peak_cand:.2f}MiB "
            f"{format_result('latency', result)}",
            flush=True,
        )
        del x
        if strided:
            del backing
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
