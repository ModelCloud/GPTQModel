#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Interleaved A/B for the bounded Paro rotation autograd fallback.

The baseline arm calls the previous fallback, ``apply_paro_rotation_reference``,
which keeps a full-plane clone for every Givens stage in the autograd graph.
The candidate arm calls the shipped ``apply_paro_rotation_autograd``, which
routes non-fused cases through the row-tiled ``_ParoRotationFallbackFunction``.
Both arms run in one process with alternating order through ``scripts/bench_ab.py``.

    CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. /root/venv/bin/python \
      scripts/bench_paro_rotation_autograd_scratch.py --device cuda:0 \
      --shapes 2048x4096 --modes grad,xgrad --rounds 6 --iters 4
"""

from __future__ import annotations

import argparse
import hashlib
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

from gptqmodel.quantization.paro import optimization as paro_optimization
from gptqmodel.utils.paro import (
    apply_paro_rotation_autograd,
    apply_paro_rotation_reference,
)


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live storage bytes produced during one call."""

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
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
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


def _cpu_peak(fn, inputs):
    fn()
    with _LiveBytesProbe(ignore=inputs) as probe:
        fn()
    return probe.peak


def _cuda_peak(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    torch.cuda.empty_cache()
    return peak


def _digest(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _parse_shape(text: str):
    rows, hidden = text.lower().split("x")
    return int(rows), int(hidden)


def _rotation_case(rows, hidden, device, dtype, group_size, krot, grad_flags):
    pairs, _ = paro_optimization.build_random_rotation_buffers(
        in_features=hidden,
        group_size=group_size,
        krot=krot,
        pair_ratio=0.5,
        seed=0,
        device=device,
    )
    x = torch.randn(rows, hidden, dtype=dtype, device=device).requires_grad_(grad_flags[0])
    theta = (
        torch.randn(krot, hidden // 2, dtype=dtype, device=device) * 0.1
    ).requires_grad_(grad_flags[1])
    scales = (torch.rand(hidden, dtype=dtype, device=device) + 0.5).requires_grad_(grad_flags[2])
    upstream = torch.randn(rows, hidden, dtype=dtype, device=device)
    return x, pairs, theta, scales, upstream


def _run_rotation(op, x, pairs, theta, scales, upstream, grad_flags, group_size):
    out = op(x, pairs, theta, scales=scales, group_size=group_size)
    active = [
        tensor
        for tensor, flag in ((x, grad_flags[0]), (theta, grad_flags[1]), (scales, grad_flags[2]))
        if flag
    ]
    if active:
        grads = torch.autograd.grad(out, active, grad_outputs=upstream, allow_unused=True)
        del grads
    del out


def _optimize_kwargs(weight, inputs, group_size):
    return {
        "weight": weight,
        "bias": None,
        "inputs": inputs,
        "bits": 4,
        "group_size": group_size,
        "sym": True,
        "krot": 8,
        "pair_ratio": 0.5,
        "train_rows": 8,
        "val_rows": 8,
        "batch_size": 8,
        "rotation_epochs": 1,
        "finetune_epochs": 0,
        "rotation_lr": 0.05,
        "weight_lr": 1e-5,
        "quantizer_lr": 1e-6,
        "seed": 0,
        "stage_cudagraph": False,
        "stage_impl": "fast",
        "pair_impl": "fast",
        "quantizer_impl": "reference",
    }


def _optimize_digest(result):
    return _digest(result.pseudo_weight, result.pack_weight, result.theta, result.channel_scales)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shapes", default="2048x4096")
    parser.add_argument("--modes", default="grad,xgrad,opt")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--krot", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    on_cuda = device.type == "cuda"
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    shapes = [_parse_shape(item) for item in args.shapes.split(",") if item.strip()]

    def peak(fn, inputs):
        if on_cuda:
            return _cuda_peak(fn)
        return _cpu_peak(fn, inputs)

    for rows, hidden in shapes:
        for mode in modes:
            if mode == "opt":
                weight = torch.randn((rows, hidden), device=device, dtype=torch.float32) * 0.02
                inputs = torch.randn((16, hidden), device=device, dtype=torch.float32)
                kwargs = _optimize_kwargs(weight, inputs, args.group_size)
                shipped = paro_optimization.apply_paro_rotation_autograd

                def baseline():
                    paro_optimization.apply_paro_rotation_autograd = apply_paro_rotation_reference
                    try:
                        return paro_optimization.optimize_paro_linear(**kwargs)
                    finally:
                        paro_optimization.apply_paro_rotation_autograd = shipped

                def candidate():
                    paro_optimization.apply_paro_rotation_autograd = shipped
                    return paro_optimization.optimize_paro_linear(**kwargs)

                base_out = baseline()
                cand_out = candidate()
                # optimizer trajectory differs by FP summation order; correctness is pinned by tests
                del base_out, cand_out
                base_peak = peak(baseline, (weight, inputs))
                cand_peak = peak(candidate, (weight, inputs))
                result = ab(baseline, candidate, rounds=args.rounds, iters=args.iters, warmup=args.warmup)
                print(
                    f"optimize rows={rows} hidden={hidden} "
                    f"peak_before={base_peak / MIB:.2f}MiB peak_after={cand_peak / MIB:.2f}MiB "
                    f"before={result.baseline.median:.3f}ms after={result.candidate.median:.3f}ms "
                    f"speedup={result.speedup:.3f}x noise={result.noise_floor * 100:.1f}% "
                    f"verdict={result.verdict()}"
                )
                continue

            grad_flags = (mode == "grad", mode == "grad", mode == "grad") if mode != "xgrad" else (
                True,
                False,
                False,
            )
            x, pairs, theta, scales, upstream = _rotation_case(
                rows, hidden, device, dtype, args.group_size, args.krot, grad_flags
            )
            inputs = (x, pairs, theta, scales, upstream)

            def baseline():
                _run_rotation(
                    apply_paro_rotation_reference,
                    x, pairs, theta, scales, upstream, grad_flags, args.group_size,
                )

            def candidate():
                _run_rotation(
                    apply_paro_rotation_autograd,
                    x, pairs, theta, scales, upstream, grad_flags, args.group_size,
                )

            base_peak = peak(baseline, inputs)
            cand_peak = peak(candidate, inputs)
            result = ab(baseline, candidate, rounds=args.rounds, iters=args.iters, warmup=args.warmup)
            print(
                f"rotation-{mode} rows={rows} hidden={hidden} gs={args.group_size} krot={args.krot} "
                f"peak_before={base_peak / MIB:.2f}MiB peak_after={cand_peak / MIB:.2f}MiB "
                f"before={result.baseline.median:.3f}ms after={result.candidate.median:.3f}ms "
                f"speedup={result.speedup:.3f}x noise={result.noise_floor * 100:.1f}% "
                f"verdict={result.verdict()}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
