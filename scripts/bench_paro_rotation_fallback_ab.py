#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Interleaved A/B for Paro fallback rotation tile scratch and latency.

The baseline arm reproduces the pre-tile-reuse implementation (full-tile clone
and expression planes per Givens stage).  The candidate arm calls the shipped
``apply_paro_rotation`` fallback.  Both arms run in one process with alternating
order via ``scripts/bench_ab.py``; peak memory is the per-call allocator delta
or the CPU live-storage peak, and output digests must match bitwise.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python \
      scripts/bench_paro_rotation_fallback_ab.py --device cuda:0 \
      --rows 1,4,8,16,512,2048,8192 --rounds 8 --iters 15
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

from gptqmodel.utils.paro import (
    _normalize_group_size,
    _paro_rotation_tile_rows,
    _paro_rotation_work_dtype,
    apply_paro_rotation,
    build_identity_rotation_buffers,
)


MIB = 1024 * 1024
_DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def _legacy_tile(x_tile, pairs, theta, scale_tensor, work_dtype, *, group_size, num_groups, half_group):
    if scale_tensor is not None:
        out = x_tile.to(dtype=work_dtype) * scale_tensor
    else:
        out = x_tile.to(dtype=work_dtype).clone()
    rows = x_tile.shape[0]
    out = out.reshape(rows, num_groups, group_size)
    for rotation_index in range(pairs.shape[0]):
        pair_row = pairs[rotation_index].reshape(num_groups, half_group, 2)
        local_i = pair_row[..., 0]
        local_j = pair_row[..., 1]
        valid = (local_i >= 0) & (local_j >= 0) & (local_i < group_size) & (local_j < group_size)
        if x_tile.device.type == "cpu" and not bool(valid.any()):
            continue
        safe_i = torch.where(valid, local_i, torch.zeros_like(local_i))
        safe_j = torch.where(valid, local_j, torch.zeros_like(local_j))
        gather_i = safe_i.view(1, num_groups, half_group).expand(rows, -1, -1)
        gather_j = safe_j.view(1, num_groups, half_group).expand(rows, -1, -1)
        xi = out.gather(2, gather_i)
        xj = out.gather(2, gather_j)
        angles = theta[rotation_index].reshape(num_groups, half_group)
        cos_t = angles.cos().to(dtype=work_dtype).view(1, num_groups, half_group)
        sin_t = angles.sin().to(dtype=work_dtype).view(1, num_groups, half_group)
        valid_mask = valid.view(1, num_groups, half_group)
        next_out = out.clone()
        next_out.scatter_(2, gather_i, torch.where(valid_mask, xi * cos_t + xj * sin_t, xi))
        next_out.scatter_(2, gather_j, torch.where(valid_mask, -xi * sin_t + xj * cos_t, xj))
        out = next_out
    return out.reshape(rows, num_groups * group_size)


def _legacy_rotate(x, pairs, theta, scales=None, group_size=128):
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    hidden = x2d.shape[-1]
    group_size = _normalize_group_size(group_size, hidden)
    num_groups = hidden // group_size
    half_group = group_size // 2
    input_dtype = x2d.dtype
    work_dtype = _paro_rotation_work_dtype(input_dtype)
    if scales is not None:
        scale_tensor = scales.reshape(1, -1).to(device=x2d.device, dtype=work_dtype)
    else:
        scale_tensor = None
    pairs = pairs.to(device=x2d.device, dtype=torch.int64)
    theta = theta.to(device=x2d.device, dtype=torch.float32)
    rows = x2d.shape[0]
    result = torch.empty(x2d.shape, dtype=input_dtype, device=x2d.device)
    tile_rows = _paro_rotation_tile_rows(hidden, work_dtype)
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        tile = _legacy_tile(
            x2d[start:stop],
            pairs,
            theta,
            scale_tensor,
            work_dtype,
            group_size=group_size,
            num_groups=num_groups,
            half_group=half_group,
        )
        result[start:stop] = tile.to(dtype=input_dtype)
    return result.reshape(orig_shape)


def _candidate_rotate(x, pairs, theta, scales=None, group_size=128):
    return apply_paro_rotation(x, pairs, theta, scales=scales, group_size=group_size)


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

    def _live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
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
        self.peak = max(self.peak, self._live_bytes())
        return result


def _digest(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _peak_cuda(fn) -> int:
    for _ in range(2):
        out = fn()
        del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    torch.cuda.synchronize()
    return peak


def _peak_cpu(fn, inputs) -> int:
    for _ in range(2):
        out = fn()
        del out
    with _LiveBytesProbe(ignore=inputs) as probe:
        out = fn()
    del out
    return probe.peak


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="fp16")
    parser.add_argument("--rows", default="1,4,8,16,512,2048,8192")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--krot", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dtype = _DTYPES[args.dtype]
    pairs, theta, scales = build_identity_rotation_buffers(
        in_features=args.hidden,
        group_size=args.group_size,
        krot=args.krot,
        dtype=dtype,
        device=device,
    )
    theta.normal_()
    scales.uniform_(0.5, 1.5)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(
        f"device={device_name} torch={torch.__version__} dtype={args.dtype} "
        f"hidden={args.hidden} group_size={args.group_size} krot={args.krot}"
    )
    print(
        "rows,peak_before_mib,peak_after_mib,scratch_before_mib,scratch_after_mib,"
        "base_ms,candidate_ms,speedup,noise_pct,verdict,digest_match"
    )

    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    warm_seconds = 0.2 if device.type == "cuda" else 0.0
    for rows in (int(item) for item in args.rows.split(",")):
        generator = torch.Generator(device="cpu").manual_seed(29)
        x = torch.randn(rows, args.hidden, generator=generator).to(device=device, dtype=dtype)
        out_bytes = rows * args.hidden * x.element_size()

        def legacy_fn(x=x, pairs=pairs, theta=theta, scales=scales):
            return _legacy_rotate(x, pairs, theta, scales=scales, group_size=args.group_size)

        def candidate_fn(x=x, pairs=pairs, theta=theta, scales=scales):
            return _candidate_rotate(x, pairs, theta, scales=scales, group_size=args.group_size)

        if device.type == "cuda":
            peak_before = _peak_cuda(legacy_fn)
            peak_after = _peak_cuda(candidate_fn)
        else:
            inputs = (x, pairs, theta, scales)
            peak_before = _peak_cpu(legacy_fn, inputs)
            peak_after = _peak_cpu(candidate_fn, inputs)

        baseline_out = legacy_fn()
        candidate_out = candidate_fn()
        same_digest = _digest(baseline_out) == _digest(candidate_out)
        del baseline_out, candidate_out

        result = ab(
            legacy_fn,
            candidate_fn,
            rounds=args.rounds,
            iters=args.iters,
            warmup=3,
            warm_gpu_seconds=warm_seconds,
            sync=sync,
        )
        print(
            f"{rows},{peak_before / MIB:.3f},{peak_after / MIB:.3f},"
            f"{(peak_before - out_bytes) / MIB:.3f},{(peak_after - out_bytes) / MIB:.3f},"
            f"{result.baseline.median:.4f},{result.candidate.median:.4f},"
            f"{result.speedup:.2f},{result.noise_floor * 100:.1f},"
            f"{result.verdict()},{same_digest}",
            flush=True,
        )


if __name__ == "__main__":
    main()
