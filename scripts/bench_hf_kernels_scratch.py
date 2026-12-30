#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure hf_kernels scratch peak memory, latency and output digests.

Run the same command on the baseline and candidate trees to reproduce the
before/after table in ``docs/kernel-scratch-lifecycle.md``.  On CUDA the peak is
``torch.cuda.max_memory_allocated`` above the caller's inputs; on CPU it is the
peak live storage of tensors produced by Torch ops during the call.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.hf_kernels.mamba_ssm as mamba_ssm
from gptqmodel.hf_kernels import causal_conv1d
from gptqmodel.hf_kernels.mamba_ssm.ops.selective_scan_interface import selective_scan_ref
from gptqmodel.hf_kernels.mamba_ssm.ops.triton.ssd_combined import rmsnorm_fn


MIB = 1024 * 1024
_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensor storages produced by Torch ops."""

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

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _digest(value) -> str:
    items = value if isinstance(value, tuple) else (value,)
    h = hashlib.sha256()
    for tensor in items:
        if tensor is None:
            continue
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:12]


def _measure(args, inputs, fn):
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        for _ in range(2):
            fn()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = fn()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        digest = _digest(result)
        del result
        torch.cuda.empty_cache()

        samples = []
        for _ in range(args.iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
            del result
        return peak, statistics.median(samples), digest

    gc.collect()
    probe = _LiveBytesProbe(ignore=inputs)
    with torch.no_grad(), probe:
        result = fn()
    peak = probe.peak
    digest = _digest(result)
    del result

    samples = []
    for _ in range(args.iters):
        start = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - start) * 1000.0)
        del result
    return peak, statistics.median(samples), digest


def _seq_idx_case(device, dtype, length):
    batch, dim, width = 1, 2048, 4
    x = torch.randn(batch, dim, length, device=device, dtype=dtype)
    weight = torch.randn(dim, width, device=device, dtype=dtype)
    bias = torch.randn(dim, device=device, dtype=dtype)
    seq_idx = torch.randint(0, 8, (batch, length), device=device, dtype=torch.int32)
    return (x, weight, bias, seq_idx), lambda: causal_conv1d.causal_conv1d_fn(
        x, weight, bias, seq_idx=seq_idx, activation="silu"
    )


def _conv_update_case(device, dtype):
    batch, dim, state_len, seqlen = 16, 2048, 8, 1
    state = torch.randn(batch, dim, state_len, device=device, dtype=dtype)
    x = torch.randn(batch, dim, seqlen, device=device, dtype=dtype)
    weight = torch.randn(dim, 4, device=device, dtype=dtype)
    bias = torch.randn(dim, device=device, dtype=dtype)
    cache_seqlens = torch.randint(0, state_len, (batch,), device=device, dtype=torch.int32)
    state_indices = torch.arange(batch, device=device, dtype=torch.int32).flip(0)
    return (state, x, weight, bias, cache_seqlens, state_indices), lambda: causal_conv1d.causal_conv1d_update(
        x, state, weight, bias, cache_seqlens=cache_seqlens, conv_state_indices=state_indices
    )


def _scan_case(device, dtype, length):
    batch, dim, dstate = 1, 2048, 16
    u = torch.randn(batch, dim, length, device=device, dtype=dtype) * 0.05
    delta = torch.randn(batch, dim, length, device=device, dtype=dtype) * 0.05
    A = torch.randn(dim, dstate, device=device, dtype=torch.float32) * 0.05
    B = torch.randn(batch, dstate, length, device=device, dtype=torch.float32) * 0.05
    C = torch.randn(batch, dstate, length, device=device, dtype=torch.float32) * 0.05
    D = torch.randn(dim, device=device, dtype=torch.float32) * 0.5
    z = torch.randn(batch, dim, length, device=device, dtype=dtype) * 0.05
    return (u, delta, A, B, C, D, z), lambda: selective_scan_ref(u, delta, A, B, C, D=D, z=z)


def _chunk_scan_case(device, dtype, length):
    batch, nheads, headdim, dstate = 1, 64, 64, 16
    x = torch.randn(batch, length, nheads, headdim, device=device, dtype=dtype) * 0.05
    dt = torch.randn(batch, length, nheads, device=device, dtype=dtype) * 0.05
    A = torch.randn(nheads, headdim, dstate, device=device, dtype=torch.float32) * 0.05
    B = torch.randn(batch, length, 2, dstate, device=device, dtype=torch.float32) * 0.05
    C = torch.randn(batch, length, 2, dstate, device=device, dtype=torch.float32) * 0.05
    D = torch.randn(nheads, headdim, device=device, dtype=torch.float32) * 0.5
    z = torch.randn(batch, length, nheads, headdim, device=device, dtype=dtype) * 0.05
    inputs = (x, dt, A, B, C, D, z)

    def fn():
        return mamba_ssm.mamba_chunk_scan_combined(
            x, dt, A, B, C, 64, D=D, z=z, dt_softplus=True
        )

    return inputs, fn


def _state_update_case(device, dtype, batch):
    nheads, headdim, dstate = 64, 64, 16
    state = torch.randn(batch, nheads, headdim, dstate, device=device, dtype=torch.float32)
    x = torch.randn(batch, nheads, headdim, device=device, dtype=dtype)
    dt = torch.randn(batch, nheads, headdim, device=device, dtype=dtype) * 0.05
    A = torch.randn(nheads, headdim, dstate, device=device, dtype=torch.float32) * 0.05
    B = torch.randn(batch, 4, dstate, device=device, dtype=dtype) * 0.05
    C = torch.randn(batch, 4, dstate, device=device, dtype=dtype) * 0.05

    D = torch.randn(nheads, headdim, device=device, dtype=dtype)
    z = torch.randn(batch, nheads, headdim, device=device, dtype=dtype)
    inputs = (state, x, dt, A, B, C, D, z)

    def fn():
        return mamba_ssm.selective_state_update(
            state, x, dt, A, B, C, D=D, z=z, dt_softplus=True
        )

    return inputs, fn


def _rmsnorm_case(device, dtype, length):
    dim = 2048
    x = torch.randn(1, length, dim, device=device, dtype=dtype)
    z = torch.randn(1, length, dim, device=device, dtype=dtype)
    weight = torch.randn(dim, device=device, dtype=dtype)
    bias = torch.randn(dim, device=device, dtype=dtype)
    inputs = (x, z, weight, bias)

    def fn():
        return rmsnorm_fn(x, weight, bias, z=z, eps=1e-5)

    return inputs, fn


def _cases(args):
    device = torch.device(args.device)
    dtype = _DTYPES[args.dtype]
    length = args.length
    return [
        ("seq_idx_64", *_seq_idx_case(device, dtype, min(64, length))),
        ("seq_idx", *_seq_idx_case(device, dtype, length)),
        ("conv_update", *_conv_update_case(device, dtype)),
        ("scan_1", *_scan_case(device, dtype, 1)),
        ("scan_16", *_scan_case(device, dtype, min(16, length))),
        ("scan", *_scan_case(device, dtype, length)),
        ("chunk_1", *_chunk_scan_case(device, dtype, 1)),
        ("chunk", *_chunk_scan_case(device, dtype, length)),
        ("state_update_1", *_state_update_case(device, dtype, 1)),
        ("state_update_16", *_state_update_case(device, dtype, 16)),
        ("rmsnorm", *_rmsnorm_case(device, dtype, length)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="fp32", choices=sorted(_DTYPES))
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    print(f"device={args.device} dtype={args.dtype} length={args.length} iters={args.iters}")
    print(f"{'case':16} {'peak_MiB':10} {'median_ms':10} {'digest':12}")
    for name, inputs, fn in _cases(args):
        peak, median_ms, digest = _measure(args, inputs, fn)
        print(f"{name:16} {peak / MIB:10.2f} {median_ms:10.3f} {digest:12}")


if __name__ == "__main__":
    main()
