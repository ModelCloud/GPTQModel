#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure SINQ tiled-forward peak scratch and latency.

The script builds one deterministic SINQ layer, warms up the selected tiled
path, then reports the ``torch.cuda.max_memory_allocated`` delta (or the CPU
``TorchDispatchMode`` live-storage peak) and the median wall time.  Run it on
two commits to reproduce the before/after table in
``docs/kernel-scratch-lifecycle.md``.
"""

from __future__ import annotations

import argparse
import statistics
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.sinq import SinqLinear


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops."""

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
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def build_module(args, device: torch.device) -> SinqLinear:
    torch.manual_seed(1234)
    bits = 4
    pack_factor = 32 // bits
    module = SinqLinear(
        bits=bits,
        group_size=args.group_size,
        desc_act=False,
        sym=False,
        in_features=args.in_features,
        out_features=args.out_features,
        bias=args.bias,
        register_buffers=False,
        dtype=args.dtype,
        compile=False,
        codebook=args.codebook,
        tiling_mode=args.tiling_mode,
    ).to(device)
    groups = (args.in_features + args.group_size - 1) // args.group_size
    rows = (args.out_features + args.group_size - 1) // args.group_size
    module.qweight = torch.randint(
        0,
        2**31 - 1,
        ((args.in_features // 32) * bits, args.out_features),
        dtype=torch.int32,
        device=device,
    )
    module.scales = (
        torch.rand(groups, args.out_features, dtype=torch.float32, device=device)
        * 0.01
        + 0.001
    ).to(torch.float16)
    module.qzeros = torch.randint(
        0,
        2**31 - 1,
        (groups, args.out_features // pack_factor),
        dtype=torch.int32,
        device=device,
    )
    module.g_idx = (
        torch.arange(args.in_features, device=device) // args.group_size
    ).to(torch.int32)
    if args.tiling_mode == "2d":
        module.sinq_scale = (
            torch.rand(rows, args.in_features, dtype=torch.float32, device=device)
            * 0.5
            + 0.5
        )
    else:
        module.sinq_scale = (
            torch.rand(args.in_features, dtype=torch.float32, device=device) * 0.5
            + 0.5
        )
    if args.codebook != "uniform":
        module.sinq_zero = torch.randn(
            groups, args.out_features, dtype=torch.float32, device=device
        )
    module.bias = (
        torch.randn(args.out_features, dtype=torch.float32, device=device)
        if args.bias
        else None
    )
    module.adapter = None
    module.qzero_format(format=2)
    module.post_init()
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codebook", default="uniform", choices=("uniform", "nf4"))
    parser.add_argument("--tiling-mode", default="2d", choices=("1d", "2d"))
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    args.dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    device = torch.device(args.device)
    module = build_module(args, device)
    x = torch.randn(args.rows, args.in_features, dtype=args.dtype, device=device)

    def run():
        with torch.no_grad():
            return module(x)

    for _ in range(3):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        run()
        torch.cuda.synchronize()
        peak_mib = (torch.cuda.max_memory_allocated() - base) / MIB
    else:
        probe = _LiveBytesProbe(ignore=(x,))
        with probe:
            run()
        peak_mib = probe.peak / MIB

    times = []
    for _ in range(args.repeats):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            run()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        else:
            import time

            start = time.perf_counter()
            run()
            times.append((time.perf_counter() - start) * 1000.0)
    print(
        f"codebook={args.codebook} tiling={args.tiling_mode} rows={args.rows} "
        f"in={args.in_features} out={args.out_features} "
        f"peak_mib={peak_mib:.2f} median_ms={statistics.median(times):.3f}"
    )


if __name__ == "__main__":
    main()
