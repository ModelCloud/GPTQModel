#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure SINQ NF4/NF3 packing peak memory and latency.

The packer runs on CPU even when the source weight is device-resident.  Peak is
the live storage bytes produced by Torch ops during one ``SinqLinear.pack``
call, excluding prepared inputs; latency is the median wall time.  Run the
script against the base and branch trees to reproduce the before/after table in
``docs/kernel-scratch-lifecycle.md``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import weakref

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.sinq import SinqLinear


MIB = 1024 * 1024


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--codebook", default="nf4", choices=("nf4", "nf3"))
    parser.add_argument("--explicit", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    bits = 4 if args.codebook == "nf4" else 3
    in_features = args.in_features
    out_features = args.out_features
    group_size = args.group_size
    groups = (in_features + group_size - 1) // group_size
    weight = torch.randn(out_features, in_features, dtype=torch.float32) * 0.05
    scales = torch.rand(out_features, groups, dtype=torch.float32) * 0.01 + 0.001
    zeros = torch.randn(out_features, groups, dtype=torch.float32) * 0.1
    g_idx = (torch.arange(in_features, dtype=torch.int32) // group_size)
    sinq_scale = torch.rand(in_features, dtype=torch.float32) * 0.5 + 0.5
    codes = (
        torch.randint(0, 1 << bits, (out_features, in_features), dtype=torch.uint8)
        if args.explicit
        else None
    )
    source = nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        source.weight.copy_(weight)

    def make_module():
        return SinqLinear(
            bits=bits,
            group_size=group_size,
            desc_act=False,
            sym=False,
            in_features=in_features,
            out_features=out_features,
            bias=False,
            register_buffers=False,
            dtype=torch.bfloat16,
            compile=False,
            codebook=args.codebook,
        )

    def pack_once(module):
        module.pack(
            source,
            scales,
            zeros,
            g_idx,
            s_extra=sinq_scale,
            codes=codes,
        )

    # Warm up Torch and allocator before timing.
    pack_once(make_module())

    times_ms = []
    peaks = []
    ignored = [source.weight, scales, zeros, g_idx, sinq_scale]
    if codes is not None:
        ignored.append(codes)
    for _ in range(args.repeats):
        module = make_module()
        probe = _LiveBytesProbe(ignore=ignored)
        with torch.no_grad(), probe:
            start = time.perf_counter()
            pack_once(module)
            times_ms.append((time.perf_counter() - start) * 1e3)
        peaks.append(probe.peak)
        del module

    print(
        json.dumps(
            {
                "peak_mib": statistics.median(peaks) / MIB,
                "median_ms": statistics.median(times_ms),
                "peaks_mib": [p / MIB for p in peaks],
                "times_ms": times_ms,
            }
        )
    )


if __name__ == "__main__":
    main()
