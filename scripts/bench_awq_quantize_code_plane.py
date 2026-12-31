#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure the AWQ code-plane dtype change: peak scratch, latency and forward.

The baseline arm reproduces the previous full-width float code plane through
``_quantize_affine_groups`` without ``codes_dtype``; the candidate arm calls the
installed ``quantize_awq_weight``. Both arms run in one process and alternate
order through ``scripts/bench_ab.py``. Peak memory is
``torch.cuda.max_memory_allocated`` on CUDA and live storage bytes from a
``TorchDispatchMode`` probe on CPU. Forward latency of ``AwqTorchLinear`` is
reported for small-M decode and large-M prefill shapes so inference parity can
be compared across the base and candidate trees.

Usage:
    PYTHONPATH=. /root/venv/bin/python scripts/bench_awq_quantize_code_plane.py --device cpu --size 2048
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_awq_quantize_code_plane.py --device cuda:0 --size 4096
"""

from __future__ import annotations

import argparse
import os
import sys
import weakref
from functools import partial
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel_torch.awq import pack_awq
from gptqmodel_torch.awq_quantize import (
    _quantize_affine_groups,
    quantize_awq_weight,
)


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


def _baseline_quantize(weight, *, bits, group_size):
    """The pre-change full-width float code plane path."""

    out_features, in_features = weight.shape
    if bits == 4 and out_features % 8:
        raise ValueError("INT4 requires out_features divisible by 8")
    group = in_features if group_size == -1 else group_size
    groups = weight.reshape(-1, group)
    minimum, maximum = groups.aminmax(dim=1, keepdim=True)
    codes, scales, zeros = _quantize_affine_groups(
        groups, bits, minimum=minimum, maximum=maximum
    )
    code_min, code_max = codes.aminmax(dim=1, keepdim=True)
    finite = minimum.isfinite() & maximum.isfinite()
    finite &= ((code_min - zeros) * scales).isfinite() & ((code_max - zeros) * scales).isfinite()
    if not finite.all():
        raise ValueError("Weights and their decoded grid values must be finite")
    del minimum, maximum, code_min, code_max, finite
    qweight, qzeros = pack_awq(
        codes.reshape_as(weight).T,
        zeros.reshape(out_features, -1).T.to(torch.int32),
        bits,
    )
    return {
        "qweight": qweight.contiguous(),
        "qzeros": qzeros.contiguous(),
        "scales": scales.reshape(out_features, -1).T.contiguous(),
    }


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
        torch.rand(module.scales.shape, dtype=torch.float16, device=device, generator=generator) * 0.05 + 0.01
    )
    module.bias.copy_(torch.randn(module.bias.shape, dtype=torch.float16, device=device, generator=generator) * 0.05)
    module.post_init()
    module.eval()
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--infer-rows", default="1,512,2048")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
    torch.manual_seed(20261231)
    load = tuple(round(value, 2) for value in os.getloadavg()) if hasattr(os, "getloadavg") else ()
    print(
        f"# device={device} size={args.size} torch={torch.__version__} "
        f"cuda={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'n/a'} "
        f"loadavg={load}"
    )

    for bits in (4, 8):
        weight = torch.randn(args.size, args.size, dtype=torch.float16, device=device)
        base_fn = partial(_baseline_quantize, weight, bits=bits, group_size=128)
        cand_fn = partial(quantize_awq_weight, weight, bits=bits, group_size=128)
        base_peak = _peak_bytes(device, (weight,), base_fn)
        cand_peak = _peak_bytes(device, (weight,), cand_fn)
        result = ab(
            base_fn,
            cand_fn,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=0.2 if device.type == "cuda" else 0.0,
            sync=lambda: _sync(device),
        )
        print(
            f"quantize_awq_weight bits={bits} size={args.size}: "
            f"peak before={base_peak / 1048576:.2f} MiB after={cand_peak / 1048576:.2f} MiB | "
            f"{format_result('latency', result)}"
        )
        del weight

    if args.skip_infer or device.type != "cuda":
        return 0

    module = _make_module(device)
    for rows in (int(item) for item in args.infer_rows.split(",") if item):
        x = torch.randn(rows, 4096, dtype=torch.float16, device=device)
        def forward(module=module, x=x):
            return module(x)
        result = ab(
            forward,
            forward,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=0.2,
            sync=lambda: _sync(device),
        )
        print(
            f"AwqTorchLinear forward 4096x4096 rows={rows}: "
            f"median={result.baseline.median:.3f} ms noise={result.noise_floor * 100:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
