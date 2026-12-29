#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure QQQ Torch fallback weight scratch and latency.

The CPU fallback builds one transient INT8 weight plane per forward.  This
script disables the packed AVX512 kernel so the fallback runs, then reports the
peak live bytes of the weight plane (or of the whole fallback forward) and the
median latency. The ``fallback`` mode forces the portable GEMM on CPU, CUDA or
ROCm. Add ``--chunked-fallback`` to measure the bounded scratch path.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.nn_modules.qlinear.qqq as qqq_module
from gptqmodel.backend import KernelConfig
from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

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


def _build(args) -> QQQTorchLinear:
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    torch.manual_seed(1)
    linear = torch.nn.Linear(
        args.in_features, args.out_features, bias=False, dtype=dtype
    )
    with torch.no_grad():
        linear.weight.normal_(0, 0.05)
    module = QQQTorchLinear(
        bits=4,
        group_size=args.group_size,
        sym=True,
        desc_act=False,
        in_features=args.in_features,
        out_features=args.out_features,
        bias=False,
        register_buffers=False,
        kernel=KernelConfig(qqq_chunked_fallback=args.chunked_fallback),
    )
    if module.group_size == module.in_features:
        scales = torch.rand(module.out_features, 1, dtype=torch.float16) * 0.02 + 0.005
        module.pack(linear, scales)
    else:
        groups = module.in_features // module.group_size
        scales = torch.rand(module.out_features, groups, dtype=torch.float16) * 0.02 + 0.005
        s_extra = torch.rand(module.out_features, dtype=torch.float32) * 0.002 + 0.001
        module.pack(linear, scales, s_extra)
    module.post_init()
    return module.to(device=args.device).eval()


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _measure(args):
    module = _build(args)
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    x = torch.randn(
        args.rows, module.in_features, dtype=dtype, device=args.device
    )
    original_kernel = qqq_module._qqq_cpu_kernel
    original_tuning = qqq_module.tuning_family
    qqq_module._qqq_cpu_kernel = lambda: None
    try:
        if args.mode == "fallback":
            qqq_module.tuning_family = lambda _device: "unsupported_test_family"
            module._int8_matmul = lambda *_args: None
            module._can_use_int8_matmul = lambda _quant_a: False

            def fn():
                return module(x)
        elif args.mode == "weight":
            fn = module._int8_weight_for_forward
        else:
            def fn():
                return module(x)
        with torch.inference_mode():
            for _ in range(2):
                out = fn()
                del out
            _sync(args.device)
            gc.collect()
            probe = _LiveBytesProbe(ignore=(x, module.B, module.s_group, module.s_channel))
            with probe:
                out = fn()
                _sync(args.device)
            del out
            samples = []
            for _ in range(args.iters):
                _sync(args.device)
                started = time.perf_counter()
                out = fn()
                _sync(args.device)
                samples.append((time.perf_counter() - started) * 1000.0)
                del out
    finally:
        qqq_module._qqq_cpu_kernel = original_kernel
        qqq_module.tuning_family = original_tuning
    return probe.peak, samples


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("weight", "forward", "fallback"), default="weight")
    parser.add_argument("--chunked-fallback", action="store_true")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    torch.set_num_threads(args.threads)
    peak_bytes, samples = _measure(args)
    print(
        f"mode={args.mode} group_size={args.group_size} "
        f"chunked_fallback={args.chunked_fallback} "
        f"device={args.device} dtype={args.dtype} "
        f"shape={args.in_features}x{args.out_features} rows={args.rows} "
        f"peak={peak_bytes / MIB:.2f} MiB "
        f"median={statistics.median(samples):.3f} ms "
        f"min={min(samples):.3f} ms max={max(samples):.3f} ms"
    )
