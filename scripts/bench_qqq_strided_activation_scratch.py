#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare QQQ strided activation scratch and latency before and after tiling.

The baseline arms reproduce the pre-change implementation in the same process:
the native and portable quantizers materialize ``x.contiguous()`` for a
higher-rank strided view, and the portable module flattens the input before
quantizing it.  The candidate arms read the strided storage directly.  Peak
CUDA memory is ``torch.cuda.max_memory_allocated`` above the caller's input;
CPU peak is live tensor storage from a ``TorchDispatchMode`` probe.  Latency
uses the alternating protocol in ``scripts/bench_ab.py``.

Usage:
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_qqq_strided_activation_scratch.py
"""

from __future__ import annotations

import argparse
import sys
import weakref
from pathlib import Path

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules.qlinear import qqq_cuda
from gptqmodel.nn_modules.qlinear._adapter_output import finish_adapter
from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear
from gptqmodel.quantization.qqq_activation import qqq_activation_quantize
from gptqmodel_torch.forward_dtype_lock import _lock_forward_dtype


MIB = 1024 * 1024
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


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
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _gpu_peak(fn):
    with torch.inference_mode():
        fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del out
    return peak / MIB


def _cpu_peak(fn, x):
    probe = _LiveBytesProbe(ignore=(x,))
    with probe, torch.inference_mode():
        out = fn()
    del out
    return probe.peak / MIB


def _noncontiguous_activation(rows: int, width: int, dtype: torch.dtype, device: torch.device):
    if rows == 1:
        # A padded 3-D view with one row exercises the higher-rank path.
        base = torch.randn(1, 1, width + 8, dtype=dtype, device=device)
        return base[:, :, :width]
    base = torch.randn(rows // 2, 2, width, dtype=dtype, device=device)
    return base.permute(1, 0, 2)


def _build_module(in_features: int, out_features: int, dtype: torch.dtype, device: torch.device):
    torch.manual_seed(0)
    linear = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    with torch.no_grad():
        linear.weight.normal_(0, 0.05)
    module = QQQTorchLinear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
    )
    groups = in_features // 128
    scales = torch.rand(out_features, groups, dtype=torch.float16) * 0.02 + 0.005
    s_extra = torch.rand(out_features, dtype=torch.float32) * 0.002 + 0.001
    module.pack(linear, scales, s_extra)
    module.post_init()
    return module.to(device=device, dtype=dtype).eval()


def _measure(args):
    device = torch.device(args.device)
    dtype = _DTYPES[args.dtype]
    width = args.width
    print(
        f"device={device} dtype={dtype} torch={torch.__version__} "
        f"rounds={args.rounds} iters={args.iters}"
    )

    def old_native(x):
        return qqq_cuda.dynamic_quant(x.contiguous())

    def old_portable(x):
        return qqq_activation_quantize(x.contiguous())

    if device.type == "cuda":
        print("\n[activation quantizer: CUDA peak MiB and alternating latency]")
        for rows in (1, 4, 16, 512, 2048):
            x = _noncontiguous_activation(rows, width, dtype, device)
            base_peak = _gpu_peak(lambda: old_native(x))
            cand_peak = _gpu_peak(lambda: qqq_cuda.dynamic_quant(x))
            base_port = _gpu_peak(lambda: old_portable(x))
            cand_port = _gpu_peak(lambda: qqq_activation_quantize(x))
            native = ab(
                lambda: old_native(x),
                lambda: qqq_cuda.dynamic_quant(x),
                rounds=args.rounds,
                iters=args.iters,
                warm_gpu_seconds=args.warm_gpu,
            )
            portable = ab(
                lambda: old_portable(x),
                lambda: qqq_activation_quantize(x),
                rounds=args.rounds,
                iters=args.iters,
                warm_gpu_seconds=args.warm_gpu,
            )
            print(
                f"rows={rows:5d} native peak {base_peak:6.2f} -> {cand_peak:6.2f} MiB  "
                f"portable peak {base_port:6.2f} -> {cand_port:6.2f} MiB"
            )
            print("  " + format_result("native", native))
            print("  " + format_result("portable", portable))

        module = _build_module(args.in_features, args.out_features, dtype, device)

        def _old_body(self, x):
            rows = self.input_rows(x)
            out_shape = x.shape[:-1] + (self.out_features,)
            flat = x.reshape(-1, x.shape[-1])
            quant_a, s1 = self.dynamic_quant(flat)
            if not self._can_use_gpu_qqq_gemm(flat, quant_a, s1, rows):
                raise RuntimeError("benchmark expects the fused QQQ path")
            out = self._gpu_qqq_forward(quant_a, s1, x.dtype).reshape(out_shape)
            return finish_adapter(flat, out, self.adapter)

        old_forward = _lock_forward_dtype(_old_body)

        def new_forward(x):
            return module.forward(x)

        print(
            f"\n[QQQTorchLinear fused forward: {args.in_features} x {args.out_features}]"
        )
        for rows in (1, 2, 4, 8, 16, 512, 2048, 8192):
            x = _noncontiguous_activation(rows, args.in_features, dtype, device)
            base_peak = _gpu_peak(lambda: old_forward(module, x))
            cand_peak = _gpu_peak(lambda: new_forward(x))
            result = ab(
                lambda: old_forward(module, x),
                lambda: new_forward(x),
                rounds=args.rounds,
                iters=args.iters,
                warm_gpu_seconds=args.warm_gpu,
            )
            print(
                f"rows={rows:5d} peak {base_peak:7.2f} -> {cand_peak:7.2f} MiB  "
                + format_result("forward", result)
            )
        # Contiguous 2-D control must stay unchanged.
        for rows in (1, 16, 512, 2048):
            x = torch.randn(rows, args.in_features, dtype=dtype, device=device)
            base_peak = _gpu_peak(lambda: old_forward(module, x))
            cand_peak = _gpu_peak(lambda: new_forward(x))
            result = ab(
                lambda: old_forward(module, x),
                lambda: new_forward(x),
                rounds=args.rounds,
                iters=args.iters,
                warm_gpu_seconds=args.warm_gpu,
            )
            print(
                f"control 2-D rows={rows:5d} peak {base_peak:7.2f} -> {cand_peak:7.2f} MiB  "
                + format_result("forward", result)
            )
    else:
        print("\n[portable activation quantizer: CPU peak MiB]")
        for rows in (1, 16, 512, 2048):
            x = _noncontiguous_activation(rows, width, dtype, device)
            base_peak = _cpu_peak(lambda: old_portable(x), x)
            cand_peak = _cpu_peak(lambda: qqq_activation_quantize(x), x)
            result = ab(
                lambda: old_portable(x),
                lambda: qqq_activation_quantize(x),
                rounds=args.rounds,
                iters=args.iters,
                warm_gpu_seconds=0,
                sync=lambda: None,
            )
            print(
                f"rows={rows:5d} peak {base_peak:6.2f} -> {cand_peak:6.2f} MiB  "
                + format_result("portable", result)
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=sorted(_DTYPES))
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warm-gpu", type=float, default=1.5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    if args.self_check:
        left = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
        right = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
        out = torch.empty_like(left)
        result = self_check(
            lambda: torch.mm(left, right, out=out),
            rounds=args.rounds,
            iters=args.iters,
        )
        print(format_result("A/A control", result))
        return 0
    _measure(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
