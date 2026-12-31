#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare NF12 fallback scratch before and after output-row tiling.

Both arms run in one process.  The baseline arm is either the pre-change
``NF12Linear`` loaded from ``--baseline-root`` (a checkout of the base commit)
or the legacy fallback reproduced in this file.  Peak GPU memory is
``torch.cuda.max_memory_allocated`` over the resident buffers and input; CPU
peak is live tensor storage from a ``TorchDispatchMode`` probe.  Latency uses
``scripts/bench_ab.py``.

Usage:
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_nf12_linear_scratch.py --device cuda \
        --baseline-root /tmp/nf12-base
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import weakref
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, self_check
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, self_check

from gptqmodel.nn_modules.qlinear._adapter_output import finish_adapter
from gptqmodel.nn_modules.qlinear._numerics import (
    linear_fp32_reduce,
    recover_nonfinite_cpu_linear,
)
from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear, _autocast_enabled


MIB = 1024 * 1024
CPU_CASES = (
    ("decode", 1, 2048, 4096, torch.bfloat16, True),
    ("prefill", 2048, 2048, 4096, torch.bfloat16, True),
    ("decode", 1, 4096, 4096, torch.bfloat16, True),
)
CUDA_CASES = (
    ("decode", 1, 11008, 4096, torch.float16, True),
    ("decode-batch", 16, 11008, 4096, torch.float16, True),
    ("prefill", 2048, 11008, 4096, torch.float16, True),
    ("decode-control", 1, 4096, 4096, torch.float32, True),
    ("prefill-control", 2048, 4096, 4096, torch.float32, True),
)


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live tensor storage from Torch ops during one call."""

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


def _legacy_forward_impl(self, x, *, apply_rotation=True):
    """The pre-change full-weight fallback, kept for no-checkout A/B runs."""

    bias = getattr(self, "bias", None)
    if self.input_rows(x) == 0:
        return self.empty_linear_output(x)
    if apply_rotation and (self.online_full_had or self.online_partial_had):
        x = self._apply_rotation_to_input(x)
    out = self._native_forward(x, bias)
    if out is None:
        wide_dtype = (
            torch.float64
            if x.dtype is torch.float64 and x.device.type != "cpu"
            else torch.float32
        )
        wide = (
            x.device.type == "cpu"
            or x.dtype not in (torch.bfloat16, torch.float32, torch.float64)
            or (bias is not None and bias.dtype != x.dtype)
        )
        compute_dtype = wide_dtype if wide else x.dtype
        weight = self.dequantize_weight(device=x.device, dtype=compute_dtype)
        if wide:
            out_shape = x.shape[:-1] + (self.out_features,)
            autocast = (
                torch.autocast(device_type=x.device.type, enabled=False)
                if _autocast_enabled(x.device.type)
                else nullcontext()
            )
            with autocast:
                operand = x.reshape(-1, x.shape[-1]).to(compute_dtype)
                out = torch.mm(operand, weight.t())
                compute_bias = (
                    None if bias is None else bias.to(compute_dtype)
                )
                if compute_bias is not None:
                    out = out + compute_bias
                if x.device.type == "cpu" and x.dtype in (
                    torch.bfloat16,
                    torch.float32,
                ):
                    out = recover_nonfinite_cpu_linear(
                        out, operand, weight, compute_bias
                    )
            out = out.to(x.dtype).reshape(out_shape)
        else:
            out = linear_fp32_reduce(x, weight, bias)
        del weight
    return finish_adapter(x, out, self.adapter)


class _LegacyNF12Linear(NF12Linear):
    _forward_impl = _legacy_forward_impl


for _name in dir(NF12Linear):
    if _name.isupper() or _name.startswith("SUPPORTS_"):
        setattr(_LegacyNF12Linear, _name, getattr(NF12Linear, _name))


def _load_baseline_class(root: str):
    path = Path(root).resolve() / "gptqmodel" / "nn_modules" / "qlinear" / "nf12.py"
    spec = importlib.util.spec_from_file_location("nf12_bench_baseline", path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.nn_modules.qlinear"
    sys.modules["nf12_bench_baseline"] = module
    spec.loader.exec_module(module)
    return module.NF12Linear


def _synthetic_module(cls, n: int, k: int, seed: int, *, bias: bool = True):
    generator = torch.Generator().manual_seed(seed)
    packed = torch.randint(
        0, 256, (n, k * 3 // 2), generator=generator, dtype=torch.uint8
    )
    view = packed.view(-1, 3, 512)
    # Keep every meta word nonzero so no escape row is referenced.
    view[:, 0, :] = torch.randint(
        1, 256, (view.shape[0], 512), generator=generator, dtype=torch.uint8
    )
    escapes = torch.empty((0, 8), dtype=torch.int16)
    exp_base = torch.tensor([20], dtype=torch.uint8)
    bias_value = (torch.randn(n, generator=generator) * 0.1).to(torch.bfloat16)

    module = cls(bits=12, in_features=k, out_features=n, bias=bias)
    module.nf12_packed = packed.contiguous()
    module.nf12_escapes = escapes
    module.nf12_exp_base = exp_base
    module.bias = bias_value if bias else None
    module.clear_weight_cache()
    return module


def _cpu_peak(fn, ignore):
    probe = _LiveBytesProbe(ignore)
    with probe, torch.inference_mode():
        out = fn()
    return probe.peak / MIB, out


def _cuda_peak(fn):
    with torch.inference_mode():
        for _ in range(2):
            fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    return peak, out


def _parity(baseline: torch.Tensor, candidate: torch.Tensor) -> str:
    if baseline.shape != candidate.shape or baseline.dtype != candidate.dtype:
        return "shape/dtype mismatch"
    if torch.equal(baseline, candidate):
        return "bitwise"
    ref = baseline.detach().cpu().double()
    cur = candidate.detach().cpu().double()
    relative = ((cur - ref).norm() / ref.norm().clamp_min(1e-12)).item()
    return f"rel={relative:.2e}"


def _case(device, name, m, n, k, dtype, bias, baseline_cls, args):
    seed = 17 + m + n + k
    new_module = _synthetic_module(NF12Linear, n, k, seed, bias=bias).to(device)
    old_module = _synthetic_module(baseline_cls, n, k, seed, bias=bias).to(device)
    x = (torch.randn(m, k) * 0.05).to(device=device, dtype=dtype)

    if device.type == "cuda":
        peak_before, old_out = _cuda_peak(lambda: old_module(x))
        peak_after, new_out = _cuda_peak(lambda: new_module(x))
    else:
        ignore = (x, *old_module.buffers())
        peak_before, old_out = _cpu_peak(lambda: old_module(x), ignore)
        ignore = (x, *new_module.buffers())
        peak_after, new_out = _cpu_peak(lambda: new_module(x), ignore)

    parity = _parity(old_out, new_out)
    if device.type == "cuda":
        result = ab(
            lambda: old_module(x),
            lambda: new_module(x),
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
        )
    else:
        result = ab(
            lambda: old_module(x),
            lambda: new_module(x),
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=0,
            sync=lambda: None,
        )
    print(
        f"| {name:15s} | {m:4d} | {n:5d} x {k:5d} | {str(dtype):15s} "
        f"| {peak_before:8.2f} | {peak_after:8.2f} "
        f"| {result.baseline.median * 1000:9.1f} "
        f"| {result.candidate.median * 1000:9.1f} "
        f"| {result.speedup:5.2f}x | {result.noise_floor * 100:5.1f}% "
        f"| {result.verdict():13s} | {parity} |"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--baseline-root", default=None)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    device = torch.device(args.device)
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        capability = torch.cuda.get_device_capability(device)
        print(f"device: {name} (sm_{capability[0]}{capability[1]})")
    else:
        print("device: cpu")
    baseline_cls = (
        _load_baseline_class(args.baseline_root)
        if args.baseline_root
        else _LegacyNF12Linear
    )

    if args.self_check:
        new_module = _synthetic_module(NF12Linear, 2048, 4096, 3).to(device)
        x = (torch.randn(16, 4096) * 0.05).to(device=device, dtype=torch.bfloat16)
        if device.type == "cuda":
            check = self_check(lambda: new_module(x), rounds=args.rounds, iters=args.iters)
        else:
            check = self_check(
                lambda: new_module(x),
                rounds=args.rounds,
                iters=args.iters,
                warm_gpu_seconds=0,
                sync=lambda: None,
            )
        print(
            f"A/A control: {check.baseline.median * 1000:.1f} vs "
            f"{check.candidate.median * 1000:.1f} us, "
            f"noise {check.noise_floor * 100:.1f}%"
        )

    print(
        "| case | M | N x K | activation | peak before MiB | peak after MiB "
        "| latency before us | latency after us | speedup | noise | verdict "
        "| parity |"
    )
    print("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    cases = CPU_CASES if device.type == "cpu" else CUDA_CASES
    for name, m, n, k, dtype, bias in cases:
        _case(device, name, m, n, k, dtype, bias, baseline_cls, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
