#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure DuQuant fit and forward scratch and latency against a base checkout.

Both arms run in one process: the baseline arm loads the DuQuant codec,
solver and ``DuQuantLinear`` from a separate checkout of ``origin/main`` (or
any older revision), so peak live storage and alternating latency share the
allocator and GPU clock state.  Peak live bytes come from a
``TorchDispatchMode`` storage probe that ignores resident inputs; CUDA peak is
the ``torch.cuda.max_memory_allocated`` delta above resident tensors; latency
uses the alternating A/B protocol in ``scripts/bench_ab.py``.

Example on an idle GPU::

    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_duquant_scratch.py \
        --baseline-root /path/to/base-worktree --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
import sys
import types
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.duquant import DuQuantLinear
from gptqmodel.quantization.duquant import fit_duquant
from scripts.bench_ab import ab, format_result, self_check


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by one measured call."""

    def __init__(self, ignore: Iterable[torch.Tensor] = ()) -> None:
        super().__init__()
        self._refs: dict[int, tuple[weakref.ReferenceType, int]] = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self) -> None:
        for pointer in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[pointer]

    def _track(self, result) -> None:
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in self._refs or pointer in self._ignore:
                continue
            self._refs[pointer] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _live_peak_mib(fn: Callable[[], object], ignore: Iterable[torch.Tensor]) -> float:
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = fn()
    peak = probe.peak
    del result
    gc.collect()
    return peak / MIB


def _cuda_peak_mib(fn: Callable[[], object], device: torch.device) -> float:
    warm = fn()
    del warm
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


def _load_baseline(root: Path) -> SimpleNamespace:
    """Load the pre-change DuQuant modules under private names."""

    def load(alias: str, relative: str, package: str):
        path = root / relative
        module = types.ModuleType(f"{package}.{alias}")
        module.__package__ = package
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module

    codec_key = "gptqmodel.quantization.duquant_codec"
    quant_key = "gptqmodel.quantization.duquant"
    qlinear_key = "gptqmodel.nn_modules.qlinear.duquant"
    original = {key: sys.modules.get(key) for key in (codec_key, quant_key, qlinear_key)}
    quant_package = sys.modules["gptqmodel.quantization"]
    original_codec_attr = getattr(quant_package, "duquant_codec", None)
    original_quant_attr = getattr(quant_package, "duquant", None)
    try:
        codec_mod = load(
            "_base_duquant_codec",
            "gptqmodel/quantization/duquant_codec.py",
            "gptqmodel.quantization",
        )
        sys.modules[codec_key] = codec_mod
        quant_package.duquant_codec = codec_mod
        quant_mod = load("_base_duquant", "gptqmodel/quantization/duquant.py", "gptqmodel.quantization")
        sys.modules[quant_key] = quant_mod
        quant_package.duquant = quant_mod
        qlinear_mod = load(
            "_base_duquant_qlinear",
            "gptqmodel/nn_modules/qlinear/duquant.py",
            "gptqmodel.nn_modules.qlinear",
        )
    finally:
        if original_codec_attr is not None:
            quant_package.duquant_codec = original_codec_attr
        if original_quant_attr is not None:
            quant_package.duquant = original_quant_attr
        for key, module in original.items():
            if module is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = module
    return SimpleNamespace(codec=codec_mod, quant=quant_mod, qlinear=qlinear_mod)


def _report(
    name: str,
    base_fn: Callable[[], object],
    cand_fn: Callable[[], object],
    ignore: list[torch.Tensor],
    *,
    device: torch.device,
    args,
    iters: int,
    warmup: int,
    warm_gpu_seconds: float,
) -> None:
    base_live = _live_peak_mib(base_fn, ignore)
    cand_live = _live_peak_mib(cand_fn, ignore)
    print(f"\n[{name}]")
    print(f"  live peak: before {base_live:.2f} MiB, after {cand_live:.2f} MiB")
    if device.type == "cuda":
        base_cuda = _cuda_peak_mib(base_fn, device)
        cand_cuda = _cuda_peak_mib(cand_fn, device)
        print(f"  CUDA peak: before {base_cuda:.2f} MiB, after {cand_cuda:.2f} MiB")
    sync = torch.cuda.synchronize if device.type == "cuda" else None
    result = ab(
        base_fn,
        cand_fn,
        rounds=args.rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=warm_gpu_seconds,
        warm_gpu_device=device if device.type == "cuda" else None,
        sync=sync,
    )
    print(f"  latency: {format_result(name, result)}")


def _make_module(cls, result, in_features, out_features, dtype, device):
    module = cls(
        bits=result.bits,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        block_size=result.block_size,
        shared_rotation=result.shared_rotation,
        activation_bits=result.activation_bits,
        clip_ratio_activation=result.clip_ratio_activation,
        layout_version=result.layout_version,
        dtype=dtype,
    ).to(device)
    linear = torch.nn.Linear(in_features, out_features, bias=True).to(device)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(out_features, in_features, device=device) * 0.1)
        linear.bias.copy_(torch.randn(out_features, device=device))
    module.pack(linear=linear, duquant_result=result)
    return module


def _payload(in_features, out_features, device):
    generator = torch.Generator().manual_seed(19)
    weight = (torch.randn(out_features, in_features, generator=generator) * 0.1).to(device)
    activations = torch.randn(32, in_features, generator=generator).to(device)
    return fit_duquant(
        weight,
        activations,
        block_size=128 if in_features >= 128 else 8,
        max_rotation_steps=0,
        permutation_rounds=0,
        smoothing=False,
        rotation_seed=0,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=("fit", "forward", "both"), default="both")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warm-gpu-seconds", type=float, default=1.5)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--K", type=int, default=4096)
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--M", type=int, nargs="+", default=[1, 16, 512, 2048, 8192])
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--fit-O", type=int, default=4096)
    parser.add_argument("--fit-K", type=int, default=4096)
    parser.add_argument("--fit-T", type=int, default=2048)
    parser.add_argument("--fit-steps", type=int, default=8)
    parser.add_argument("--fit-shared", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if args.self_check:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        work = _self_check_work(device)
        result = self_check(work, rounds=args.rounds, iters=args.iters, warm_gpu_device=device)
        print(format_result("A/A control", result))
        return 0 if not result.is_effect else 1
    if args.baseline_root is None:
        parser.error("--baseline-root is required")
    if args.rounds < 4 or args.iters < 1:
        parser.error("--rounds must be at least 4; --iters must be positive")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    base = _load_baseline(args.baseline_root)
    dtype = getattr(torch, args.dtype)

    if args.mode in ("fit", "both"):
        torch.manual_seed(5)
        weight = torch.randn(args.fit_O, args.fit_K, device=device)
        activations = torch.randn(args.fit_T, args.fit_K, device=device)
        activations[::16, 3] *= 100.0
        kwargs = {
            "block_size": 128 if args.fit_K >= 128 else 8,
            "max_rotation_steps": args.fit_steps,
            "permutation_rounds": 1 if args.fit_steps else 0,
            "rotation_seed": 0,
            "shared_rotation": args.fit_shared,
        }

        def base_fit():
            return base.quant.fit_duquant(weight, activations, **kwargs)

        def cand_fit():
            return fit_duquant(weight, activations, **kwargs)

        _report(
            f"fit {args.fit_O}x{args.fit_K} T={args.fit_T} steps={args.fit_steps} shared={args.fit_shared}",
            base_fit,
            cand_fit,
            [weight, activations],
            device=device,
            args=args,
            iters=1,
            warmup=0,
            warm_gpu_seconds=args.warm_gpu_seconds,
        )

    if args.mode in ("forward", "both"):
        payload = _payload(args.K, args.N, device)
        base_module = _make_module(
            base.qlinear.DuQuantLinear, payload, args.K, args.N, dtype, device
        )
        cand_module = _make_module(DuQuantLinear, payload, args.K, args.N, dtype, device)
        for rows in args.M:
            torch.manual_seed(rows)
            x = torch.randn(rows, args.K, device=device, dtype=dtype)

            def run(module):
                def inner():
                    with torch.inference_mode():
                        return module(x)
                return inner

            iters = args.iters if rows <= 2048 else max(4, args.iters // 2)
            _report(
                f"forward {args.K}->{args.N} M={rows} {args.dtype}",
                run(base_module),
                run(cand_module),
                [x],
                device=device,
                args=args,
                iters=iters,
                warmup=1,
                warm_gpu_seconds=args.warm_gpu_seconds,
            )
    return 0


def _self_check_work(device: torch.device) -> Callable[[], object]:
    size = 2048
    if device.type == "cuda":
        a = torch.randn(size, size, dtype=torch.float16, device=device)
        b = torch.randn(size, size, dtype=torch.float16, device=device)
        return lambda: a @ b
    a = torch.randn(size, size)
    b = torch.randn(size, size)
    return lambda: a @ b


if __name__ == "__main__":
    raise SystemExit(main())
