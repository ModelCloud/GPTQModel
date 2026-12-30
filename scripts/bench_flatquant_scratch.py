#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FlatQuant scratch memory and latency before/after the bounded change.

Both arms run in one process.  The baseline arm loads the pre-change codec,
solver and ``FlatQuantLinear`` from a separate checkout of ``origin/main`` (or
any older revision), so peak live storage and alternating latency share the
allocator and GPU clock state.  Peak live bytes come from a ``TorchDispatchMode``
storage probe that ignores resident inputs; CUDA peak is the
``torch.cuda.max_memory_allocated`` delta above resident tensors; latency uses
the alternating A/B protocol in ``scripts/bench_ab.py``.

Example on an idle GPU::

    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_flatquant_scratch.py \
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

from gptqmodel.nn_modules.qlinear.flatquant import FlatQuantLinear
from gptqmodel.quantization import flatquant_codec as codec
from gptqmodel.quantization.config import FORMAT
from gptqmodel.quantization.flatquant import FlatQuantQuantResult, factor_dims
from gptqmodel.utils.backend import BACKEND
from scripts.bench_ab import ab, format_result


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
    """Load the pre-change FlatQuant modules under private names."""

    def load(alias: str, relative: str, package: str):
        path = root / relative
        module = types.ModuleType(f"{package}.{alias}")
        module.__package__ = package
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module

    codec_key = "gptqmodel.quantization.flatquant_codec"
    quant_key = "gptqmodel.quantization.flatquant"
    original = {key: sys.modules.get(key) for key in (codec_key, quant_key)}
    try:
        codec_mod = load(
            "_base_flatquant_codec", "gptqmodel/quantization/flatquant_codec.py", "gptqmodel.quantization"
        )
        sys.modules[codec_key] = codec_mod
        quant_mod = load("_base_flatquant", "gptqmodel/quantization/flatquant.py", "gptqmodel.quantization")
        sys.modules[quant_key] = quant_mod
        qlinear_mod = load(
            "_base_flatquant_qlinear",
            "gptqmodel/nn_modules/qlinear/flatquant.py",
            "gptqmodel.nn_modules.qlinear",
        )
    finally:
        for key, module in original.items():
            if module is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = module
    return SimpleNamespace(codec=codec_mod, quant=quant_mod, qlinear=qlinear_mod)


def _measure_case(
    name: str,
    base_fn: Callable[[], object],
    cand_fn: Callable[[], object],
    ignore: list[torch.Tensor],
    *,
    device: torch.device,
    args,
    iters: int,
    sync: Callable[[], None],
    warm_device: torch.device | None,
) -> None:
    base_live = _live_peak_mib(base_fn, ignore)
    cand_live = _live_peak_mib(cand_fn, ignore)
    print(f"\n[{name}]")
    print(f"  live peak: before {base_live:.2f} MiB, after {cand_live:.2f} MiB")
    if device.type == "cuda":
        base_cuda = _cuda_peak_mib(base_fn, device)
        cand_cuda = _cuda_peak_mib(cand_fn, device)
        print(f"  CUDA peak: before {base_cuda:.2f} MiB, after {cand_cuda:.2f} MiB")
    result = ab(
        base_fn,
        cand_fn,
        rounds=args.rounds,
        iters=iters,
        warmup=1,
        warm_gpu_seconds=args.warm_gpu_seconds,
        warm_gpu_device=warm_device,
        sync=sync,
    )
    print(f"  latency: {format_result(name, result)}")


def _forward_result(
    in_features: int,
    out_features: int,
    *,
    bits: int = 4,
    a_bits: int = 4,
    group_size: int = 128,
    seed: int = 19,
) -> FlatQuantQuantResult:
    generator = torch.Generator().manual_seed(seed)
    left_size, right_size = factor_dims(in_features)
    left = torch.eye(left_size, dtype=torch.float16).float()
    right = torch.eye(right_size, dtype=torch.float16).float()
    diag = (torch.rand(in_features, generator=generator) * 0.5 + 0.75).to(torch.float16).float()
    act_clip = torch.tensor([0.9, 0.95], dtype=torch.float16).float()
    groups = codec.group_count(in_features, group_size)
    scales = (torch.rand((out_features, groups), generator=generator) * 0.1 + 0.1).to(torch.float16)
    codes = torch.randint(0, 1 << bits, (out_features, in_features), generator=generator, dtype=torch.uint8)
    packed = codec.pack_codes(codes.to(torch.int64), bits)
    bias = torch.randn(out_features, generator=generator)
    return FlatQuantQuantResult(
        codes=packed,
        scales=scales,
        left=left,
        right=right,
        diag=diag,
        act_clip=act_clip,
        bias=bias,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        a_bits=a_bits,
        group_size=group_size,
    )


def _module_pair(baseline: SimpleNamespace, result: FlatQuantQuantResult, *, device: torch.device):
    kwargs = {
        "bits": result.bits,
        "in_features": result.in_features,
        "out_features": result.out_features,
        "bias": True,
        "group_size": result.group_size,
        "desc_act": False,
        "sym": True,
        "a_bits": result.a_bits,
        "pack_dtype": torch.int32,
        "dtype": torch.float32,
        "backend": BACKEND.FLATQUANT_TORCH,
        "format": FORMAT.FLATQUANT,
    }
    base_module = baseline.qlinear.FlatQuantLinear(**kwargs)
    cand_module = FlatQuantLinear(**kwargs)
    base_module.pack(flatquant_result=result)
    cand_module.pack(flatquant_result=result)
    return base_module.to(device), cand_module.to(device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.5)
    parser.add_argument("--codec-size", type=int, default=4096)
    parser.add_argument("--forward-size", type=int, default=4096)
    args = parser.parse_args(argv)
    if args.rounds < 4:
        parser.error("--rounds must be at least 4")
    if args.iters < 1:
        parser.error("--iters must be positive")

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    warm_device = device if device.type == "cuda" else None

    if args.baseline_root is None:
        raise SystemExit("--baseline-root is required for before/after measurements")
    baseline = _load_baseline(args.baseline_root)

    torch.manual_seed(11)
    size = args.codec_size
    weight = torch.randn((size, size), dtype=torch.float32, device=device)
    grid = codec.encode_weight(weight, bits=4, group_size=128)
    _measure_case(
        f"encode_{size}",
        lambda: baseline.codec.encode_weight(weight, bits=4, group_size=128),
        lambda: codec.encode_weight(weight, bits=4, group_size=128),
        [weight],
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )
    _measure_case(
        f"decode_{size}",
        lambda: baseline.codec.decode_weight(grid.codes, grid.scales, in_features=size, group_size=128, bits=4),
        lambda: codec.decode_weight(grid.codes, grid.scales, in_features=size, group_size=128, bits=4),
        [grid.codes, grid.scales],
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    forward_size = args.forward_size
    result = _forward_result(forward_size, forward_size)
    base_module, cand_module = _module_pair(baseline, result, device=device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    for rows in (1, 16, 512, 2048):
        x = torch.randn((rows, forward_size), dtype=dtype, device=device)

        def base_run():
            with torch.inference_mode():
                return base_module(x)

        def cand_run():
            with torch.inference_mode():
                return cand_module(x)

        _measure_case(
            f"forward_m{rows}",
            base_run,
            cand_run,
            [x] + list(base_module.buffers()) + list(cand_module.buffers()),
            device=device,
            args=args,
            iters=max(1, args.iters // 2),
            sync=sync,
            warm_device=warm_device,
        )

    def base_dequant():
        with torch.inference_mode():
            return base_module.dequantize_weight()

    def cand_dequant():
        with torch.inference_mode():
            return cand_module.dequantize_weight()

    _measure_case(
        f"dequantize_{forward_size}",
        base_dequant,
        cand_dequant,
        list(base_module.buffers()) + list(cand_module.buffers()),
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
