#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AffineQuant scratch memory and latency before/after the bounded change.

Both arms run in one process.  The baseline arm loads the pre-change codec,
quantizer, trainer and ``AffineQuantLinear`` from a separate checkout of
``origin/main`` (or any older revision), so peak live storage and alternating
latency share the allocator and GPU clock state.  Peak live bytes come from a
``TorchDispatchMode`` storage probe that ignores resident inputs; CUDA peak is
the ``torch.cuda.max_memory_allocated`` delta above resident tensors; latency
uses the alternating A/B protocol in ``scripts/bench_ab.py``.

Example on an idle GPU::

    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_affinequant_scratch.py \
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
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.affinequant_processor import AffineQuantQuantResult
from gptqmodel.nn_modules.qlinear.affinequant import AffineQuantLinear
from gptqmodel.quantization.affinequant import (
    AffineQuantBlockTrainer,
    AffineQuantTargetSpec,
    fake_quantize_weight,
)
from gptqmodel.quantization.affinequant_codec import decode_weight, encode_weight
from gptqmodel.quantization.config import FORMAT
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
    """Load the pre-change AffineQuant modules under private names."""

    def load(alias: str, relative: str, package: str):
        path = root / relative
        module = types.ModuleType(f"{package}.{alias}")
        module.__package__ = package
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module

    codec = load(
        "_base_affinequant_codec",
        "gptqmodel/quantization/affinequant_codec.py",
        "gptqmodel.quantization",
    )
    codec_key = "gptqmodel.quantization.affinequant_codec"
    original_codec = sys.modules.get(codec_key)
    sys.modules[codec_key] = codec
    try:
        quant = load(
            "_base_affinequant",
            "gptqmodel/quantization/affinequant.py",
            "gptqmodel.quantization",
        )
        qlinear = load(
            "_base_affinequant_qlinear",
            "gptqmodel/nn_modules/qlinear/affinequant.py",
            "gptqmodel.nn_modules.qlinear",
        )
    finally:
        if original_codec is None:
            sys.modules.pop(codec_key, None)
        else:
            sys.modules[codec_key] = original_codec
    return SimpleNamespace(codec=codec, quant=quant, qlinear=qlinear)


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


def _module_pair(
    baseline: SimpleNamespace,
    result: AffineQuantQuantResult,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    kwargs = {
        "bits": result.bits,
        "in_features": result.in_features,
        "out_features": result.out_features,
        "bias": True,
        "group_size": result.group_size,
        "desc_act": False,
        "sym": result.sym,
        "pack_dtype": torch.int32,
        "dtype": dtype,
        "backend": BACKEND.AFFINEQUANT_TORCH,
        "format": FORMAT.AFFINEQUANT,
    }
    base_module = baseline.qlinear.AffineQuantLinear(**kwargs)
    cand_module = AffineQuantLinear(**kwargs)
    base_module.pack(linear=None, affinequant_result=result)
    cand_module.pack(linear=None, affinequant_result=result)
    return base_module.to(device), cand_module.to(device)


class _Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, width, bias=True)
        self.fc2 = nn.Linear(width, width, bias=True)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.5)
    parser.add_argument("--codec-size", type=int, default=4096)
    parser.add_argument("--train-width", type=int, default=2048)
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

    baseline = _load_baseline(args.baseline_root) if args.baseline_root else None
    if baseline is None:
        raise SystemExit("--baseline-root is required for before/after measurements")

    torch.manual_seed(11)
    size = args.codec_size
    weight = torch.randn((size, size), dtype=torch.float32, device=device)
    grid = encode_weight(weight, bits=4, group_size=128, sym=False)
    _measure_case(
        f"encode_{size}",
        lambda: baseline.codec.encode_weight(weight, bits=4, group_size=128, sym=False),
        lambda: encode_weight(weight, bits=4, group_size=128, sym=False),
        [weight],
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )
    _measure_case(
        f"decode_{size}",
        lambda: baseline.codec.decode_weight(
            grid.codes,
            grid.scales,
            grid.zeros_packed,
            in_features=size,
            group_size=128,
            bits=4,
            sym=False,
            validate=False,
        ),
        lambda: decode_weight(
            grid.codes,
            grid.scales,
            grid.zeros_packed,
            in_features=size,
            group_size=128,
            bits=4,
            sym=False,
            validate=False,
        ),
        [grid.codes, grid.scales, grid.zeros_packed],
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    # Forward cases on a 4096 x 4096 projection with BF16 activations.
    in_features = out_features = 4096
    forward_weight = torch.randn((out_features, in_features), dtype=torch.float32, device=device)
    matrix = torch.eye(in_features, dtype=torch.float32, device=device) + 0.01 * torch.randn(
        (in_features, in_features), dtype=torch.float32, device=device
    )
    inverse = torch.linalg.inv(matrix.double()).float()
    shift = 0.1 * torch.randn(in_features, dtype=torch.float32, device=device)
    bias = 0.1 * torch.randn(out_features, dtype=torch.float32, device=device)
    forward_grid = encode_weight(forward_weight @ matrix.T, bits=4, group_size=128, sym=False)
    forward_result = AffineQuantQuantResult(
        codes=forward_grid.codes,
        scales=forward_grid.scales,
        zeros=forward_grid.zeros_packed,
        inverse=inverse,
        shift=shift,
        bias=bias,
        in_features=in_features,
        out_features=out_features,
        bits=4,
        group_size=128,
        sym=False,
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_module, cand_module = _module_pair(baseline, forward_result, device=device, dtype=torch.float32)
    for rows in (1, 16, 4096):
        x = torch.randn((rows, in_features), dtype=dtype, device=device)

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

    # Fake quantizer with trainable LWC factors.
    fake_weight = torch.randn((size, size), dtype=torch.float32, device=device, requires_grad=True)
    groups = size // 128
    low = torch.randn((size, groups), dtype=torch.float32, generator=torch.Generator().manual_seed(29)).to(device)
    up = torch.randn((size, groups), dtype=torch.float32, generator=torch.Generator().manual_seed(31)).to(device)
    low.requires_grad_(True)
    up.requires_grad_(True)
    _measure_case(
        f"fake_quant_{size}",
        lambda: baseline.quant.fake_quantize_weight(
            fake_weight, bits=4, group_size=128, sym=False, low_factor=low, up_factor=up
        ),
        lambda: fake_quantize_weight(fake_weight, bits=4, group_size=128, sym=False, low_factor=low, up_factor=up),
        [fake_weight, low, up],
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    # Block trainer: one decoder-block-scale optimization step.
    width = args.train_width
    train_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(1)
    block = _Block(width).to(device=device, dtype=train_dtype)
    batches = [torch.randn(4, width, device=device, dtype=train_dtype) for _ in range(2)]
    with torch.no_grad():
        targets = [block(batch) for batch in batches]
    peaks = {name: (torch.ones(width, device=device), torch.ones(width, device=device)) for name in ("fc1", "fc2")}

    def make_specs(target_cls):
        return [target_cls(name=name, bits=4, group_size=128, sym=False) for name in ("fc1", "fc2")]

    base_specs = make_specs(baseline.quant.AffineQuantTargetSpec)
    cand_specs = make_specs(AffineQuantTargetSpec)

    def base_train():
        trainer = baseline.quant.AffineQuantBlockTrainer(
            block,
            base_specs,
            activation_peaks={name: peaks[name][0] for name in peaks},
            weight_peaks={name: peaks[name][1] for name in peaks},
        )
        return trainer.train(inputs=batches, targets=targets, epochs=1, micro_batch=2, let_lr=1e-3, lwc_lr=1e-3)

    def cand_train():
        trainer = AffineQuantBlockTrainer(
            block,
            cand_specs,
            activation_peaks={name: peaks[name][0] for name in peaks},
            weight_peaks={name: peaks[name][1] for name in peaks},
        )
        return trainer.train(inputs=batches, targets=targets, epochs=1, micro_batch=2, let_lr=1e-3, lwc_lr=1e-3)

    _measure_case(
        f"trainer_{width}",
        base_train,
        cand_train,
        list(block.parameters()) + list(block.buffers()) + batches + targets,
        device=device,
        args=args,
        iters=1,
        sync=sync,
        warm_device=warm_device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
