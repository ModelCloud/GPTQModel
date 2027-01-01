#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ processor residual scratch before/after in one process.

The baseline arms reproduce the pre-change full-plane operations; the
candidate arms call the installed production helpers. Both alternate order
through ``scripts/bench_ab.py``. Peak memory is ``torch.cuda.max_memory_allocated``
on CUDA and live storage bytes from a ``TorchDispatchMode`` probe on CPU.

Usage:
    PYTHONPATH=. /root/venv/bin/python scripts/bench_awq_processor_residual_scratch.py \
        --device cpu --rows 4096 --cols 2048 --cases stage,pseudo,bounds
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_awq_processor_residual_scratch.py \
        --device cuda:0 --rows 4096 --cols 2048 --cases stage,pseudo,clip,bounds,eora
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

from gptqmodel.looper.awq_processor import (
    AWQProcessor,
    _awq_abs_amax_tiled,
    _awq_gather_rows,
    _awq_strategy_bounds,
    _awq_symmetric_decode_dtype,
    _awq_w_wq_diff,
)
from gptqmodel.quantization.config import (
    FORMAT,
    AWQConfig,
    FallbackStrategy,
    MSEConfig,
)
from gptqmodel.quantization.quantizer import narrowing_loses_codes
from gptqmodel_torch.awq_quantize import (
    _awq_affine_qparams,
    _awq_bound_affine_codes,
    _awq_round_affine_codes,
    _quantize_affine_groups,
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


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_bytes(device, inputs, fn):
    _sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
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


class _Stub:
    def __init__(self, *, fmt=FORMAT.GEMV_FAST):
        self.qcfg = AWQConfig(
            bits=4, group_size=128, sym=False, format=fmt,
            mse=MSEConfig(clip_grid_budget=1 << 20),
        )
        self.pack_weight = None

    _pseudo_quantize_tensor_into = AWQProcessor._pseudo_quantize_tensor_into
    pseudo_quantize_tensor = AWQProcessor.pseudo_quantize_tensor

    def _module_format(self, name, resolved_cfg=None):
        return self.qcfg.format


def _baseline_stage_affine(src, dst, *, bits=4, group_size=128, fmt=FORMAT.GEMV_FAST):
    org_shape = src.shape
    if group_size > 0:
        src_view = src.view(-1, group_size)
        dst_view = dst.view(-1, group_size)
    else:
        src_view = src.reshape(org_shape[0], -1)
        dst_view = dst.reshape_as(src_view)
    decode_dtype = _awq_symmetric_decode_dtype(dst_view.dtype, fmt)
    max_int = (1 << bits) - 1
    scaled_offset = fmt in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ)
    scales, zeros, repair = _awq_affine_qparams(
        src_view,
        bits,
        scaled_zero_offset=scaled_offset,
        storage_dtype=decode_dtype,
    )
    codes = _awq_round_affine_codes(src_view, scales, zeros, max_int)
    if repair:
        codes = _awq_bound_affine_codes(codes, zeros, scales, max_int)
    if scaled_offset:
        stored = scales.to(torch.float16)
        offset = (-stored.float() * zeros.float()).to(torch.float16)
        dst_view.copy_(
            (codes.float() * stored.float() + offset.float()).to(torch.float16)
        )
    else:
        dst_view.copy_(codes)
        dst_view.sub_(zeros)
        dst_view.mul_(scales)
    if dst_view.dtype.is_floating_point:
        limits = torch.finfo(dst_view.dtype)
        dst_view.clamp_(limits.min, limits.max)


def _baseline_pseudo_affine(weight, *, bits=4, group_size=128, fmt=FORMAT.GEMV_FAST):
    org_w_shape = weight.shape
    input_dtype = weight.dtype
    w = weight.reshape(-1, group_size) if group_size > 0 else weight
    scaled_offset = fmt in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ)
    decode_dtype = _awq_symmetric_decode_dtype(input_dtype, fmt)
    codes, scales, zeros = _quantize_affine_groups(
        w, bits, scaled_zero_offset=scaled_offset, storage_dtype=decode_dtype
    )
    pack_weight = None
    if scaled_offset:
        stored_scales = scales.to(torch.float16)
        pack_weight = (
            (codes.float() - zeros.float()) * stored_scales.float()
        ).reshape(org_w_shape)
        offset = (-stored_scales.float() * zeros.float()).to(torch.float16)
        staged = (
            codes.float() * stored_scales.float() + offset.float()
        ).to(torch.float16).to(input_dtype)
    else:
        if narrowing_loses_codes(input_dtype, bits, False):
            pack_weight = (
                (codes.float() - zeros.float()) * scales.float()
            ).reshape(org_w_shape)
        staged = (codes - zeros) * scales
    zeros = zeros.view(org_w_shape[0], -1)
    if input_dtype.is_floating_point:
        limits = torch.finfo(input_dtype)
        staged.clamp_(limits.min, limits.max)
    scales = scales.view(org_w_shape[0], -1)
    staged = staged.reshape(org_w_shape).to(dtype=input_dtype)
    return staged, scales, zeros, pack_weight


def _baseline_bounds_typed(values, strategy, sigma=3.0):
    if strategy is FallbackStrategy.MIDPOINT:
        return (
            values.amin(dim=1, keepdim=True),
            values.amax(dim=1, keepdim=True),
        )
    if strategy is FallbackStrategy.MEAN:
        center = values.mean(dim=1, keepdim=True)
        deviation = (values - center).abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        return center - deviation, center + deviation
    if strategy is FallbackStrategy.MEDIAN:
        center = values.median(dim=1, keepdim=True).values
        deviation = (values - center).abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        return center - deviation, center + deviation
    if strategy is FallbackStrategy.STDCLIP:
        center = values.mean(dim=1, keepdim=True)
        deviation = values.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-8)
        return center - sigma * deviation, center + sigma * deviation
    raise ValueError(strategy)


def _baseline_strategy_bounds(w, strategy, sigma=3.0):
    minimum, maximum = _baseline_bounds_typed(w, strategy, sigma)
    if strategy is FallbackStrategy.MIDPOINT:
        return minimum, maximum
    if bool(torch.isfinite(minimum).all() & torch.isfinite(maximum).all()):
        return minimum, maximum
    wide = torch.promote_types(w.dtype, torch.float32)
    if wide == w.dtype:
        return minimum, maximum
    return _baseline_bounds_typed(w.to(wide), strategy, sigma)


def _baseline_amax(weight):
    return weight.detach().abs().amax()


def _baseline_gather(parts, indices):
    rows = torch.cat(parts, dim=0)
    return rows.index_select(0, indices)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--cases",
        default="stage,pseudo,clip,bounds,eora,reservoir",
        help="comma list of stage,pseudo,clip,bounds,eora,reservoir",
    )
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)
    cases = {name.strip() for name in args.cases.split(",") if name.strip()}

    device = torch.device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
    torch.manual_seed(20261231)
    load = tuple(round(value, 2) for value in os.getloadavg()) if hasattr(os, "getloadavg") else ()
    print(
        f"# device={device} torch={torch.__version__} "
        f"cuda={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'n/a'} "
        f"loadavg={load}"
    )
    rounds, iters, warmup = args.rounds, args.iters, args.warmup
    warm = 0.2 if device.type == "cuda" else 0.0

    def sync():
        _sync(device)

    def measure(label, inputs, baseline, candidate):
        base_peak = _peak_bytes(device, inputs, baseline)
        cand_peak = _peak_bytes(device, inputs, candidate)
        result = ab(
            baseline, candidate,
            rounds=rounds, iters=iters, warmup=warmup,
            warm_gpu_seconds=warm, sync=sync,
        )
        print(
            f"{label}: peak before={base_peak / 1048576:.2f} MiB "
            f"after={cand_peak / 1048576:.2f} MiB | {format_result('latency', result)}"
        )

    if "stage" in cases:
        weight = torch.randn(args.rows, args.cols, dtype=torch.float16, device=device) * 0.1
        out = torch.empty_like(weight)
        stub = _Stub()
        out_b = torch.empty_like(weight)
        out_c = torch.empty_like(weight)
        _baseline_stage_affine(weight, out_b)
        stub._pseudo_quantize_tensor_into(
            weight, out_c, bits=4, group_size=128, sym=False,
            format=FORMAT.GEMV_FAST,
        )
        assert torch.equal(out_b, out_c)
        base = partial(_baseline_stage_affine, weight, out)
        cand = partial(
            stub._pseudo_quantize_tensor_into,
            weight, out, bits=4, group_size=128, sym=False,
            format=FORMAT.GEMV_FAST,
        )
        measure("stage asymmetric fp16", (weight, out), base, cand)
        del weight, out, out_b, out_c

    if "pseudo" in cases:
        weight = torch.randn(args.rows, args.cols, dtype=torch.float16, device=device) * 0.1
        stub = _Stub()
        base = partial(_baseline_pseudo_affine, weight, bits=4, group_size=128, fmt=FORMAT.GEMV_FAST)
        cand = partial(
            stub.pseudo_quantize_tensor,
            weight, bits=4, group_size=128, format=FORMAT.GEMV_FAST,
            sym=False,
        )
        for left, right in zip(base(), cand()):
            if left is not None:
                assert torch.equal(left, right)
        measure("pseudo asymmetric fp16", (weight,), base, cand)
        del weight

    if "clip" in cases:
        weight = torch.randn(args.rows, args.cols, dtype=torch.float16, device=device) * 0.1
        base = partial(_baseline_amax, weight)
        cand = partial(_awq_abs_amax_tiled, weight.detach())
        assert float(base()) == float(cand())
        measure("clip range guard fp16", (weight,), base, cand)
        del weight

    if "bounds" in cases:
        weight = torch.randn(args.rows, args.cols, dtype=torch.float16, device=device) * 0.1
        for strategy in (FallbackStrategy.MEAN, FallbackStrategy.MEDIAN):
            base = partial(_baseline_strategy_bounds, weight, strategy)
            cand = partial(_awq_strategy_bounds, weight, strategy)
            left, right = base(), cand()
            assert torch.equal(left[0], right[0]) and torch.equal(left[1], right[1])
            measure(f"bounds {strategy.value} fp16", (weight,), base, cand)
        del weight

    if "eora" in cases:
        source = torch.randn(args.rows, args.cols, dtype=torch.bfloat16, device=device) * 0.1
        wq = source + 0.01

        def base():
            return source.to(dtype=torch.float32) - wq.to(dtype=torch.float32)

        def cand():
            return _awq_w_wq_diff(source, wq, fp16_diff=False)

        assert torch.equal(base(), cand())
        measure("EoRA diff bf16", (source, wq), base, cand)
        del source, wq

    if "reservoir" in cases:
        hidden = min(args.cols, 2048)
        cap, used = 1024, 512
        buffer = torch.randn(cap, hidden, dtype=torch.float16, device=device)
        candidates = [
            (
                torch.randn(1024, hidden, dtype=torch.float16, device=device),
                torch.rand(1024, dtype=torch.float64, device=device),
                torch.ones(1024, dtype=torch.int64, device=device),
                torch.arange(1024, dtype=torch.int64, device=device),
            )
            for _ in range(2)
        ]
        priorities = torch.cat(
            [torch.rand(used, dtype=torch.float64, device=device)]
            + [part[1] for part in candidates]
        )
        keep = torch.topk(priorities, cap, largest=False).indices
        parts = [buffer[:used]] + [part[0] for part in candidates]
        base = partial(_baseline_gather, parts, keep)
        cand = partial(_awq_gather_rows, parts, keep)
        assert torch.equal(base(), cand())
        inputs = (buffer, *(tensor for part in candidates for tensor in part))
        measure("reservoir materialize rows", inputs, base, cand)
        del buffer, candidates, priorities, keep, parts
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
