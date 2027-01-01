#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ symmetric search and final-staging scratch.

The baseline arms reproduce the pre-change full-plane symmetric staging,
final pseudo-quantization and column maximum inside the same process, while
the candidate arms call the installed production helpers. Both arms alternate
order through ``scripts/bench_ab.py``. Peak memory is
``torch.cuda.max_memory_allocated`` on CUDA and live storage bytes from a
``TorchDispatchMode`` probe on CPU.

The optional full-search arm runs ``AWQProcessor._search_best_scale`` on one
norm + linear group; run the script from the base and candidate trees to compare
its peak and selected scales. The optional forward arm times
``AwqTorchLinear`` at decode and prefill row counts so inference parity can be
compared across the same two trees.

Usage:
    PYTHONPATH=. /root/venv/bin/python scripts/bench_awq_search_symmetric_scratch.py --device cpu --size 1024 --skip-infer
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_awq_search_symmetric_scratch.py --device cuda:0 --size 4096 --full-search
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_awq_search_symmetric_scratch.py --device cuda:0 --size 4096 --rows 8192 --pseudo --skip-infer
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
import types
import weakref
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel import CalibrationConfig
from gptqmodel.looper.awq_processor import (
    AWQProcessor,
    _awq_repair_symmetric_scale,
    _awq_symmetric_bound_flags,
    _awq_symmetric_code_bound,
    _awq_symmetric_decode_dtype,
)
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import FORMAT, AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel_torch.awq import _awq_round_quotient
from gptqmodel_torch.scale_storage import scale_storage_floor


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
    """Expose only the staging method and the config fields it reads."""

    def __init__(self):
        self.qcfg = AWQConfig(bits=4, group_size=128, sym=True, format=FORMAT.GEMM)
        self.pack_weight = None

    _pseudo_quantize_tensor_into = AWQProcessor._pseudo_quantize_tensor_into
    pseudo_quantize_tensor = AWQProcessor.pseudo_quantize_tensor


def _baseline_stage(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
    fmt: FORMAT = FORMAT.GEMM,
    skip_symmetric_bounds: bool = True,
) -> None:
    """The pre-change full-plane symmetric staging path."""

    org_shape = src.shape
    if group_size > 0:
        src_view = src.view(-1, group_size)
        dst_view = dst.view(-1, group_size)
    else:
        src_view = src.reshape(org_shape[0], -1)
        dst_view = dst.reshape(org_shape[0], -1)
    decode_dtype = _awq_symmetric_decode_dtype(dst_view.dtype, fmt)
    max_val = src_view.abs().amax(dim=1, keepdim=True)
    max_int = 2 ** (bits - 1) - 1
    scales = (max_val / max_int).clamp_(min=scale_storage_floor(decode_dtype))
    if not skip_symmetric_bounds:
        scales = _awq_repair_symmetric_scale(scales, max_val, max_int, decode_dtype)
    dst_view.copy_(_awq_round_quotient(src_view, scales))
    if not skip_symmetric_bounds:
        bound = _awq_symmetric_code_bound(scales, max_int, decode_dtype)
        torch.clamp(dst_view, -bound, bound, out=dst_view)
    dst_view.mul_(scales)
    if dst_view.dtype.is_floating_point:
        limits = torch.finfo(dst_view.dtype)
        dst_view.clamp_(limits.min, limits.max)


def _baseline_bound_flags(entries, candidate_abs, margin=0.99):
    """The pre-change full-plane column maximum precheck."""

    flags = [False] * len(entries)
    if candidate_abs is None or not candidate_abs.numel():
        return flags
    pending = {}
    for index, entry in enumerate(entries):
        if entry is None:
            continue
        master, decode_dtype = entry
        if not master.numel():
            continue
        pending.setdefault(master.device, []).append((index, master, decode_dtype))
    for device, group in pending.items():
        candidates = candidate_abs.to(device=device)
        scaled_maxima = []
        for _, master, _ in group:
            column_max = master.detach().abs().amax(dim=0)
            scaled_maxima.append((column_max.unsqueeze(0) * candidates).amax())
        host = torch.stack(scaled_maxima).cpu().tolist()
        for (index, _, decode_dtype), scaled_max in zip(group, host, strict=True):
            limit = float(torch.finfo(decode_dtype).max) * margin
            flags[index] = math.isfinite(scaled_max) and scaled_max <= limit
    return flags


def _baseline_pseudo(weight: torch.Tensor, *, bits: int = 4, group_size: int = 128, fmt: FORMAT = FORMAT.GEMM):
    """The pre-change full-plane ``pseudo_quantize_tensor`` symmetric path."""

    org_w_shape = weight.shape
    input_dtype = weight.dtype
    w = weight.reshape(-1, group_size) if group_size > 0 else weight
    decode_dtype = _awq_symmetric_decode_dtype(input_dtype, fmt)
    max_val = w.abs().amax(dim=1, keepdim=True)
    max_int = 2 ** (bits - 1) - 1
    min_int = -(2 ** (bits - 1))
    scales = (max_val / max_int).to(w.dtype).clamp_(min=scale_storage_floor(decode_dtype))
    scales = _awq_repair_symmetric_scale(scales, max_val, max_int, decode_dtype)
    codes = _awq_round_quotient(w, scales).to(w.dtype)
    bound = _awq_symmetric_code_bound(scales, max_int, decode_dtype)
    codes = torch.maximum(torch.minimum(codes, bound), -bound).clamp_(min_int, max_int)
    staged = codes * scales
    failures = ~torch.isfinite(scales) | torch.isnan(staged)
    failures = failures | ~torch.isfinite(staged.to(decode_dtype))
    assert not bool(failures.any())
    if input_dtype.is_floating_point:
        limits = torch.finfo(input_dtype)
        staged.clamp_(limits.min, limits.max)
    scales = scales.view(org_w_shape[0], -1)
    zeros = torch.full_like(scales, 2 ** (bits - 1))
    return staged.reshape(org_w_shape).to(dtype=input_dtype), scales, zeros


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
    module.bias.copy_(
        torch.randn(module.bias.shape, dtype=torch.float16, device=device, generator=generator) * 0.05
    )
    module.post_init()
    module.eval()
    return module


def _search_fixture(device, width, out_features, rows, dtype):
    torch.manual_seed(20261231)
    layer = nn.Sequential(
        nn.LayerNorm(width, dtype=dtype),
        nn.Linear(width, out_features, bias=False, dtype=dtype),
    ).eval().to(device)
    with torch.no_grad():
        layer[1].weight.normal_(0, 0.1)
    processor = AWQProcessor(
        tokenizer=None,
        qcfg=AWQConfig(placement=PlacementConfig(device=str(device)), group_size=128, sym=True),
        calibration=CalibrationConfig(),
        gptq_model=types.SimpleNamespace(model=layer, rotary_embedding=None),
        model=layer,
    )
    processor.max_chunk_memory = 64 * 1024 * 1024
    processor._quant_batch_size = 1
    x = torch.randn(rows, width, dtype=dtype, device=device)
    return processor, layer, x


def _full_search(device, width, out_features, rows, dtype, repeats):
    processor, layer, x = _search_fixture(device, width, out_features, rows, dtype)
    peaks = []
    times = []
    digest = None
    for _ in range(repeats):
        _sync(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        result = processor._search_best_scale(layer, layer[0], [layer[1]], x)
        _sync(device)
        times.append((time.perf_counter() - start) * 1e3)
        if device.type == "cuda":
            peaks.append(torch.cuda.max_memory_allocated(device) - baseline)
        best_scales, best_loss = result[2], result[3]
        digest = (float(best_scales.float().sum().item()), float(best_loss))
    peak = max(peaks) if peaks else None
    print(
        f"full search width={width} out={out_features} rows={rows} dtype={dtype}: "
        f"median={statistics.median(times):.1f} ms peak={('%.1f MiB' % (peak / 1048576)) if peak else 'n/a'} "
        f"scales_sum={digest[0]:.6f} loss={digest[1]:.9f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--rows", type=int, default=0, help="weight rows; defaults to size")
    parser.add_argument("--dtypes", default="fp16,bf16,fp32")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--infer-rows", default="1,8,512,2048")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--skip-functions", action="store_true")
    parser.add_argument("--pseudo", action="store_true", help="benchmark pseudo_quantize_tensor symmetric staging")
    parser.add_argument("--pseudo-group-size", type=int, default=128)
    parser.add_argument("--full-search", action="store_true")
    parser.add_argument("--search-width", type=int, default=4096)
    parser.add_argument("--search-out", type=int, default=4096)
    parser.add_argument("--search-rows", type=int, default=8)
    parser.add_argument("--search-repeats", type=int, default=5)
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
        f"# device={device} torch={torch.__version__} "
        f"cuda={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'n/a'} "
        f"loadavg={load}"
    )

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    dtypes = [dtype_map[name.strip()] for name in args.dtypes.split(",") if name.strip()]
    rows = args.rows or args.size
    stub = _Stub()

    if not args.skip_functions:
        for dtype in dtypes:
            weight = torch.randn(rows, args.size, dtype=dtype, device=device) * 0.1
            out = torch.empty_like(weight)
            baseline_stage = partial(_baseline_stage, weight, out)
            candidate_stage = partial(
                stub._pseudo_quantize_tensor_into,
                weight, out, bits=4, group_size=-1, sym=True,
                format=FORMAT.GEMM, skip_symmetric_bounds=True,
            )
            base_peak = _peak_bytes(device, (weight, out), baseline_stage)
            cand_peak = _peak_bytes(device, (weight, out), candidate_stage)
            result = ab(
                baseline_stage,
                candidate_stage,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=0.2 if device.type == "cuda" else 0.0,
                sync=lambda: _sync(device),
            )
            print(
                f"symmetric staging {dtype} {rows}x{args.size}: "
                f"peak before={base_peak / 1048576:.2f} MiB after={cand_peak / 1048576:.2f} MiB | "
                f"{format_result('latency', result)}"
            )

            candidates = torch.rand(20, args.size, dtype=dtype, device=device)
            entries = [(weight, torch.float16)]
            baseline_flags = partial(_baseline_bound_flags, entries, candidates)
            candidate_flags = partial(_awq_symmetric_bound_flags, entries, candidates)
            assert baseline_flags() == candidate_flags()
            base_peak = _peak_bytes(device, (weight, candidates), baseline_flags)
            cand_peak = _peak_bytes(device, (weight, candidates), candidate_flags)
            result = ab(
                baseline_flags,
                candidate_flags,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=0.2 if device.type == "cuda" else 0.0,
                sync=lambda: _sync(device),
            )
            print(
                f"bound flags {dtype} {rows}x{args.size}: "
                f"peak before={base_peak / 1048576:.2f} MiB after={cand_peak / 1048576:.2f} MiB | "
                f"{format_result('latency', result)}"
            )
            del weight, out, candidates, entries

    if args.pseudo:
        for dtype in dtypes:
            weight = torch.randn(rows, args.size, dtype=dtype, device=device) * 0.1
            group_size = args.pseudo_group_size
            baseline = partial(_baseline_pseudo, weight, bits=4, group_size=group_size, fmt=FORMAT.GEMM)
            candidate = partial(
                stub.pseudo_quantize_tensor,
                weight, bits=4, group_size=group_size, format=FORMAT.GEMM, sym=True,
            )
            expected = baseline()
            actual = candidate()
            for left, right in zip(expected, actual):
                assert torch.equal(left, right), "pseudo-quantize staging diverged from baseline"
            base_peak = _peak_bytes(device, (weight,), baseline)
            cand_peak = _peak_bytes(device, (weight,), candidate)
            result = ab(
                baseline,
                candidate,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=0.2 if device.type == "cuda" else 0.0,
                sync=lambda: _sync(device),
            )
            print(
                f"pseudo symmetric {dtype} {rows}x{args.size} g={group_size}: "
                f"peak before={base_peak / 1048576:.2f} MiB after={cand_peak / 1048576:.2f} MiB | "
                f"{format_result('latency', result)}"
            )
            del weight

    if args.full_search:
        _full_search(
            device, args.search_width, args.search_out, args.search_rows,
            torch.float16, args.search_repeats,
        )

    if args.skip_infer or device.type != "cuda":
        return 0

    module = _make_module(device)
    for rows in (int(item) for item in args.infer_rows.split(",") if item):
        x = torch.randn(rows, 4096, dtype=torch.float16, device=device)
        with torch.inference_mode():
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
            output = forward()
            checksum = float(output.float().sum().item())
        print(
            f"AwqTorchLinear forward 4096x4096 rows={rows}: "
            f"median={result.baseline.median:.3f} ms noise={result.noise_floor * 100:.1f}% "
            f"checksum={checksum:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
