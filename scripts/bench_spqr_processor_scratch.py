#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B SpQR processor, replay-diff, and residual forward scratch.

The baseline arms reproduce the pre-change implementation in one process:
``clone_module`` widens the source weight to FP32 before ``fit_spqr_weight``
widens it again; the EoRA diff casts both operands and the result into three
full FP32 planes; and the portable forward calls ``linear`` once per output
row tile without bounding the FP32 output tile by activation rows.

Run from the repository root:

    python -m scripts.bench_spqr_processor_scratch --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
from functools import partial

import torch

from gptqmodel import CalibrationConfig, get_device_thread_pool
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.spqr_processor import SpQRProcessor
from gptqmodel.nn_modules.qlinear.spqr import SpQRLinear
from gptqmodel.quantization.config import SpQRConfig
from gptqmodel.quantization.spqr import fit_spqr_weight
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _drain_warmups() -> None:
    if torch.cuda.is_available():
        get_device_thread_pool().wait()
        torch.cuda.synchronize()


def _peak_bytes(fn) -> int:
    fn()
    _sync()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    _sync()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    torch.cuda.empty_cache()
    return peak


def _workspace_bytes() -> int:
    a = torch.randn(1, 16, device="cuda")
    b = torch.randn(16, 16, device="cuda")
    return _peak_bytes(lambda: torch.mm(a, b))


def _legacy_quantize(task):
    target_device = getattr(task.module, "target_device", None)
    if target_device is None:
        target_device = task.module.weight.device
    target_device = torch.device(target_device)
    weight = task.clone_module(device=target_device)
    return fit_spqr_weight(
        weight,
        hessian=None,
        bits=int(task.qcfg.bits),
        group_size=int(task.qcfg.group_size),
        row_group_size=int(task.qcfg.row_group_size),
        outlier_relative_threshold=float(task.qcfg.outlier_relative_threshold),
        simplified_outliers=bool(task.qcfg.simplified_outliers),
        damp_percent=float(task.qcfg.damp_percent),
        damp_auto_increment=float(task.qcfg.damp_auto_increment),
        layout_version=str(task.qcfg.layout_version),
    )


def _candidate_quantize(task):
    result, _duration, _loss = task.quantize()
    return result


def _legacy_diff(source, target):
    return (
        source.to(dtype=torch.float32)
        - target.to(dtype=torch.float32)
    )


def _candidate_diff(source, target):
    return SpQRProcessor._weight_diff_fp32(source, target)


def _legacy_forward(module: SpQRLinear, x: torch.Tensor) -> torch.Tensor:
    """The pre-change forward (post #12242) without the output-tile row bound."""

    empty = module.empty_linear_output(x)
    if empty is not None:
        return empty
    rows = module.input_rows(x)
    dtype = x.dtype
    rows_per_tile = max(1, module.DECODE_TILE_VALUES // max(1, module.in_features))
    rows_per_chunk = max(1, module.FORWARD_ROW_VALUES // max(1, module.in_features))
    flat_x = x.reshape(rows, module.in_features)
    if rows * module.out_features <= module.FORWARD_FP32_OUTPUT_VALUES:
        flat = flat_x.to(torch.float32)
        out = torch.empty((rows, module.out_features), dtype=torch.float32, device=x.device)
        for start in range(0, module.out_features, rows_per_tile):
            stop = min(start + rows_per_tile, module.out_features)
            weight = module._decoded_rows(start, stop)
            tile = torch.nn.functional.linear(flat, weight)
            out[:, start:stop].copy_(tile)
            del weight, tile
        if module.bias is not None:
            out.add_(module.bias)
        return out.reshape(*x.shape[:-1], module.out_features).to(dtype)
    out = torch.empty((rows, module.out_features), dtype=dtype, device=x.device)
    if rows <= rows_per_chunk:
        flat = flat_x.to(torch.float32)
        for start in range(0, module.out_features, rows_per_tile):
            stop = min(start + rows_per_tile, module.out_features)
            weight = module._decoded_rows(start, stop)
            tile = torch.nn.functional.linear(flat, weight)
            if module.bias is not None:
                tile.add_(module.bias[start:stop])
            out[:, start:stop].copy_(tile)
            del weight, tile
        del flat
    else:
        for start in range(0, module.out_features, rows_per_tile):
            stop = min(start + rows_per_tile, module.out_features)
            weight = module._decoded_rows(start, stop)
            bias_tile = None if module.bias is None else module.bias[start:stop]
            for row_start in range(0, rows, rows_per_chunk):
                row_stop = min(row_start + rows_per_chunk, rows)
                flat = flat_x[row_start:row_stop].to(torch.float32)
                tile = torch.nn.functional.linear(flat, weight)
                if bias_tile is not None:
                    tile.add_(bias_tile)
                out[row_start:row_stop, start:stop].copy_(tile)
                del flat, tile
            del weight
    return out.reshape(*x.shape[:-1], module.out_features)


def _build_task(size: int, dtype: torch.dtype):
    linear = torch.nn.Linear(size, size, bias=True, device="cuda", dtype=dtype)
    generator = torch.Generator(device="cuda").manual_seed(7)
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn((size, size), generator=generator, device="cuda", dtype=dtype)
            * 0.2
        )
        linear.bias.copy_(
            torch.randn((size,), generator=generator, device="cuda", dtype=dtype) * 0.1
        )
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = SpQRProcessor(
        tokenizer=None,
        qcfg=SpQRConfig(simplified_outliers=True),
        calibration=CalibrationConfig(),
    )
    processor.total_calibration_tokens = 4
    processor.preprocess(named)
    task = processor.tasks["proj"]
    task.nsamples = 0
    return linear, named, processor, task


def _build_module(in_features: int, out_features: int, dtype: torch.dtype) -> SpQRLinear:
    generator = torch.Generator(device="cuda").manual_seed(11)
    weight = (
        torch.randn(
            (out_features, in_features),
            generator=generator,
            device="cuda",
            dtype=dtype,
        )
        * 0.2
    )
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    linear = torch.nn.Linear(
        in_features, out_features, bias=True, device="cuda", dtype=dtype
    )
    with torch.no_grad():
        linear.bias.copy_(
            torch.randn((out_features,), generator=generator, device="cuda") * 0.1
        )
    module = SpQRLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        row_group_size=result.row_group_size,
        layout_version=result.layout_version,
        dtype=dtype,
    ).to("cuda")
    module.pack(linear=linear, spqr_result=result)
    module.eval()
    return module


def _payload(result):
    return (
        result.qweight,
        result.group_codes,
        result.ss,
        result.zs,
        result.sz,
        result.zz,
        result.rows,
        result.cols,
        result.vals,
    )


def _report(name, before, after, result):
    print(
        f"{name:38s} {before / _MIB:9.1f} {after / _MIB:9.1f} "
        f"{result.baseline.median:9.3f} {result.candidate.median:9.3f} "
        f"{result.speedup:6.2f}x {result.noise_floor * 100:5.1f}% {result.verdict()}"
    )


def _run_quantize(args, dtype):
    linear, named, processor, task = _build_task(args.quantize_size, dtype)
    baseline = partial(_legacy_quantize, task)
    candidate = partial(_candidate_quantize, task)
    old = baseline()
    new = candidate()
    for old_t, new_t in zip(_payload(old), _payload(new)):
        if not torch.equal(old_t, new_t):
            raise SystemExit("SpQR processor payload arms differ")
    if not torch.equal(old.quantized_weight.to(dtype), new.quantized_weight):
        raise SystemExit("SpQR processor replay arms differ")
    before = _peak_bytes(baseline)
    after = _peak_bytes(candidate)
    result = ab(
        baseline,
        candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=args.warm_gpu_seconds,
        sync=_sync,
    )
    _report(
        f"task.quantize {args.quantize_size}x{args.quantize_size}",
        before,
        after,
        result,
    )
    del linear, named, processor, task, old, new
    torch.cuda.empty_cache()


def _run_diff(args, dtype):
    size = args.diff_size
    generator = torch.Generator(device="cuda").manual_seed(13)
    source = (
        torch.randn((size, size), generator=generator, device="cuda", dtype=dtype)
        * 0.2
    )
    target = (source.float() * 0.9).to(dtype)
    baseline = partial(_legacy_diff, source, target)
    candidate = partial(_candidate_diff, source, target)
    if not torch.equal(baseline(), candidate()):
        raise SystemExit("SpQR weight diff arms differ")
    before = _peak_bytes(baseline)
    after = _peak_bytes(candidate)
    result = ab(
        baseline,
        candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=args.warm_gpu_seconds,
        sync=_sync,
    )
    _report(f"weight diff {size}x{size}", before, after, result)


def _run_forward(args, dtype):
    workspace = _workspace_bytes()
    print(
        f"(forward memory columns are MiB tensor scratch above resident inputs; "
        f"cuBLAS workspace {workspace / _MIB:.1f} MiB excluded)"
    )
    cases = [
        (2048, 2048, [1, 16, 512, 2048]),
        (2048, 512, [8192, 16384]),
        (1024, 4096, [8192]),
        (4096, 1024, [8192]),
    ]
    for out_features, in_features, rows_list in cases:
        module = _build_module(in_features, out_features, dtype)
        for rows in rows_list:
            x = torch.randn((rows, in_features), device="cuda", dtype=dtype)
            with torch.inference_mode():
                baseline = partial(_legacy_forward, module, x)
                candidate = partial(module, x)
                old = baseline()
                new = candidate()
                if not torch.equal(old, new):
                    max_diff = (old.float() - new.float()).abs().max().item()
                    raise SystemExit(
                        f"forward {out_features}x{in_features} M={rows} differs by {max_diff}"
                    )
                before = _peak_bytes(baseline) - workspace
                after = _peak_bytes(candidate) - workspace
                result = ab(
                    baseline,
                    candidate,
                    rounds=args.rounds,
                    iters=args.iters,
                    warmup=args.warmup,
                    warm_gpu_seconds=args.warm_gpu_seconds,
                    sync=_sync,
                )
            _report(
                f"forward {out_features}x{in_features} M={rows}",
                before,
                after,
                result,
            )
            del x, old, new
        del module
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--quantize-size", type=int, default=2048)
    parser.add_argument("--diff-size", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for the peak-allocation measurements")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dtype = _DTYPES[args.dtype]
    _drain_warmups()
    print(f"device={device} torch={torch.__version__} cuda={torch.version.cuda} dtype={args.dtype}")
    print(
        f"{'case':38s} {'before':>9s} {'after':>9s} {'base_ms':>9s} "
        f"{'cand_ms':>9s} {'speedup':>7s} {'noise':>6s} verdict"
    )
    _run_quantize(args, dtype)
    _run_diff(args, dtype)
    _run_forward(args, dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
