#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure SpQR quantization, codec, and forward transient scratch.

The legacy arms keep the pre-change full int64/int32 planes, full-column
variance workspace, and repeated group expansions.  Both arms run in one
process for the codec and forward rows; outputs are checked bitwise before
timing.  ``--fit-only`` measures the quantization arm alone so the same script
can also be pointed at a baseline checkout with ``PYTHONPATH``.

Run from the repository root:

    python -m scripts.bench_spqr_scratch --device cuda:0
    python -m scripts.bench_spqr_scratch --fit-only --fit-size 2048
"""

from __future__ import annotations

import argparse
import gc
from functools import partial

import torch

from gptqmodel.nn_modules.qlinear.spqr import SpQRLinear
from gptqmodel.quantization.spqr import fit_spqr_weight
from gptqmodel.quantization.spqr_codec import (
    SPQR_BITS,
    decode_spqr_rows,
    pack_codes,
)
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def legacy_pack_codes(codes: torch.Tensor, bits: int = SPQR_BITS) -> torch.Tensor:
    rows, columns = int(codes.shape[0]), int(codes.shape[1])
    nbytes = (columns * bits + 7) // 8
    if rows == 0 or columns == 0:
        return torch.zeros((rows, nbytes), dtype=torch.uint8, device=codes.device)
    positions = torch.arange(columns, device=codes.device, dtype=torch.int64) * bits
    work = torch.zeros((rows, nbytes), dtype=torch.int32, device=codes.device)
    for bit in range(bits):
        byte_index = (positions + bit) // 8
        bit_mask = (1 << ((positions + bit) % 8)).to(torch.int32)
        plane = ((codes.to(torch.int64) >> bit) & 1).to(torch.int32)
        work.index_add_(1, byte_index, plane * bit_mask.unsqueeze(0))
    return work.clamp_(0, 255).to(torch.uint8)


def legacy_unpack_codes(packed: torch.Tensor, rows: int, columns: int, bits: int = SPQR_BITS):
    positions = torch.arange(columns, device=packed.device, dtype=torch.int64) * bits
    result = torch.zeros((rows, columns), dtype=torch.int64, device=packed.device)
    for bit in range(bits):
        offset = positions + bit
        plane = (packed[:, offset // 8] >> (offset % 8)) & 1
        result |= plane.to(torch.int64) << bit
    return result


def legacy_unpack_group_codes(packed: torch.Tensor, out_features: int, groups: int):
    rows = int(out_features)
    values = legacy_unpack_codes(packed, rows, groups * 2, bits=SPQR_BITS)
    pair = values.reshape(rows, groups, 2)
    return pair[..., 0].contiguous(), pair[..., 1].contiguous()


def legacy_decode_rows(
    qweight,
    group_codes,
    ss,
    zs,
    sz,
    zz,
    rows,
    cols,
    vals,
    *,
    out_features,
    in_features,
    group_size=16,
    row_group_size=16,
    row_start=0,
    row_stop=None,
    dtype=torch.float64,
):
    if row_stop is None:
        row_stop = out_features
    tile_rows = row_stop - row_start
    device = qweight.device
    if tile_rows == 0:
        return torch.empty((0, in_features), dtype=dtype, device=device)
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    groups = (in_features + group_size - 1) // group_size
    q_codes = legacy_unpack_codes(qweight[row_start:row_stop], tile_rows, in_features, bits=SPQR_BITS)
    s_codes, z_codes = legacy_unpack_group_codes(group_codes[row_start:row_stop], tile_rows, groups)
    global_rows = torch.arange(row_start, row_stop, device=device, dtype=torch.int64)
    row_blocks = global_rows // int(row_group_size)
    ss_rows = ss[row_blocks].to(work_dtype)
    zs_rows = zs[row_blocks].to(work_dtype)
    sz_rows = sz[row_blocks].to(work_dtype)
    zz_rows = zz[row_blocks].to(work_dtype)
    scale = ss_rows * (s_codes.to(work_dtype) - zs_rows)
    zero = sz_rows * (z_codes.to(work_dtype) - zz_rows)
    expanded_scale = scale.repeat_interleave(int(group_size), dim=1)[:, :in_features]
    expanded_zero = zero.repeat_interleave(int(group_size), dim=1)[:, :in_features]
    decoded = expanded_scale * (q_codes.to(work_dtype) - expanded_zero)
    lo = int(rows[row_start].item())
    hi = int(rows[row_stop].item())
    if hi > lo:
        counts = rows[row_start + 1 : row_stop + 1] - rows[row_start:row_stop]
        local_rows = torch.repeat_interleave(
            torch.arange(tile_rows, device=device, dtype=torch.int64),
            counts.to(torch.int64),
        )
        decoded[local_rows, cols[lo:hi].to(torch.int64)] = vals[lo:hi].to(work_dtype)
    return decoded.to(dtype)


def legacy_forward(module: SpQRLinear, x: torch.Tensor) -> torch.Tensor:
    empty = module.empty_linear_output(x)
    if empty is not None:
        return empty
    rows = module.input_rows(x)
    dtype = x.dtype
    rows_per_tile = max(1, module.DECODE_TILE_VALUES // max(1, module.in_features))
    flat = x.reshape(rows, module.in_features).to(torch.float32)
    out = torch.empty((rows, module.out_features), dtype=torch.float32, device=x.device)
    for start in range(0, module.out_features, rows_per_tile):
        stop = min(start + rows_per_tile, module.out_features)
        weight = legacy_decode_rows(
            module.spqr_qweight,
            module.spqr_group_codes,
            module.spqr_ss,
            module.spqr_zs,
            module.spqr_sz,
            module.spqr_zz,
            module.spqr_rows,
            module.spqr_cols,
            module.spqr_vals,
            out_features=module.out_features,
            in_features=module.in_features,
            group_size=module.group_size,
            row_group_size=module.row_group_size,
            row_start=start,
            row_stop=stop,
            dtype=torch.float32,
        )
        tile = torch.nn.functional.linear(flat, weight)
        out[:, start:stop].copy_(tile)
    if module.bias is not None:
        out.add_(module.bias)
    return out.reshape(*x.shape[:-1], module.out_features).to(dtype)


def _peak_bytes(fn) -> int:
    fn()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


def _ab(baseline, candidate, args):
    return ab(
        baseline,
        candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=args.warm_gpu_seconds,
        sync=torch.cuda.synchronize,
    )


def _report(name, before_peak, after_peak, result):
    print(
        f"{name:38s} {before_peak / _MIB:9.1f} {after_peak / _MIB:9.1f} "
        f"{result.baseline.median:9.3f} {result.candidate.median:9.3f} "
        f"{result.speedup:6.2f}x {result.noise_floor * 100:5.1f}% {result.verdict()}"
    )


def _build_layer(in_features: int, out_features: int, device: torch.device, dtype: torch.dtype):
    generator = torch.Generator(device=device).manual_seed(0)
    weight = torch.randn((out_features, in_features), generator=generator, device=device, dtype=dtype) * 0.2
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    linear = torch.nn.Linear(in_features, out_features, bias=True, device=device, dtype=dtype)
    with torch.no_grad():
        linear.bias.copy_(torch.randn(out_features, generator=generator, device=device) * 0.1)
    module = SpQRLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        row_group_size=result.row_group_size,
        layout_version=result.layout_version,
        dtype=dtype,
    ).to(device)
    module.pack(linear=linear, spqr_result=result)
    module.eval()
    return module, result


def _run_fit(args):
    device = torch.device(args.device)
    size = args.fit_size
    generator = torch.Generator(device=device).manual_seed(5)
    weight = torch.randn((size, size), generator=generator, device=device, dtype=torch.float16) * 0.2

    def run():
        return fit_spqr_weight(
            weight,
            hessian=None,
            outlier_relative_threshold=0.2,
            simplified_outliers=True,
        )

    before = _peak_bytes(run)
    timings = []
    for _ in range(args.fit_iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = run()
        end.record()
        torch.cuda.synchronize()
        timings.append(start.elapsed_time(end))
        del output
    timings.sort()
    median_ms = timings[len(timings) // 2]
    print(f"fit_spqr_weight {size}x{size}: peak {before / _MIB:.2f} MiB, median {median_ms:.2f} ms")


def _run(args):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    print(f"device={device} torch={torch.__version__} cuda={torch.version.cuda}")
    print(
        f"{'case':38s} {'before':>9s} {'after':>9s} {'base_ms':>9s} "
        f"{'cand_ms':>9s} {'speedup':>7s} {'noise':>6s} verdict"
    )
    print("(memory columns are MiB peak above resident inputs)")

    _run_fit(args)
    if args.fit_only:
        return

    codes = torch.randint(
        0,
        8,
        (args.layer, args.layer),
        dtype=torch.int64,
        device=device,
        generator=torch.Generator(device=device).manual_seed(3),
    )
    base = partial(legacy_pack_codes, codes, bits=3)
    cand = partial(pack_codes, codes, bits=3)
    if not torch.equal(base(), cand()):
        raise SystemExit("pack_codes arms differ")
    _report(
        f"pack_codes {args.layer}x{args.layer} 3b",
        _peak_bytes(base),
        _peak_bytes(cand),
        _ab(base, cand, args),
    )
    del codes

    module, result = _build_layer(args.layer, args.layer, device, _DTYPES[args.dtype])
    payload = (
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
    tile_rows = min(args.layer, 512)
    base = partial(
        legacy_decode_rows,
        *payload,
        out_features=args.layer,
        in_features=args.layer,
        row_start=0,
        row_stop=tile_rows,
        dtype=torch.float32,
    )
    cand = partial(
        decode_spqr_rows,
        *payload,
        out_features=args.layer,
        in_features=args.layer,
        row_start=0,
        row_stop=tile_rows,
        dtype=torch.float32,
        validate=False,
    )
    if not torch.equal(base(), cand()):
        raise SystemExit("decode_spqr_rows arms differ")
    _report(
        f"decode_spqr_rows tile {tile_rows}x{args.layer}",
        _peak_bytes(base),
        _peak_bytes(cand),
        _ab(base, cand, args),
    )

    dtype = _DTYPES[args.dtype]
    for rows in args.rows:
        x = torch.randn(rows, args.layer, device=device, dtype=dtype)
        with torch.inference_mode():
            base_fn = partial(legacy_forward, module, x)
            cand_fn = partial(module, x)
            if not torch.equal(base_fn(), cand_fn()):
                raise SystemExit(f"forward M={rows} arms differ")
            before = _peak_bytes(base_fn)
            after = _peak_bytes(cand_fn)
            result_ab = _ab(base_fn, cand_fn, args)
        _report(f"spqr_forward M={rows}", before, after, result_ab)
        del x
    del module, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--layer", type=int, default=2048)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8, 16, 512, 2048])
    parser.add_argument("--fit-size", type=int, default=2048)
    parser.add_argument("--fit-iters", type=int, default=3)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for the peak-allocation measurements")
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
