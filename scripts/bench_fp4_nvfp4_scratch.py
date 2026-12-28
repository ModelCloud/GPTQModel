#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FP4 / NVFP4 transient scratch before and after the bounded rewrite.

Run from the repository root:

    python -m scripts.bench_fp4_nvfp4_scratch

The legacy arm reproduces the pre-change whole-batch encoder and wide
fallback (64 MiB decode tiles, retained product pieces, concatenation and
out-of-place bias) using the current module's decoders.  Both arms run in one
process; latency uses the alternating protocol from ``scripts/bench_ab.py``.
"""

from __future__ import annotations

import argparse

import torch

from gptqmodel.nn_modules.qlinear.fp4 import TorchFP4Linear
from gptqmodel.nn_modules.qlinear.nvfp4 import (
    NVFP4Linear,
    _RoundFP64ToHalf,
)
from gptqmodel.nn_modules.qlinear.w4a_nvfp4 import _encode_nvfp4_rows, nvfp4_input
from gptqmodel.utils.nvfp4_triton import nvfp4_repair_portable_range
from scripts.bench_ab import ab, format_result


_MIB = 1024 * 1024
_LEGACY_TILE_BYTES = 64 * _MIB


def _peak_bytes(fn) -> int:
    output = fn()
    del output
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


def _legacy_nvfp4_input(x: torch.Tensor, global_scale: torch.Tensor):
    return _encode_nvfp4_rows(x, global_scale.float(), "least_squares")


def _legacy_nvfp4_tiled_product(
    module: NVFP4Linear, x: torch.Tensor, bias: torch.Tensor | None, dtype: torch.dtype
) -> torch.Tensor:
    columns = x.shape[-1]
    element_size = 8 if dtype == torch.float64 else 4
    tile_rows = max(1, _LEGACY_TILE_BYTES // max(1, columns * element_size))
    flat_x = x.reshape(-1, columns).to(dtype)
    pieces = [
        torch.mm(
            flat_x,
            module._decode_tile(start, min(module.out_features, start + tile_rows), dtype).t(),
        )
        for start in range(0, module.out_features, tile_rows)
    ]
    output = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
    if bias is not None:
        output = output + bias.to(device=output.device, dtype=dtype)
    return output.reshape(*x.shape[:-1], module.out_features)


def _legacy_nvfp4_wide_forward(
    module: NVFP4Linear, x: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    if module.out_features == 0:
        return x.new_empty((*x.shape[:-1], module.out_features))
    if x.numel() == 0:
        return module.empty_linear_output(x, (module.weight_scale_2, bias))
    compute_dtype = (
        torch.float64
        if x.dtype == torch.float64 or (bias is not None and bias.dtype == torch.float64)
        else torch.float32
    )
    with torch.autocast(device_type=x.device.type, enabled=False):
        output = _legacy_nvfp4_tiled_product(module, x, bias, compute_dtype)
        if compute_dtype == torch.float32:
            if (
                x.device.type == "cuda"
                and module.weight.is_contiguous()
                and module.weight_scale.is_contiguous()
                and (bias is None or bias.device == x.device)
                and not module._needs_differentiable_forward(x)
            ):
                nvfp4_repair_portable_range(
                    x,
                    module.weight,
                    module.weight_scale,
                    module.weight_scale_2,
                    bias,
                    output,
                )
            elif not bool(torch.isfinite(output).all()):
                output = _legacy_nvfp4_tiled_product(module, x, bias, torch.float64)
    if output.dtype == torch.float64 and x.dtype in (torch.float16, torch.bfloat16):
        return _RoundFP64ToHalf.apply(output, x.dtype)
    return output.to(x.dtype)


def _legacy_fp4_wide_forward(
    module: TorchFP4Linear, x: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    compute_dtype = (
        torch.float64
        if x.dtype == torch.float64 or (isinstance(bias, torch.Tensor) and bias.dtype == torch.float64)
        else torch.float32
    )
    if module.weight.dim() != 2:
        from gptqmodel.nn_modules.qlinear._numerics import linear_wide_bias
        from gptqmodel.quantization.dtype import dequantize_f4_e2m1

        weight = dequantize_f4_e2m1(
            module.weight,
            scale=module.weight_scale,
            axis=None,
            target_dtype=compute_dtype,
        )
        return linear_wide_bias(x, weight, bias).to(x.dtype)
    out_features = int(module.weight.shape[0])
    out_shape = x.shape[:-1] + (out_features,)
    if x.numel() == 0 or out_features == 0:
        output = torch.empty(out_shape, dtype=compute_dtype, device=x.device)
    else:
        flat_in = x.shape[-1]
        tile_rows = (
            max(1, _LEGACY_TILE_BYTES // max(1, flat_in * 4))
            if module._block_scaled_tiles()
            else out_features
        )
        with torch.autocast(device_type=x.device.type, enabled=False):
            flat_x = x.reshape(-1, flat_in).to(compute_dtype)
            pieces = [
                torch.mm(
                    flat_x,
                    module._wide_weight_tile(start, stop).to(compute_dtype).t(),
                )
                for start, stop in (
                    (start, min(out_features, start + tile_rows))
                    for start in range(0, out_features, tile_rows)
                )
            ]
            output = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
            output = output.reshape(out_shape)
            if isinstance(bias, torch.Tensor):
                output = output + bias.to(device=output.device, dtype=compute_dtype)
    return output.to(x.dtype)


def _run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for the peak-allocation measurements")
    torch.manual_seed(7)

    rows, width = args.rows, args.width
    activation = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
    global_scale = torch.tensor(0.01, device="cuda")

    legacy_peak = _peak_bytes(lambda: _legacy_nvfp4_input(activation, global_scale))
    candidate_peak = _peak_bytes(lambda: nvfp4_input(activation, global_scale))
    print(
        f"nvfp4_input {rows}x{width} BF16: "
        f"before {legacy_peak / _MIB:.1f} MiB, after {candidate_peak / _MIB:.1f} MiB"
    )
    result = ab(
        lambda: _legacy_nvfp4_input(activation, global_scale),
        lambda: nvfp4_input(activation, global_scale),
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=1.0,
    )
    print(format_result("nvfp4_input latency", result))
    activation = None
    torch.cuda.empty_cache()

    n, k, m = args.out_features, args.in_features, args.tokens
    nvfp4 = NVFP4Linear(
        bits=4,
        in_features=k,
        out_features=n,
        bias=True,
        register_buffers=True,
        dtype=torch.bfloat16,
        bias_dtype=torch.float32,
    ).to("cuda")
    nvfp4.weight.copy_(torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8))
    nvfp4.weight_scale.copy_(
        torch.randint(0, 127, (n, k // 16), device="cuda", dtype=torch.uint8)
    )
    nvfp4.weight_scale_2.fill_(0.01)
    nvfp4.bias.zero_()
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")

    legacy_peak = _peak_bytes(lambda: _legacy_nvfp4_wide_forward(nvfp4, x, nvfp4.bias))
    candidate_peak = _peak_bytes(lambda: nvfp4._wide_forward(x, nvfp4.bias))
    print(
        f"NVFP4 wide {m}x{k}->{n} BF16: "
        f"before {legacy_peak / _MIB:.1f} MiB, after {candidate_peak / _MIB:.1f} MiB"
    )
    result = ab(
        lambda: _legacy_nvfp4_wide_forward(nvfp4, x, nvfp4.bias),
        lambda: nvfp4._wide_forward(x, nvfp4.bias),
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=0.0,
    )
    print(format_result("NVFP4 wide latency", result))
    nvfp4 = None
    torch.cuda.empty_cache()

    weight = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(0, 127, (n, k // 16), device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    bias = torch.zeros(n, dtype=torch.float32, device="cuda")
    fp4 = TorchFP4Linear(
        in_features=k,
        out_features=n,
        weight=weight,
        weight_scale=scales,
        weight_block_size=16,
        orig_dtype=torch.bfloat16,
        bias=bias,
    )

    legacy_peak = _peak_bytes(lambda: _legacy_fp4_wide_forward(fp4, x, fp4.bias))
    candidate_peak = _peak_bytes(lambda: fp4._wide_forward(x, fp4.bias))
    print(
        f"FP4 wide {m}x{k}->{n} BF16: "
        f"before {legacy_peak / _MIB:.1f} MiB, after {candidate_peak / _MIB:.1f} MiB"
    )
    result = ab(
        lambda: _legacy_fp4_wide_forward(fp4, x, fp4.bias),
        lambda: fp4._wide_forward(x, fp4.bias),
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=0.0,
    )
    print(format_result("FP4 wide latency", result))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--out-features", type=int, default=14336)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    _run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
