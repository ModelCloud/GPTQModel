# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure residual native CPTC/FITQ forward scratch and latency.

Run the same script on a baseline and candidate checkout to compare the
CPTC native MMA split-K partial workspace. Synthetic packed buffers isolate
forward scratch from encode time.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import struct

import torch

from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear
from gptqmodel.nn_modules.qlinear.fitq import CODE_ORDER, FITQCudaLinear
from gptqmodel.quantization.cptc import CPTC_CODEBOOK_BF16, gaussian_table


def _f32_bits(value: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def _fitq_layer(n: int, k: int, device: str) -> FITQCudaLinear:
    layer = FITQCudaLinear(bits=3, in_features=k, out_features=n, bias=False).to(device)
    generator = torch.Generator(device=device).manual_seed(17)
    layer.fitq_streams.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, layer.fitq_streams.shape,
            generator=generator, dtype=torch.int32, device=device,
        )
    )
    layer.fitq_s_row.copy_(
        torch.full((n,), 0.02, dtype=torch.float16).view(torch.int16).to(device)
    )
    layer.fitq_meta.copy_(
        torch.tensor(
            [CODE_ORDER.index("t3"), k, min(128, n), _f32_bits(1.0)],
            dtype=torch.int32,
            device=device,
        )
    )
    layer.clear_weight_cache()
    return layer


def _cptc_layer(n: int, k: int, device: str, *, yaqa: bool) -> CPTCLinear:
    layer = CPTCLinear(
        4, k, n, bias=False, yaqa=yaqa,
        codebook_format="e2m5" if yaqa else CPTC_CODEBOOK_BF16,
        trellis_depth=16, block_size=128,
    ).to(device)
    generator = torch.Generator(device=device).manual_seed(19)
    layer.cptc_packed.copy_(
        torch.randint(0, 256, layer.cptc_packed.shape, dtype=torch.uint8,
                      generator=generator, device=device)
    )
    if yaqa:
        layer.cptc_table.copy_(gaussian_table(layer.spec, device))
        layer.cptc_scale_bits.copy_(
            torch.full(layer.cptc_scale_bits.shape, 0.01, dtype=torch.float32,
                       device=device).view(torch.int32)
        )
        for name in ("cptc_input_signs", "cptc_output_signs"):
            bits = torch.randint(0, 2, getattr(layer, name).shape, generator=generator,
                                 device=device, dtype=torch.int8)
            getattr(layer, name).copy_(torch.where(bits == 0, 1, -1))
    else:
        layer.cptc_table.copy_(gaussian_table(layer.spec, device).to(torch.bfloat16).view(torch.int16))
    layer.cptc_coeffs.copy_(
        torch.tensor(layer.spec.coefficients(), dtype=torch.int32, device=device)
    )
    layer._validate_loaded_state()
    return layer


def _measure(layer, x, *, warmup: int, repeats: int):
    with torch.inference_mode():
        for _ in range(warmup):
            layer(x)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = layer(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del result
        torch.cuda.empty_cache()
        samples = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            layer(x)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
    return {
        "peak_mib": round(peak / 2**20, 3),
        "median_ms": round(statistics.median(samples), 4),
        "min_ms": round(min(samples), 4),
        "max_ms": round(max(samples), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shape", type=int, nargs=2, default=(4096, 4096))
    parser.add_argument("--cptc-rows", type=int, nargs="+", default=(1, 8, 16, 17))
    parser.add_argument("--fitq-rows", type=int, nargs="+", default=(1, 16, 64, 512, 2048))
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()

    n, k = args.shape
    results = {}
    for rows in args.fitq_rows:
        x = torch.randn(rows, k, dtype=torch.bfloat16, device=args.device)
        layer = _fitq_layer(n, k, args.device)
        results[f"fitq_native_m{rows}"] = _measure(layer, x, warmup=2, repeats=args.repeats)
        gc.collect()
        torch.cuda.empty_cache()
    for yaqa in (False, True):
        label = "cptc_yaqa" if yaqa else "cptc_bf16"
        for rows in args.cptc_rows:
            x = torch.randn(rows, k, dtype=torch.bfloat16, device=args.device)
            layer = _cptc_layer(n, k, args.device, yaqa=yaqa)
            results[f"{label}_m{rows}"] = _measure(layer, x, warmup=2, repeats=args.repeats)
            gc.collect()
            torch.cuda.empty_cache()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
