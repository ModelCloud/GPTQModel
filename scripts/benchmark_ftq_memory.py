# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FTQ portable-forward peak allocation and latency on CUDA.

Run the same script against a baseline checkout and the candidate checkout to
compare peak allocated bytes and median latency.  The shapes use synthetic
packed weights, so the measurement isolates inference scratch and does not
include encoding time.
"""

import argparse
import gc
import json
import statistics

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.nn_modules.qlinear.ftq import (
    _ROT_IN,
    FTQGroupedLinear,
    FTQLinear,
    FTQModelLinear,
    _iter_stored_rows,
    _signs,
)
from scripts.bench_ab import ab, format_result


def _packed_layer(rows, cols, *, rotated=True, bias=False, rate=32, device="cuda"):
    generator = torch.Generator(device="cpu").manual_seed(1234)
    flags = _ROT_IN if rotated else 0
    row_align = 128 if rotated else 16
    col_align = 128 if rotated else 16
    padded_rows = (rows + row_align - 1) // row_align * row_align
    padded_cols = (cols + col_align - 1) // col_align * col_align
    tiles = (padded_rows // 16) * (padded_cols // 16)
    payload = torch.randint(
        0, 256, (tiles * 4 * rate,), generator=generator, dtype=torch.uint8
    ).to(device)
    scales = torch.ones(padded_rows, dtype=torch.float32, device=device)
    signs = (
        torch.randint(0, 256, (padded_cols // 8,), generator=generator, dtype=torch.uint8).to(device)
        if rotated
        else None
    )
    layer_bias = torch.randn(rows, generator=generator).to(device) if bias else None
    return FTQLinear(
        shape=(rows, cols),
        rate_q3=rate,
        payload=payload,
        scales=scales,
        lut_kind=0,
        fine_delta=0.0,
        flags=flags,
        signs_in=signs,
        bias=layer_bias,
        backend="torch",
    )


def _measure(fn, *, warmup=3, repeats=20):
    for _ in range(warmup):
        result = fn()
        del result
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated() - baseline
    output_bytes = result.nbytes
    del result
    gc.collect()
    torch.cuda.empty_cache()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
        del result
    return {
        "peak_bytes": peak_bytes,
        "output_bytes": output_bytes,
        "peak_ratio": peak_bytes / output_bytes,
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def _old_hadamard(x, block):
    if block == 1:
        return x
    n = x.shape[-1]
    shape = x.shape
    y = x.reshape(-1, n // block, block)
    h = 1
    while h < block:
        y = y.reshape(y.shape[0], y.shape[1], block // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(y.shape[0], y.shape[1], block)
        h *= 2
    return (y * (1.0 / (block**0.5))).reshape(shape)


def _old_linear(activation, stored_rows, columns):
    output = activation.new_empty((*activation.shape[:-1], columns))
    offset = 0
    for rows in stored_rows:
        if offset >= columns:
            break
        chunk = F.linear(activation, rows)
        take = min(chunk.shape[-1], columns - offset)
        output[..., offset : offset + take].copy_(chunk[..., :take])
        offset += take
    if offset != columns:
        raise RuntimeError("baseline FTQ rows did not cover the logical output width")
    return output


@torch.no_grad()
def _baseline_forward(layer, x):
    activation = x
    if layer.signs_in is not None:
        activation = F.pad(x.float(), (0, layer._padded_cols - layer.in_features))
        activation = _old_hadamard(activation * _signs(layer.signs_in), 128)
    activation = F.pad(activation.float(), (0, layer._padded_cols - activation.shape[-1]))
    columns = layer._padded_rows if layer.signs_out is not None else layer.out_features
    output = _old_linear(activation, layer._stored_rows(), columns)
    if layer.signs_out is not None:
        output = _old_hadamard(output, 128) * _signs(layer.signs_out)
        output = output[..., : layer.out_features]
    if layer.bias is not None:
        output = output + layer.bias.float()
    elif layer.signs_out is not None and layer.out_features < layer._padded_rows:
        return output.to(x.dtype, copy=True, memory_format=torch.contiguous_format)
    return output.to(x.dtype)


def _baseline_project(grouped, bank, tokens, scales, lut):
    activation = F.pad(tokens, (0, grouped._padded_cols - tokens.shape[-1]))
    output = _old_linear(
        activation,
        _iter_stored_rows(
            grouped.payload[bank],
            scales[bank],
            lut[bank],
            grouped._rate,
            grouped._effective_fine_delta,
            grouped._padded_cols,
        ),
        grouped.out_features,
    )
    if grouped.bias is not None:
        output = output + grouped.bias[bank].float()
    return output


@torch.no_grad()
def _baseline_grouped(grouped, x, counts):
    scales = grouped._scales_wire.view((torch.float16, torch.float32)[grouped._scale_kind])
    lut = grouped._lut_wire.view(torch.float16) if grouped._lut_kind >= 2 else grouped._lut_wire
    if grouped.signs_in is not None:
        padded = F.pad(x.float(), (0, grouped.signs_in.numel() * 8 - grouped.in_features))
        activation = _old_hadamard(padded * _signs(grouped.signs_in), 128)
    else:
        activation = x
    result = []
    for expert, tokens in enumerate(activation.split(counts)):
        if tokens.shape[0]:
            wide = tokens.float()
            gate = _baseline_project(grouped, expert, wide, scales, lut)
            if grouped._gated:
                gate = F.silu(gate) * _baseline_project(
                    grouped, expert + grouped._experts, wide, scales, lut
                )
            result.append(gate)
    return torch.cat(result).to(x.dtype)


def _run_ab():
    torch.manual_seed(1234)
    m, k, n = 2048, 4096, 8192
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    for rotated, bias in ((True, False), (True, True), (False, True)):
        layer = _packed_layer(n, k, rotated=rotated, bias=bias)
        candidate = layer(x)
        baseline = _baseline_forward(layer, x)
        if not torch.equal(candidate, baseline):
            raise RuntimeError("FTQ baseline and candidate outputs differ")
        result = ab(
            lambda layer=layer, x=x: _baseline_forward(layer, x),
            lambda layer=layer, x=x: layer(x),
            rounds=8,
            iters=3,
            warmup=2,
            warm_gpu_seconds=0.5,
        )
        print(format_result(f"linear rotated={rotated} bias={bias}", result))
        del layer
        torch.cuda.empty_cache()

    m, k, n = 1024, 2048, 4096
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    experts = [_packed_layer(n, k, rotated=True, bias=True) for _ in range(2)]
    grouped = FTQGroupedLinear(experts, backend="torch")
    counts = (m // 2, m // 2)
    if not torch.equal(grouped(x, counts), _baseline_grouped(grouped, x, counts)):
        raise RuntimeError("FTQ grouped baseline and candidate outputs differ")
    result = ab(
        lambda: _baseline_grouped(grouped, x, counts),
        lambda: grouped(x, counts),
        rounds=8,
        iters=3,
        warmup=2,
        warm_gpu_seconds=0.5,
    )
    print(format_result("grouped rotated fp16 bias", result))


def _measure_pack_peak():
    source = nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.float16)
    module = FTQModelLinear(4, 2048, 2048, bias=False, register_buffers=False)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    module.pack_original(source)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--ab", action="store_true")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available() and args.device == "cuda":
        raise SystemExit("CUDA is required for this benchmark")
    if args.ab:
        _run_ab()
        return
    if args.pack:
        peak = _measure_pack_peak()
        if args.json:
            print(json.dumps({"pack_original_2048x2048_fp16": {"peak_bytes": peak}}, indent=2))
        else:
            print(f"pack_original 2048x2048 fp16: peak {peak / 2**20:.1f} MiB")
        return
    device = torch.device(args.device)
    torch.manual_seed(1234)

    results = {}
    m, k, n = 2048, 4096, 8192
    for dtype in (torch.float16, torch.bfloat16):
        x = torch.randn(m, k, device=device, dtype=dtype)
        for bias in (False, True):
            layer = _packed_layer(n, k, rotated=True, bias=bias, device=device)
            key = f"linear_rotated_{str(dtype).split('.')[-1]}_bias{int(bias)}"
            results[key] = _measure(
                lambda layer=layer, x=x: layer(x), warmup=args.warmup, repeats=args.repeats
            )
            del layer
        x = torch.randn(m, k, device=device, dtype=dtype)
        layer = _packed_layer(n, k, rotated=False, bias=True, device=device)
        key = f"linear_plain_{str(dtype).split('.')[-1]}_bias1"
        results[key] = _measure(
            lambda layer=layer, x=x: layer(x), warmup=args.warmup, repeats=args.repeats
        )
        del layer, x
        gc.collect()
        torch.cuda.empty_cache()

    m, k, n = 1024, 2048, 4096
    x = torch.randn(m, k, device=device, dtype=torch.float16)
    experts = [_packed_layer(n, k, rotated=True, bias=True, device=device) for _ in range(2)]
    grouped = FTQGroupedLinear(experts, backend="torch")
    counts = (m // 2, m // 2)
    results["grouped_rotated_fp16_bias1"] = _measure(
        lambda: grouped(x, counts), warmup=args.warmup, repeats=args.repeats
    )

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"device: {torch.cuda.get_device_name(device)}")
        for name, row in results.items():
            print(
                f"{name}: peak {row['peak_bytes'] / 2**20:.1f} MiB "
                f"({row['peak_ratio']:.2f}x output {row['output_bytes'] / 2**20:.1f} MiB), "
                f"median {row['median_ms']:.3f} ms "
                f"[{row['min_ms']:.3f}, {row['max_ms']:.3f}]"
            )


if __name__ == "__main__":
    main()
