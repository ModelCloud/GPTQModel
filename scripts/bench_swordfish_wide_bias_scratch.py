# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure transient memory and latency for the Swordfish wide-bias epilogue.

The native Swordfish extension targets Blackwell (SM100/SM103/SM110), which is
not available on the consumer GPUs used for this repository's benchmarks. The
harness therefore substitutes ``swordfish_dequant_dense`` with a call-local
stand-in that allocates the same weight panel a native tile would allocate;
the GEMM, bias add, cast and packed-block column slicing are the real wrapper
code.  Both arms run in one process and alternate order each round.
"""

from __future__ import annotations

import argparse
import gc
import json

import torch

from gptqmodel.nn_modules.qlinear import swordfish as swordfish_module
from gptqmodel.nn_modules.qlinear._numerics import (
    fp32_bias_operand,
    fp32_epilogue_context,
)


BLOCK_N = 64
BLOCK_K = 64


def _packed_weight(in_features, out_features, bits=4):
    words = 512 if bits == 4 else 1024
    return torch.zeros(
        (out_features // BLOCK_N, in_features // BLOCK_K, words),
        dtype=torch.int32,
        device="cuda",
    )


def _scales(in_features, out_features, dtype):
    return torch.empty(
        (in_features // 128, out_features), dtype=dtype, device="cuda"
    ).fill_(0.01)


def _old_arm(x, packed, scales, bias, full_weight, *, bits, in_features, out_features):
    weight = swordfish_module.swordfish_dequant_dense(
        b_packed=packed,
        group_scales=scales,
        group_zps=None,
        num_bits=bits,
        group_size=128,
        size_k=in_features,
        size_n=out_features,
        transpose=False,
    )
    flat_x = x.reshape(-1, x.shape[-1])
    with fp32_epilogue_context(x.device.type):
        output = torch.mm(flat_x, weight, out_dtype=torch.float32)
    del weight
    output.add_(fp32_bias_operand(bias, output.device))
    return output.to(dtype=x.dtype)


def _make_fake_dequant(packed, full_weight):
    kb = packed.shape[1]
    words = packed.shape[2]
    block_bytes = kb * words * packed.element_size()

    def fake_dequant(
        *,
        b_packed,
        group_scales,
        group_zps,
        num_bits,
        group_size,
        size_k,
        size_n,
        transpose=False,
    ):
        offset = b_packed.data_ptr() - packed.data_ptr()
        start_block = offset // block_bytes
        col_start = start_block * BLOCK_N
        return full_weight[:, col_start : col_start + size_n].clone()

    return fake_dequant


def _new_arm(x, packed, scales, bias, full_weight, *, bits, in_features, out_features):
    return swordfish_module._wide_bias_linear(
        x,
        packed,
        scales,
        None,
        bias,
        bits=bits,
        group_size=128,
        in_features=in_features,
        out_features=out_features,
    )


def _measure_peak(run):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak


def _measure_latency(run, iters):
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = run()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
        del out
    samples.sort()
    return samples[len(samples) // 2]


def _bench_shape(rows, in_features, out_features, dtype, rounds, iters):
    packed = _packed_weight(in_features, out_features)
    scales = _scales(in_features, out_features, dtype)
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda")
    full_weight = (
        torch.randn(
            (in_features, out_features), dtype=torch.float32, device="cuda"
        )
        * 0.01
    ).to(dtype)
    x = torch.randn((rows, in_features), dtype=dtype, device="cuda")
    kwargs = {
        "bits": 4,
        "in_features": in_features,
        "out_features": out_features,
    }
    arms = {
        "before": lambda: _old_arm(
            x, packed, scales, bias, full_weight, **kwargs
        ),
        "after": lambda: _new_arm(
            x, packed, scales, bias, full_weight, **kwargs
        ),
    }
    original_dequant = swordfish_module.swordfish_dequant_dense
    swordfish_module.swordfish_dequant_dense = _make_fake_dequant(
        packed, full_weight
    )
    try:
        for run in arms.values():
            run()
        torch.cuda.synchronize()

        results = {name: {"peak": [], "latency": []} for name in arms}
        for round_index in range(rounds):
            order = (
                ("before", "after")
                if round_index % 2 == 0
                else ("after", "before")
            )
            for name in order:
                results[name]["peak"].append(_measure_peak(arms[name]))
                results[name]["latency"].append(_measure_latency(arms[name], iters))
    finally:
        swordfish_module.swordfish_dequant_dense = original_dequant

    summary = {}
    for name, values in results.items():
        peaks = sorted(values["peak"])
        latencies = sorted(values["latency"])
        summary[name] = {
            "peak_mib": round(peaks[len(peaks) // 2] / 1048576, 2),
            "median_ms": round(latencies[len(latencies) // 2], 4),
            "peak_mib_range": [
                round(peaks[0] / 1048576, 2),
                round(peaks[-1] / 1048576, 2),
            ],
            "median_ms_range": [round(latencies[0], 4), round(latencies[-1], 4)],
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    torch.cuda.set_device(torch.device(args.device))
    torch.manual_seed(0)
    dtype = torch.float16
    shapes = [
        ("decode_m1_k4096_n4096", 1, 4096, 4096),
        ("decode_m8_k4096_n4096", 8, 4096, 4096),
        ("decode_m16_k4096_n4096", 16, 4096, 4096),
        ("decode_m1_k14336_n4096", 1, 14336, 4096),
        ("prefill_m2048_k4096_n4096", 2048, 4096, 4096),
        ("prefill_m4096_k4096_n4096", 4096, 4096, 4096),
        ("prefill_m4096_k14336_n4096", 4096, 14336, 4096),
    ]
    output = {}
    for name, rows, in_features, out_features in shapes:
        result = _bench_shape(
            rows,
            in_features,
            out_features,
            dtype,
            args.rounds,
            args.iters,
        )
        output[name] = result
        before = result["before"]
        after = result["after"]
        print(
            f"{name}: before {before['peak_mib']} MiB / "
            f"{before['median_ms']} ms -> after {after['peak_mib']} MiB / "
            f"{after['median_ms']} ms"
        )
        torch.cuda.empty_cache()
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
