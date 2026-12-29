#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FP8 forward transient memory and latency.

Usage:
    CUDA_VISIBLE_DEVICES=2 /root/venv/bin/python scripts/bench_fp8_forward_scratch.py --rounds 5

Runs one synthetic payload per scenario. The same command on the pre-change and
changed trees produces the before/after table in
``docs/kernel-scratch-lifecycle.md#fp8-decode-wide-fallback-and-lean-prescale-scratch``.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import threading
import time

import torch

from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear


_MIB = 1024 * 1024


def _kernel(
    out_features: int,
    in_features: int,
    *,
    method: str = "row",
    block: tuple[int, int] | None = None,
    scale: float = 1.0,
    codes: torch.Tensor | None = None,
    per_token: bool = False,
) -> TorchFP8Linear:
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        format="float8_e4m3fn",
        weight_scale_method=method,
        weight_block_size=block,
        activation_quant_method="per_token" if per_token else "none",
        register_buffers=False,
    )
    if codes is None:
        codes = torch.ones((out_features, in_features), dtype=torch.float32)
    module.register_buffer("weight", codes.to(torch.float8_e4m3fn))
    if method == "row":
        shape: tuple[int, ...] = (out_features,)
    elif method == "block":
        br, bc = block
        shape = ((out_features + br - 1) // br, (in_features + bc - 1) // bc)
    else:
        shape = ()
    module.register_buffer(
        "weight_scale_inv", torch.full(shape, scale, dtype=torch.float32)
    )
    module.register_buffer("bias", None)
    module._invalidate_compiled()
    return module.eval()


def _rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def _peak_cuda(fn) -> int:
    out = fn()
    del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    torch.cuda.empty_cache()
    return peak


def _peak_cpu(fn) -> int:
    out = fn()
    del out
    gc.collect()
    peak = [0]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            peak[0] = max(peak[0], _rss_bytes())
            time.sleep(0.001)

    baseline = _rss_bytes()
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        out = fn()
        del out
        gc.collect()
    finally:
        stop.set()
        sampler.join(timeout=1)
    return peak[0] - baseline


def _time_cuda(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _time_cpu(fn, iters: int) -> float:
    for _ in range(2):
        fn()
    samples = []
    for _ in range(iters):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples)


def _build(name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = k = 4096
    if name == "wide_m1":
        codes = torch.zeros((n, k), dtype=torch.float32)
        codes[:, 0], codes[:, 1] = 2.0, -2.0
        module = _kernel(n, k, scale=2.0**-129, codes=codes).to(device)
        x = torch.zeros((1, k), dtype=torch.float16, device=device)
        x[0, 0] = x[0, 1] = 1.0
        return lambda: module(x), "cuda", 20
    if name == "wide_m2048":
        codes = torch.zeros((n, k), dtype=torch.float32)
        codes[:, 0], codes[:, 1] = 2.0, -2.0
        module = _kernel(n, k, scale=2.0**-129, codes=codes).to(device)
        x = torch.randn((2048, k), dtype=torch.float16, device=device)
        return lambda: module(x), "cuda", 5
    if name == "w8a8_block_fp64_m128":
        codes = torch.zeros((n, k), dtype=torch.float32)
        codes[:, 0] = 0.25
        module = _kernel(
            n, k, method="block", block=(128, 128), scale=2.0**-129,
            codes=codes, per_token=True,
        ).to(device)
        module._scaled_mm_hard_disabled = True
        x = torch.ones((128, k), dtype=torch.bfloat16, device=device)
        return lambda: module(x), "cuda", 5
    if name == "nondiv_block_bf16_m1":
        module = _kernel(4097, 4097, method="block", block=(128, 128)).to(device)
        x = torch.randn((1, 4097), dtype=torch.bfloat16, device=device)
        return lambda: module(x), "cuda", 10
    if name == "nondiv_block_fp32_m1":
        module = _kernel(4097, 4097, method="block", block=(128, 128)).to(device)
        x = torch.randn((1, 4097), dtype=torch.float32, device=device)
        return lambda: module(x), "cuda", 10
    if name == "row_fp32_m1":
        module = _kernel(n, k).to(device)
        x = torch.randn((1, k), dtype=torch.float32, device=device)
        return lambda: module(x), "cuda", 10
    if name == "w8a8_block_m128":
        module = _kernel(
            n, k, method="block", block=(128, 128), per_token=True
        ).to(device)
        module._scaled_mm_hard_disabled = True
        x = torch.randn((128, k), dtype=torch.bfloat16, device=device)
        return lambda: module(x), "cuda", 10
    if name == "lean_row_bf16_m2048":
        module = _kernel(n, k).to(device)
        x = torch.randn((2048, k), dtype=torch.bfloat16, device=device)
        return lambda: module(x), "cuda", 10
    if name == "block_decode_m256":
        module = _kernel(n, k, method="block", block=(128, 128)).to(device)
        x = torch.randn((256, k), dtype=torch.bfloat16, device=device)
        return lambda: module(x), "cuda", 10
    if name == "prescale":
        module = _kernel(n, k)
        x = torch.rand((4096, 4096)).to(torch.bfloat16)
        return lambda: module._prescale_lean_activations(x), "cpu", 1
    if name == "cpu_nondiv_dequant":
        module = _kernel(4097, 4097, method="block", block=(128, 128))
        return lambda: module.dequantize_weight(dtype=torch.float32), "cpu", 5
    if name == "cpu_nondiv_forward":
        module = _kernel(4097, 4097, method="block", block=(128, 128))
        x = torch.rand((1, 4097)).to(torch.bfloat16)
        return lambda: module(x)[0], "cpu", 5
    if name == "cpu_row_dequant_fp32":
        module = _kernel(n, k)
        return lambda: module.dequantize_weight(dtype=torch.float32), "cpu", 5
    if name == "cpu_row_dequant_bf16":
        module = _kernel(n, k)
        return lambda: module.dequantize_weight(dtype=torch.bfloat16), "cpu", 5
    raise KeyError(name)


_SCENARIOS = [
    "wide_m1",
    "wide_m2048",
    "w8a8_block_fp64_m128",
    "nondiv_block_bf16_m1",
    "nondiv_block_fp32_m1",
    "row_fp32_m1",
    "w8a8_block_m128",
    "lean_row_bf16_m2048",
    "block_decode_m256",
    "prescale",
    "cpu_nondiv_dequant",
    "cpu_nondiv_forward",
    "cpu_row_dequant_fp32",
    "cpu_row_dequant_bf16",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="*", default=_SCENARIOS)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    for name in args.scenarios:
        fn, device, iters = _build(name)
        if device == "cuda":
            if not torch.cuda.is_available():
                print(json.dumps({"name": name, "skip": "cuda unavailable"}))
                continue
            with torch.inference_mode():
                peak = max(_peak_cuda(fn) for _ in range(args.rounds))
                latency_ms = statistics.median(
                    _time_cuda(fn, iters) for _ in range(args.rounds)
                )
        else:
            if not sys.platform.startswith("linux"):
                print(json.dumps({"name": name, "skip": "RSS requires /proc"}))
                continue
            with torch.inference_mode():
                peak = max(_peak_cpu(fn) for _ in range(args.rounds))
                latency_ms = statistics.median(
                    _time_cpu(fn, iters) for _ in range(args.rounds)
                ) * 1000.0
        print(
            json.dumps(
                {
                    "name": name,
                    "peak_mib": round(peak / _MIB, 2),
                    "ms": round(latency_ms, 3),
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
