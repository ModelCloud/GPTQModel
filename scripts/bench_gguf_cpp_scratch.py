#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GGUF exact-bias / activation-check scratch and latency.

Examples:
    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python scripts/bench_gguf_cpp_scratch.py
    /root/venv/bin/python scripts/bench_gguf_cpp_scratch.py --mode cpu

GPU mode reports ``torch.cuda.max_memory_allocated`` deltas and median
CUDA-event latency for the biased exact fallback of ``GGUFTorchLinear`` and
``GGUFCudaKernel``. CPU mode spawns a fresh process, polls RSS while one
``GGUFCppKernel`` Q8_0 forward runs, then measures median wall latency and the
output hash. Run the same command on the pre-change and post-change trees.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import sys
import threading
import time
import tracemalloc

import numpy as np
import torch

from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel, GGUFCudaKernel


MIB = 1024 * 1024
Q8_0_BLOCK = 32
Q8_0_TYPE_SIZE = 34


def _q8_0_state(out_features: int, in_features: int, *, bias: bool, seed: int = 2026):
    assert in_features % Q8_0_BLOCK == 0
    blocks = in_features // Q8_0_BLOCK
    generator = torch.Generator(device="cpu").manual_seed(seed)
    qweight = torch.empty((out_features, blocks, Q8_0_TYPE_SIZE), dtype=torch.uint8)
    scale = torch.tensor([0.01], dtype=torch.float16).view(torch.uint8)
    qweight[..., :2] = scale
    qweight[..., 2:] = torch.randint(
        0, 256, (out_features, blocks, 32), generator=generator, dtype=torch.uint8
    )
    state = {"qweight": qweight.reshape(out_features, blocks * Q8_0_TYPE_SIZE)}
    if bias:
        state["bias"] = torch.randn(out_features, generator=generator, dtype=torch.float32) * 0.01
    return state


def _hash_tensor(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def _median_ms(samples: list[float]) -> float:
    return statistics.median(samples)


def _measure_gpu(module, x: torch.Tensor, repeats: int) -> dict:
    with torch.inference_mode():
        for _ in range(2):
            module(x)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = module(x)
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated() - baseline

        samples: list[float] = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):
                module(x)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) / 5.0)
    return {
        "peak_mib": peak_bytes / MIB,
        "median_ms": _median_ms(samples),
        "hash": _hash_tensor(output),
    }


def _gpu_mode(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; use --mode cpu")
    torch.manual_seed(0)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    results = []
    for rows in args.rows:
        x = torch.randn(
            rows, args.in_features, dtype=torch.bfloat16, device=device
        )
        for cls in (GGUFTorchLinear, GGUFCudaKernel):
            if cls is GGUFCudaKernel:
                ok, error = GGUFCudaKernel.cached_validate_once()
                if not ok:
                    results.append({"kernel": cls.__name__, "rows": rows, "skip": str(error)})
                    continue
            state = _q8_0_state(
                args.out_features, args.in_features, bias=True
            )
            module = cls(
                bits="q8_0",
                group_size=-1,
                sym=True,
                desc_act=False,
                in_features=args.in_features,
                out_features=args.out_features,
                bias=True,
                register_buffers=True,
            ).eval()
            module.load_state_dict(state, strict=True)
            module = module.to(device)
            metrics = _measure_gpu(module, x, args.repeats)
            results.append({"kernel": cls.__name__, "rows": rows, **metrics})
            del module
            torch.cuda.empty_cache()
    print(json.dumps({"device": str(device), "results": results}, indent=2))


def _cpu_worker(args: argparse.Namespace) -> None:
    import psutil

    rows = args.rows[0]
    state = _q8_0_state(args.out_features, args.in_features, bias=False)
    module = GGUFCppKernel(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=args.in_features,
        out_features=args.out_features,
        bias=False,
        register_buffers=True,
        exact_matmul=False,
    ).eval()
    module.load_state_dict(state, strict=True)
    generator = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn(
        rows, args.in_features, generator=generator, dtype=torch.bfloat16
    )
    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    peak_rss = baseline_rss
    stop = threading.Event()

    def sample_rss() -> None:
        nonlocal peak_rss
        while not stop.is_set():
            peak_rss = max(peak_rss, process.memory_info().rss)
            time.sleep(0.001)

    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    try:
        with torch.inference_mode():
            output = module(x)
    finally:
        stop.set()
        sampler.join(timeout=2.0)
    peak_delta_bytes = max(0, peak_rss - baseline_rss)

    samples: list[float] = []
    with torch.inference_mode():
        for _ in range(2):
            module(x)
        for _ in range(args.repeats):
            start = time.perf_counter()
            module(x)
            samples.append((time.perf_counter() - start) * 1000.0)
    print(
        json.dumps(
            {
                "peak_mib": peak_delta_bytes / MIB,
                "median_ms": _median_ms(samples),
                "hash": _hash_tensor(output),
                "rows": rows,
                "in_features": args.in_features,
                "out_features": args.out_features,
            }
        )
    )


def _cpu_mode(args: argparse.Namespace) -> None:
    for rows in args.rows:
        command = [
            sys.executable,
            __file__,
            "--mode",
            "cpu-worker",
            "--rows",
            str(rows),
            "--in-features",
            str(args.in_features),
            "--out-features",
            str(args.out_features),
            "--repeats",
            str(args.repeats),
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        print(completed.stdout.strip())


def _internal_bf16_mode(args: argparse.Namespace) -> None:
    from gptqmodel.utils import internal_gguf

    rows, columns = args.rows[0], args.in_features
    packed = np.zeros((rows, columns * 2), dtype=np.uint8)
    packed.view(np.uint16)[:] = 0x3F80
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        tensor = internal_gguf.dequantize_to_torch(
            packed,
            internal_gguf.GGMLQuantizationType.BF16,
            device="cpu",
            dtype=torch.float32,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    peak_bytes = max(0, peak - baseline)
    output_hash = _hash_tensor(tensor)
    del tensor

    samples: list[float] = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        tensor = internal_gguf.dequantize_to_torch(
            packed,
            internal_gguf.GGMLQuantizationType.BF16,
            device="cpu",
            dtype=torch.float32,
        )
        samples.append((time.perf_counter() - start) * 1000.0)
        del tensor
    print(
        json.dumps(
            {
                "peak_mib": peak_bytes / MIB,
                "median_ms": _median_ms(samples),
                "hash": output_hash,
                "rows": rows,
                "columns": columns,
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("gpu", "cpu", "cpu-worker", "internal-bf16"),
        default="gpu",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--in-features", type=int, default=2048)
    parser.add_argument("--out-features", type=int, default=8192)
    parser.add_argument("--rows", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.mode == "gpu":
        _gpu_mode(args)
    elif args.mode == "cpu-worker":
        _cpu_worker(args)
    elif args.mode == "internal-bf16":
        _internal_bf16_mode(args)
    else:
        _cpu_mode(args)


if __name__ == "__main__":
    main()
