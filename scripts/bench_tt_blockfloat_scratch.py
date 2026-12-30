#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Tenstorrent block-float forward scratch and latency across two trees.

GPU rows report the reserved bytes in the extension's private CUDA scratch
pool (measured with ``cudaMemGetInfo`` minus PyTorch's own reserved delta) and
the median synchronized CUDA-event latency.  CPU rows report the profiler's
peak live allocation and wall-clock latency.

Run the current tree:

    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_tt_blockfloat_scratch.py

Compare against an unmodified baseline checkout in one command:

    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_tt_blockfloat_scratch.py \
        --baseline-root ../tt_blockfloat_base
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


DEFAULT_SHAPES = (
    # mode, m, n, k
    ("cublas", 1, 4096, 4096),
    ("cublas", 16, 4096, 4096),
    ("cublas", 512, 4096, 4096),
    ("cublas", 2048, 4096, 4096),
    ("cublas", 4096, 4096, 4096),
    ("cublas", 8192, 4096, 4096),
    ("cublas", 2048, 14336, 4096),
    ("fallback", 512, 4096, 4096),
    (
        "fallback",
        2048,
        4096,
        4096,
    ),
    ("fallback", 512, 14336, 4096),
    (
        "cpu",
        1,
        4096,
        4096,
    ),
    ("cpu", 16, 4096, 4096),
    ("cpu", 128, 4096, 4096),
)


def _worker(args) -> dict:
    if args.tree_root:
        sys.path.insert(0, str(Path(args.tree_root).resolve()))
    import torch

    from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
    from gptqmodel.utils import tt_blockfloat_cuda as bf_cuda
    from gptqmodel.utils.backend import BACKEND
    from gptqmodel.utils.kernel import KernelConfig, configure_kernel

    m, n, k = args.m, args.n, args.k
    dtype = getattr(torch, args.dtype)

    if args.mode == "cpu":
        # Keep the CPU GEMM on a fixed small pool; a shared 320-core host
        # otherwise oversubscribes BLAS threads and swamps the comparison.
        torch.set_num_threads(8)
        torch.manual_seed(4)
        layer = TTBlockfloatLinear(
            bits=4,
            in_features=k,
            out_features=n,
            bias=True,
            backend=BACKEND.TT_BLOCKFLOAT,
            dtype=dtype,
        )
        codes = torch.randint(0, 256, (n * k // 2,), dtype=torch.uint8)
        exponents = torch.zeros((n, k // 16), dtype=torch.int8)
        layer.set_packed_state(codes, exponents)
        layer.bias.zero_()
        layer.eval()
        x = torch.randn((m, k), dtype=dtype)
        with torch.inference_mode():
            layer(x)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU],
                profile_memory=True,
            ) as prof:
                layer(x)
        path = tempfile.mktemp(suffix=".json")
        try:
            prof.export_chrome_trace(path)
            with open(path, encoding="utf-8") as handle:
                trace = json.load(handle)
        finally:
            if os.path.exists(path):
                os.unlink(path)
        allocated = [
            event["args"]["Total Allocated"]
            for event in trace["traceEvents"]
            if event.get("name") == "[memory]" and "Total Allocated" in event.get("args", {})
        ]
        peak_mib = (max(allocated) - allocated[0]) / 2**20
        samples = []
        with torch.inference_mode():
            for _ in range(3):
                start = time.perf_counter()
                layer(x)
                samples.append((time.perf_counter() - start) * 1000)
        return {
            "mode": "cpu",
            "m": m,
            "n": n,
            "k": k,
            "scratch_mib": round(peak_mib, 2),
            "latency_ms": round(statistics.median(samples), 4),
        }

    import ctypes

    configure_kernel(KernelConfig(blockfloat_cublas=args.mode == "cublas"))
    runtime = ctypes.CDLL("libcudart.so.13")
    runtime.cudaMemGetInfo.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]

    def free_bytes():
        free = ctypes.c_size_t()
        total = ctypes.c_size_t()
        status = runtime.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
        assert status == 0, status
        return free.value

    torch.cuda.init()
    torch.cuda.synchronize()
    codes = torch.full((n * k // 2,), 0x88, dtype=torch.uint8, device="cuda")
    exponents = torch.zeros((n * (k // 16),), dtype=torch.int8, device="cuda")
    x = torch.ones((m, k), dtype=dtype, device="cuda")
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    reserved_before = torch.cuda.memory_reserved()
    free_before = free_bytes()
    out = bf_cuda.linear(x, codes, exponents, 4)
    torch.cuda.synchronize()
    del out
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    reserved_after = torch.cuda.memory_reserved()
    free_after = free_bytes()
    scratch_mib = ((free_before - free_after) - (reserved_after - reserved_before)) / 2**20

    for _ in range(3):
        bf_cuda.linear(x, codes, exponents, 4)
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            bf_cuda.linear(x, codes, exponents, 4)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 10)
    return {
        "mode": args.mode,
        "m": m,
        "n": n,
        "k": k,
        "scratch_mib": round(scratch_mib, 2),
        "latency_ms": round(statistics.median(samples), 4),
    }


def _run_worker(
    tree_root: Path,
    mode: str,
    m: int,
    n: int,
    k: int,
    dtype: str,
    gpu_uuid: str | None,
    build_root: str | None,
) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree_root)
    if gpu_uuid:
        env["CUDA_VISIBLE_DEVICES"] = f"GPU-{gpu_uuid}"
    if build_root:
        env["GPTQMODEL_BLOCKFLOAT_BUILD_ROOT"] = build_root
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--tree-root",
        str(tree_root),
        "--mode",
        mode,
        "--m",
        str(m),
        "--n",
        str(n),
        "--k",
        str(k),
        "--dtype",
        dtype,
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    for line in proc.stdout.splitlines():
        if line.startswith("WORKER_JSON="):
            return json.loads(line[len("WORKER_JSON=") :])
    raise RuntimeError(f"worker produced no result: {proc.stdout}\n{proc.stderr}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--tree-root", default="", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("cublas", "fallback", "cpu"))
    parser.add_argument("--m", type=int)
    parser.add_argument("--n", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--baseline-root", default=None)
    parser.add_argument("--baseline-build-root", default=None)
    parser.add_argument(
        "--shapes",
        nargs="*",
        default=None,
        help="Override the matrix with mode:m:n:k entries",
    )
    args = parser.parse_args()

    if args.worker:
        result = _worker(args)
        print("WORKER_JSON=" + json.dumps(result))
        return 0

    shapes = []
    if args.shapes:
        for entry in args.shapes:
            mode, m, n, k = entry.split(":")
            shapes.append((mode, int(m), int(n), int(k)))
    else:
        shapes = list(DEFAULT_SHAPES)

    import torch

    gpu_uuid = None
    if torch.cuda.is_available():
        torch.cuda.init()
        gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)

    current_root = Path(__file__).resolve().parents[1]
    trees = [("candidate", current_root, None)]
    if args.baseline_root:
        baseline_root = Path(args.baseline_root).resolve()
        baseline_build = args.baseline_build_root or str(Path.home() / ".cache/gptqmodel/tt_blockfloat_bench_baseline")
        trees.append(("baseline", baseline_root, baseline_build))

    rows = []
    for mode, m, n, k in shapes:
        row = {"mode": mode, "m": m, "n": n, "k": k}
        for label, tree_root, build_root in trees:
            result = _run_worker(
                tree_root,
                mode,
                m,
                n,
                k,
                "bfloat16",
                gpu_uuid if mode != "cpu" else None,
                build_root,
            )
            row[label] = result
        rows.append(row)

    print(
        json.dumps(
            {
                "device": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
                "rows": rows,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
