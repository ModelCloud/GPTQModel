#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AllSpark CUDA transient scratch and latency across two trees.

The default matrix covers the split-K workspace boundary (M=1024), the cuBLAS
fallback on Blackwell (M=2048) and the large-M prefill path (M=16385).  Peak
memory is ``torch.cuda.max_memory_allocated`` minus the returned output; latency
is the median of synchronized CUDA-event batches.

Run both trees from one command by passing ``--baseline-root``: the script
re-executes itself in a subprocess with that checkout on ``sys.path`` so each
tree builds and loads its own JIT extension.  Without a baseline root it only
measures the current checkout.

Usage:
    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_allspark_native_scratch.py --baseline-root ../allspark_base
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch


DEFAULT_SHAPES = (
    # (K, N, M, group_size)
    (4096, 11008, 1024, -1),
    (4096, 11008, 2048, -1),
    (4096, 11008, 16385, -1),
    (4096, 4096, 16385, -1),
    (4096, 11008, 2048, 128),
)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def _parse_shape(text: str):
    k, n, m, group = (int(part) for part in text.split("x"))
    return k, n, m, group


def _measure_shape(k: int, n: int, m: int, group_size: int, dtype) -> dict:
    from gptqmodel.utils.allspark import (
        allspark_gemm,
        allspark_repack,
        prewarm_allspark_extension,
    )

    if not prewarm_allspark_extension():
        raise RuntimeError("AllSpark extension failed to build or load")
    groups = 1 if group_size in (-1, k) else k // group_size
    codes = torch.randint(0, 256, (k, n), dtype=torch.int32, device="cuda")
    scales = (
        torch.rand((groups, n), dtype=torch.float32, device="cuda") * 0.01
    ).to(dtype)
    packed, packed_scales, _ = allspark_repack(
        codes.to(torch.uint8), scales, n, k, group_size=group_size
    )
    a = torch.randn(m, k, dtype=dtype, device="cuda") * 0.02

    def run():
        return allspark_gemm(
            a, packed, packed_scales, n, group_size=group_size
        )

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    out_mb = out.numel() * out.element_size() / 2**20
    scratch_mb = (peak - baseline) / 2**20 - out_mb
    del out

    samples = []
    for _ in range(8):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 10)
    return {
        "k": k,
        "n": n,
        "m": m,
        "group_size": group_size,
        "dtype": str(dtype).replace("torch.", ""),
        "scratch_mib": round(scratch_mb, 2),
        "latency_ms": round(statistics.median(samples), 4),
    }


def _worker(args) -> int:
    if args.repo_root:
        sys.path.insert(0, str(Path(args.repo_root).resolve()))
    import gptqmodel
    import gptqmodel.utils.allspark as allspark_module
    dtype = DTYPES[args.dtype]
    rows = [
        _measure_shape(k, n, m, group_size, dtype)
        for k, n, m, group_size in (
            _parse_shape(text) for text in args.shapes
        )
    ]
    print(json.dumps({
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "package": gptqmodel.__file__,
        "allspark_file": allspark_module.__file__,
        "build_root": str(allspark_module._ALLSPARK_EXTENSION.build_root()),
        "rows": rows,
    }))
    return 0


def _run_worker(repo_root: Path | None, args) -> dict:
    if repo_root is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        if args.repo_root:
            sys.path.insert(0, str(Path(args.repo_root).resolve()))
        dtype = DTYPES[args.dtype]
        rows = [
            _measure_shape(k, n, m, group_size, dtype)
            for k, n, m, group_size in (
                _parse_shape(text) for text in args.shapes
            )
        ]
        return {"device": torch.cuda.get_device_name(0), "rows": rows}
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(repo_root).resolve())
    # Pin the child to the exact GPU the parent measured on.  Importing
    # gptqmodel sets CUDA_DEVICE_ORDER=PCI_BUS_ID after CUDA was initialized,
    # so an inherited ordinal would select a different physical device in the
    # child than in the parent.
    env["CUDA_VISIBLE_DEVICES"] = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    # Shared-host JIT caches can hold a binary compiled from another checkout
    # whose fingerprint collides for identical sources.  Give the baseline arm
    # its own build root so the comparison is unambiguous.
    env["GPTQMODEL_ALLSPARK_BUILD_ROOT"] = str(
        Path(args.baseline_build_root).resolve()
    )
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--worker",
        "--dtype", args.dtype, "--shapes", *args.shapes,
    ]
    output = subprocess.run(
        cmd, env=env, cwd=str(Path(repo_root).resolve()), check=True,
        capture_output=True, text=True
    ).stdout
    return json.loads(output.strip().splitlines()[-1])


def _self_check(args) -> int:
    try:
        from scripts.bench_ab import self_check
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from scripts.bench_ab import self_check
    result = self_check(
        lambda: torch.matmul(
            torch.randn(2048, 2048, dtype=torch.float16, device="cuda"),
            torch.randn(2048, 2048, dtype=torch.float16, device="cuda"),
        ),
        rounds=args.rounds, iters=args.iters,
    )
    print(f"A/A control noise {result.noise_floor * 100:.1f}% {result.verdict()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument(
        "--baseline-build-root",
        type=Path,
        default=Path("/tmp/gptqmodel-allspark-baseline-build"),
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp16")
    parser.add_argument("--shapes", nargs="+", default=[
        "x".join(str(v) for v in shape) for shape in DEFAULT_SHAPES
    ])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print("no CUDA device visible", file=sys.stderr)
        return 1
    if args.worker:
        return _worker(args)
    if args.self_check:
        return _self_check(args)

    candidate = _run_worker(None, args)
    rows = [{"candidate": row} for row in candidate["rows"]]
    if args.baseline_root is not None:
        baseline = _run_worker(args.baseline_root, args)
        print(
            f"baseline capability: {baseline.get('capability')} "
            f"baseline package: {baseline.get('package')} "
            f"allspark: {baseline.get('allspark_file')} "
            f"build_root: {baseline.get('build_root')}"
        )
        for row, base in zip(rows, baseline["rows"], strict=True):
            row["baseline"] = base
    print(f"GPU: {candidate['device']}  dtype={args.dtype}")
    if args.baseline_root is not None:
        print(f"{'K':>6} {'N':>6} {'M':>6} {'G':>4} | "
              f"{'scratch B':>9} {'scratch A':>9} | "
              f"{'ms B':>8} {'ms A':>8} {'ratio':>6}")
        for row in rows:
            b, a = row["baseline"], row["candidate"]
            ratio = b["latency_ms"] / a["latency_ms"]
            print(
                f"{a['k']:6d} {a['n']:6d} {a['m']:6d} {a['group_size']:4d} | "
                f"{b['scratch_mib']:9.1f} {a['scratch_mib']:9.1f} | "
                f"{b['latency_ms']:8.3f} {a['latency_ms']:8.3f} {ratio:6.3f}"
            )
    else:
        for row in rows:
            a = row["candidate"]
            print(
                f"K={a['k']} N={a['n']} M={a['m']} G={a['group_size']} "
                f"scratch={a['scratch_mib']:.1f} MiB latency={a['latency_ms']:.3f} ms"
            )
    if args.json:
        args.json.write_text(json.dumps({"candidate": candidate, "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
