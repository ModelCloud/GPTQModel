#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AllSpark HIP prefill scratch and latency across two trees.

The default matrix covers small, medium, and large prefill batches on the
RDNA4 ``gptqmodel_ext/allspark_hip`` kernel, with no bias, a 16-bit bias, and a
wide FP32 bias. Peak scratch is ``torch.cuda.max_memory_allocated`` minus the
returned output; latency is the median of synchronized HIP-event batches.

Run both trees from one command by passing ``--baseline-root``: the script
re-executes itself in subprocesses with each checkout on ``PYTHONPATH`` so each
tree builds and loads its own JIT extension.

Usage:
    HIP_VISIBLE_DEVICES=0 /opt/venvs/rocm102/bin/python \
        scripts/bench_allspark_hip_native_scratch.py \
        --baseline-root ../allspark_hip_base
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch


DEFAULT_SHAPES = (
    # (K, N, M)
    (4096, 11008, 257),
    (4096, 11008, 1025),
    (4096, 11008, 4096),
    (4096, 11008, 16385),
)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
BIAS_MODES = ("none", "fp16", "fp32")


def _parse_shape(text: str) -> tuple[int, int, int]:
    k, n, m = (int(part) for part in text.split("x"))
    return k, n, m


def _peak_mib(fn) -> tuple[object, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return result, (peak - baseline) / 2**20


def _measure_shape(k: int, n: int, m: int, dtype) -> list[dict]:
    from gptqmodel.utils.allspark_hip import (
        allspark_hip_gemm,
        allspark_hip_repack,
        prewarm_allspark_hip_extension,
    )

    if not prewarm_allspark_hip_extension():
        raise RuntimeError("AllSpark HIP extension failed to build or load")
    gen = torch.Generator(device="cuda").manual_seed(101)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.uint8, generator=gen)
    scales = (torch.rand(n, device="cuda", dtype=torch.float32, generator=gen) * 0.01).to(dtype)
    packed, packed_scales, _ = allspark_hip_repack(codes, scales, n, k)
    a = torch.randn(m, k, device="cuda", dtype=dtype, generator=gen) * 0.02

    rows = []
    for bias_mode in BIAS_MODES:
        if bias_mode == "none":
            bias = None
        elif bias_mode == "fp16":
            bias = torch.randn(n, device="cuda", dtype=dtype, generator=gen) * 0.1
        else:
            bias = torch.randn(n, device="cuda", dtype=torch.float32, generator=gen) * 0.1

        def run():
            return allspark_hip_gemm(a, packed, packed_scales, n, bias=bias)

        for _ in range(3):
            run()
        torch.cuda.synchronize()
        out, peak_mib = _peak_mib(run)
        if not torch.isfinite(out).all():
            raise RuntimeError(f"non-finite output for K={k} N={n} M={m}")
        scratch_mib = peak_mib - out.numel() * out.element_size() / 2**20
        del out

        samples = []
        for _ in range(8):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(4):
                run()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / 4)
        rows.append(
            {
                "k": k,
                "n": n,
                "m": m,
                "bias": bias_mode,
                "dtype": str(dtype).replace("torch.", ""),
                "scratch_mib": round(scratch_mib, 2),
                "latency_ms": round(statistics.median(samples), 4),
            }
        )
    return rows


def _worker(args) -> int:
    if args.repo_root:
        sys.path.insert(0, str(Path(args.repo_root).resolve()))
    import gptqmodel
    import gptqmodel.utils.allspark_hip as hip

    dtype = DTYPES[args.dtype]
    rows = []
    for text in args.shapes:
        k, n, m = _parse_shape(text)
        rows.extend(_measure_shape(k, n, m, dtype))
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "package": gptqmodel.__file__,
                "allspark_hip_file": hip.__file__,
                "rows": rows,
            }
        )
    )
    return 0


def _parse_worker(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError("benchmark worker did not emit JSON")


def _run_worker(
    repo_root: Path,
    args,
    build_root: Path | None = None,
) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root.resolve())
    if build_root is not None:
        env["GPTQMODEL_ALLSPARK_HIP_BUILD_ROOT"] = str(build_root.resolve())
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--dtype",
        args.dtype,
        "--shapes",
        *args.shapes,
    ]
    output = subprocess.run(
        cmd,
        env=env,
        cwd=str(repo_root.resolve()),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return _parse_worker(output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument(
        "--baseline-build-root",
        type=Path,
        default=Path("/tmp/gptqmodel-allspark-hip-baseline-build"),
    )
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp16")
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["x".join(str(v) for v in shape) for shape in DEFAULT_SHAPES],
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print("no CUDA/HIP device visible", file=sys.stderr)
        return 1
    if args.worker:
        return _worker(args)

    candidate_root = Path(__file__).resolve().parents[1]
    candidate = _run_worker(candidate_root, args)
    baseline = None
    if args.baseline_root is not None:
        baseline = _run_worker(args.baseline_root, args, args.baseline_build_root)
        print(f"baseline package: {baseline['package']} allspark_hip: {baseline['allspark_hip_file']}")
    print(f"GPU: {candidate['device']}  dtype={args.dtype}")
    rows = candidate["rows"]
    if baseline is not None:
        print(
            f"{'K':>6} {'N':>6} {'M':>6} {'bias':>5} | "
            f"{'scratch B':>10} {'scratch A':>10} | "
            f"{'ms B':>9} {'ms A':>9} {'ratio':>7}"
        )
        for row, base in zip(rows, baseline["rows"], strict=True):
            ratio = base["latency_ms"] / row["latency_ms"]
            print(
                f"{row['k']:6d} {row['n']:6d} {row['m']:6d} "
                f"{row['bias']:>5} | "
                f"{base['scratch_mib']:10.2f} {row['scratch_mib']:10.2f} | "
                f"{base['latency_ms']:9.3f} {row['latency_ms']:9.3f} "
                f"{ratio:7.3f}"
            )
    else:
        for row in rows:
            print(
                f"{row['k']:6d} {row['n']:6d} {row['m']:6d} "
                f"{row['bias']:>5} | scratch {row['scratch_mib']:8.2f} MiB "
                f"latency {row['latency_ms']:.3f} ms"
            )
    if args.json is not None:
        args.json.write_text(json.dumps({"candidate": candidate, "baseline": baseline}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
