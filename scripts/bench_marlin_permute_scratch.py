#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Marlin activation-order permutation scratch and latency across trees.

The default matrix spans decode rows, the 1024-row permutation cap boundary and
large prefill batches on square and wide Marlin layers.  Peak memory is the
``torch.cuda.max_memory_allocated`` delta of one GEMM call minus the returned
output; latency is the median GPU-event span of batched calls.

With ``--baseline-root`` the script alternates baseline and candidate worker
subprocesses round by round so both trees run on the same GPU back to back.
Each worker loads its own checkout; the baseline may use a separate build root
to keep JIT caches unambiguous.

Usage:
    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_marlin_permute_scratch.py \
        --baseline-root ../marlin_base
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
    # (K, N, M)
    (4096, 4096, 1),
    (4096, 4096, 8),
    (4096, 4096, 16),
    (4096, 4096, 2048),
    (4096, 4096, 2049),
    (4096, 4096, 4096),
    (4096, 4096, 8192),
    (4096, 11008, 2048),
    (4096, 11008, 8192),
    (14336, 4096, 2048),
    (14336, 4096, 4096),
)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _parse_shape(text: str):
    k, n, m = (int(part) for part in text.split("x"))
    return k, n, m


def _measure_shape(k, n, m, dtype, iters, warmup):
    from gptqmodel.utils import marlin as marlin_utils
    from scripts.marlin_scratch_fixture import gemm_arguments, make_layer

    layer, dense, _ = make_layer(
        "gptq", dtype, k=k, n=n, act_order=True, bias=False
    )
    del dense
    generator = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(m, k, device="cuda", dtype=dtype, generator=generator)
    x = x / (k ** 0.5)
    args = gemm_arguments(layer, x, fp32=True)
    try:
        c_count, a_count = marlin_utils.marlin_scratch_sizes(
            args["a"], m, k, True, True, size_n=n
        )
    except TypeError:
        # Older baseline trees do not accept the output width.
        c_count, a_count = marlin_utils.marlin_scratch_sizes(
            args["a"], m, k, True, True
        )
    for _ in range(2):
        out = marlin_utils.gptq_marlin_gemm(**args)
        del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = marlin_utils.gptq_marlin_gemm(**args)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    output_bytes = out.numel() * out.element_size()
    del out
    torch.cuda.empty_cache()

    for _ in range(warmup):
        out = marlin_utils.gptq_marlin_gemm(**args)
        del out
    torch.cuda.synchronize()
    samples = []
    for _ in range(8):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            out = marlin_utils.gptq_marlin_gemm(**args)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iters)
        del out
    return {
        "k": k,
        "n": n,
        "m": m,
        "dtype": str(dtype).replace("torch.", ""),
        "c_tmp_mib": round(c_count * 4 / 2**20, 2),
        "a_tmp_mib": round(a_count * x.element_size() / 2**20, 2),
        "peak_mib": round(peak / 2**20, 2),
        "scratch_mib": round((peak - output_bytes) / 2**20, 2),
        "latency_ms": round(statistics.median(samples), 4),
    }


def _worker(args):
    repo_root = Path(args.repo_root).resolve() if args.repo_root else ROOT
    sys.path.insert(0, str(repo_root))
    import gptqmodel
    from gptqmodel.utils import marlin as marlin_module

    dtype = DTYPES[args.dtype]
    rows = [
        _measure_shape(k, n, m, dtype, args.iters, args.warmup)
        for k, n, m in (_parse_shape(text) for text in args.shapes)
    ]
    extension = (
        marlin_module._MARLIN_BF16_TORCH_OPS_EXTENSION
        if dtype == torch.bfloat16
        else marlin_module._MARLIN_FP16_TORCH_OPS_EXTENSION
    )
    print(json.dumps({
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "package": gptqmodel.__file__,
        "build_root": str(extension.build_root()),
        "rows": rows,
    }))
    return 0


def _run_worker(repo_root, args, build_root=None):
    root = Path(repo_root).resolve()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    if build_root is not None:
        env_name = (
            "GPTQMODEL_MARLIN_BF16_BUILD_ROOT"
            if args.dtype == "bf16"
            else "GPTQMODEL_MARLIN_FP16_BUILD_ROOT"
        )
        env[env_name] = str(Path(build_root).resolve())
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--worker",
        "--repo-root", str(root), "--dtype", args.dtype,
        "--shapes", *args.shapes, "--iters", str(args.iters),
        "--warmup", str(args.warmup),
    ]
    completed = subprocess.run(
        cmd, env=env, cwd=str(root), check=True,
        capture_output=True, text=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _self_check(args):
    from scripts.bench_ab import self_check

    a = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    b = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    result = self_check(
        lambda: a @ b, rounds=args.rounds, iters=args.iters,
    )
    print(f"A/A control noise {result.noise_floor * 100:.1f}% {result.verdict()}")
    return 0


def _iqr_ratio(samples):
    if len(samples) < 4:
        return 0.0
    ordered = sorted(samples)
    quartiles = statistics.quantiles(ordered, n=4, method="inclusive")
    median = statistics.median(ordered)
    return (quartiles[2] - quartiles[0]) / median


def _summarize(rows):
    latencies = [row["latency_ms"] for row in rows]
    return {
        "scratch_mib": statistics.median(row["scratch_mib"] for row in rows),
        "peak_mib": statistics.median(row["peak_mib"] for row in rows),
        "a_tmp_mib": rows[0]["a_tmp_mib"],
        "latency_ms": statistics.median(latencies),
        "latency_samples": latencies,
        "iqr_ratio": _iqr_ratio(latencies),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--baseline-build-root", type=Path, default=None)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp16")
    parser.add_argument(
        "--shapes", nargs="+",
        default=["x".join(str(v) for v in shape) for shape in DEFAULT_SHAPES],
    )
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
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
    if args.rounds < 4:
        parser.error("--rounds must be at least 4 to estimate noise")

    candidate_root = args.repo_root or ROOT
    shapes = [tuple(int(part) for part in text.split("x")) for text in args.shapes]
    if args.baseline_root is None:
        data = _run_worker(candidate_root, args)
        print(f"GPU: {data['device']}  dtype={args.dtype}")
        for row in data["rows"]:
            print(
                f"K={row['k']} N={row['n']} M={row['m']} "
                f"scratch={row['scratch_mib']:.2f} MiB "
                f"a_tmp={row['a_tmp_mib']:.2f} MiB "
                f"latency={row['latency_ms']:.4f} ms"
            )
        if args.json:
            args.json.write_text(json.dumps(data, indent=2))
        return 0

    collected = {
        "baseline": {shape: [] for shape in shapes},
        "candidate": {shape: [] for shape in shapes},
    }
    metadata = {}
    for round_index in range(args.rounds):
        order = (
            ("baseline", "candidate")
            if round_index % 2 == 0
            else ("candidate", "baseline")
        )
        for arm in order:
            if arm == "baseline":
                data = _run_worker(
                    args.baseline_root, args, args.baseline_build_root
                )
            else:
                data = _run_worker(candidate_root, args)
            if round_index == 0:
                metadata[arm] = {
                    key: data[key]
                    for key in ("device", "capability", "package", "build_root")
                }
            for row in data["rows"]:
                key = (row["k"], row["n"], row["m"])
                collected[arm][key].append(row)

    print(
        f"GPU: {metadata['candidate']['device']}  dtype={args.dtype}  "
        f"rounds={args.rounds}  iters={args.iters}"
    )
    print(
        f"baseline package: {metadata['baseline']['package']}  "
        f"build_root: {metadata['baseline']['build_root']}"
    )
    print(
        f"candidate package: {metadata['candidate']['package']}  "
        f"build_root: {metadata['candidate']['build_root']}"
    )
    print(
        f"{'K':>6} {'N':>6} {'M':>6} | {'scratch B':>9} {'scratch A':>9} | "
        f"{'a_tmp B':>8} {'a_tmp A':>8} | {'ms B':>8} {'ms A':>8} "
        f"{'ratio':>6} {'noise':>6} {'verdict':>12}"
    )
    summary = []
    for shape in shapes:
        b = _summarize(collected["baseline"][shape])
        a = _summarize(collected["candidate"][shape])
        ratio = b["latency_ms"] / a["latency_ms"]
        noise = max(b["iqr_ratio"], a["iqr_ratio"], 0.03)
        effect = max(ratio, 1.0 / ratio) - 1.0 > noise
        verdict = "effect" if effect else "within noise"
        print(
            f"{shape[0]:6d} {shape[1]:6d} {shape[2]:6d} | "
            f"{b['scratch_mib']:9.2f} {a['scratch_mib']:9.2f} | "
            f"{b['a_tmp_mib']:8.2f} {a['a_tmp_mib']:8.2f} | "
            f"{b['latency_ms']:8.4f} {a['latency_ms']:8.4f} {ratio:6.3f} "
            f"{noise * 100:5.1f}% {verdict:>12}"
        )
        summary.append({
            "k": shape[0],
            "n": shape[1],
            "m": shape[2],
            "baseline": b,
            "candidate": a,
            "ratio": round(ratio, 4),
            "noise_floor": round(noise, 4),
            "verdict": verdict,
        })
    if args.json:
        args.json.write_text(
            json.dumps({"metadata": metadata, "rows": summary}, indent=2)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
