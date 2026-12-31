#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AllSpark CUDA GPTQ repack transient memory and latency across trees.

Each shape builds an ``AllSparkLinear`` module holding a random packed GPTQ
checkpoint, then measures ``post_init`` (the repack) peak memory and latency.
``--baseline-root`` runs the same shapes against another checkout in a child
process with its own JIT build root so the two extension builds cannot mix.

Usage:
    CUDA_VISIBLE_DEVICES=1 /root/venv/bin/python \
        scripts/bench_allspark_repack_memory.py \
        --baseline-root ../allspark_cuda_base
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
    # (K, N, group_size)
    (1024, 4096, -1),
    (4096, 11008, -1),
    (4096, 11008, 32),
)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def _parse_shape(text: str):
    k, n, group = (int(part) for part in text.split("x"))
    return k, n, group


def _make_module(k: int, n: int, group_size: int, dtype):
    from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear

    gen = torch.Generator(device="cuda").manual_seed(3)
    qweight = torch.randint(
        0, 2**31 - 1, (k // 4, n), dtype=torch.int32, device="cuda", generator=gen
    )
    groups = 1 if group_size in (-1, k) else k // group_size
    scales = torch.rand(groups, n, dtype=dtype, device="cuda", generator=gen)
    module = AllSparkLinear(
        bits=8,
        group_size=group_size,
        desc_act=False,
        sym=True,
        in_features=k,
        out_features=n,
        dtype=dtype,
    ).cuda()
    module.qweight.data.copy_(qweight)
    module.scales.data.copy_(scales.reshape(1, n) if groups == 1 else scales)
    return module


def _measure_shape(k: int, n: int, group_size: int, dtype) -> dict:
    from gptqmodel.utils.allspark import prewarm_allspark_extension

    if not prewarm_allspark_extension():
        raise RuntimeError("AllSpark extension failed to build or load")
    module = _make_module(k, n, group_size, dtype)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    module.post_init()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    peak_mib = (peak - baseline) / 2**20

    samples = []
    for _ in range(8):
        module.clear_weight_cache()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        module.post_init()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "k": k,
        "n": n,
        "group_size": group_size,
        "dtype": str(dtype).replace("torch.", ""),
        "peak_mib": round(peak_mib, 2),
        "latency_ms": round(statistics.median(samples), 4),
    }


def _worker(args) -> int:
    if args.repo_root:
        sys.path.insert(0, str(Path(args.repo_root).resolve()))
    import gptqmodel
    import gptqmodel.utils.allspark as allspark_module

    dtype = DTYPES[args.dtype]
    rows = [
        _measure_shape(k, n, group_size, dtype)
        for k, n, group_size in (_parse_shape(text) for text in args.shapes)
    ]
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(0),
                "package": gptqmodel.__file__,
                "allspark_file": allspark_module.__file__,
                "rows": rows,
            }
        )
    )
    return 0


def _run_worker(repo_root: Path | None, args) -> dict:
    if repo_root is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        dtype = DTYPES[args.dtype]
        rows = [
            _measure_shape(k, n, group_size, dtype)
            for k, n, group_size in (_parse_shape(text) for text in args.shapes)
        ]
        return {"device": torch.cuda.get_device_name(0), "rows": rows}
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(repo_root).resolve())
    env["CUDA_VISIBLE_DEVICES"] = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    env["GPTQMODEL_ALLSPARK_BUILD_ROOT"] = str(
        Path(args.baseline_build_root).resolve()
    )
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
        cwd=str(Path(repo_root).resolve()),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(output.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument(
        "--baseline-build-root",
        type=Path,
        default=Path("/tmp/gptqmodel-allspark-repack-baseline-build"),
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp16")
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["x".join(str(v) for v in shape) for shape in DEFAULT_SHAPES],
    )
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print("no CUDA device visible", file=sys.stderr)
        return 1
    if args.worker:
        return _worker(args)

    candidate = _run_worker(None, args)
    rows = [{"candidate": row} for row in candidate["rows"]]
    if args.baseline_root is not None:
        baseline = _run_worker(args.baseline_root, args)
        print(
            f"baseline package: {baseline.get('package')} "
            f"allspark: {baseline.get('allspark_file')}"
        )
        for row, base in zip(rows, baseline["rows"], strict=True):
            row["baseline"] = base
    print(f"GPU: {candidate['device']}  dtype={args.dtype}")
    if args.baseline_root is not None:
        print(
            f"{'K':>6} {'N':>6} {'G':>4} | "
            f"{'peak B':>8} {'peak A':>8} {'saved':>7} | "
            f"{'ms B':>7} {'ms A':>7} {'ratio':>6}"
        )
        for row in rows:
            b, a = row["baseline"], row["candidate"]
            print(
                f"{a['k']:6d} {a['n']:6d} {a['group_size']:4d} | "
                f"{b['peak_mib']:8.2f} {a['peak_mib']:8.2f} "
                f"{b['peak_mib'] - a['peak_mib']:7.2f} | "
                f"{b['latency_ms']:7.4f} {a['latency_ms']:7.4f} "
                f"{b['latency_ms'] / a['latency_ms']:6.3f}"
            )
    else:
        for row in rows:
            a = row["candidate"]
            print(
                f"K={a['k']} N={a['n']} G={a['group_size']} "
                f"peak={a['peak_mib']:.2f} MiB latency={a['latency_ms']:.4f} ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
