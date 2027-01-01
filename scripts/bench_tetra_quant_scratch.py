#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Alternating A/B peak-memory and latency measurement for Tetra quantization.

Run against a candidate checkout and an isolated base worktree:

    git worktree add /tmp/tetra-base <base-sha>
    python -m scripts.bench_tetra_quant_scratch \
        --base-root /tmp/tetra-base --candidate-root . --rounds 4

Each round launches the base and candidate in alternating order so clock and
host-load drift do not consistently favor one arm.  The worker prints the
CUDA allocator peak above the resident inputs and one-call latency as JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path


_MIB = 1024 * 1024
_CASES = {
    "rotation": ("hessian", 0, 4096),
    "quantize_weight": ("quantize_weight", 128, 4096),
    "quantize": ("quantize", 128, 4096),
    "square": ("quantize_weight", 4096, 4096),
    "llvq": ("llvq", 128, 4096),
}


def _worker(args: argparse.Namespace) -> None:
    root = Path(args.worker[0]).resolve()
    mode, rows, cols = args.worker[1], int(args.worker[2]), int(args.worker[3])
    sys.path.insert(0, str(root))

    import torch
    import torch.nn as nn

    from gptqmodel.looper.llvq_processor import LLVQ
    from gptqmodel.quantization.config import (
        CodeBookSearchConfig,
        LLVQConfig,
        TetraConfig,
    )
    from gptqmodel.quantization.tetra import Tetra, TetraRotation

    device = torch.device(args.device)
    torch.manual_seed(0)
    rows, cols = int(rows), int(cols)

    if mode == "hessian":
        rotation = TetraRotation(cols, seed=7).to(device)
        hessian = torch.randn(cols, cols, device=device)
        hessian = (hessian + hessian.t()) / 2
        keep = [rotation, hessian]

        def fn():
            return rotation.rotate_hessian(hessian)
    elif mode in ("quantize_weight", "llvq"):
        weight = torch.randn(rows, cols, device=device)
        samples = torch.randn(cols, cols, device=device) / cols**0.5
        hessian = samples.T @ samples + torch.eye(cols, device=device) * 0.1
        del samples
        layer = nn.Linear(cols, rows, bias=False, device=device)
        if mode == "llvq":
            task = LLVQ(
                layer,
                LLVQConfig(codebook_search=CodeBookSearchConfig("fast")),
            )
        else:
            task = Tetra(layer, TetraConfig(search_effort="fast", rotation_seed=11))
        task.nsamples = 64
        keep = [weight, hessian, layer, task]

        def fn():
            return task.quantize_weight(weight, hessian, target_dtype=torch.float32)
    elif mode == "quantize":
        layer = nn.Linear(cols, rows, bias=False, device=device)
        task = Tetra(layer, TetraConfig(search_effort="fast", rotation_seed=11))
        samples = torch.randn(cols, cols, device=device) / cols**0.5
        hessian = (samples.T @ samples + torch.eye(cols, device=device) * 0.1).to(
            torch.float64
        )
        keep = [layer, task, hessian]

        def fn():
            task.H2 = hessian
            task._materialized_samples = cols
            task.nsamples = cols
            return task.quantize()
    else:
        raise ValueError(f"unknown mode: {mode}")

    # Warmup outside the measured window.
    output = fn()
    torch.cuda.synchronize()
    del output
    torch.cuda.empty_cache()

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = fn()
    end.record()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    elapsed_ms = start.elapsed_time(end)
    del output, keep
    print(json.dumps({"peak": peak, "ms": elapsed_ms}))


def _run_worker(root: str, mode: str, rows: int, cols: int, device: str) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(root).resolve())
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        root,
        mode,
        str(rows),
        str(cols),
        "--device",
        device,
    ]
    result = subprocess.run(
        command,
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def _main(args: argparse.Namespace) -> None:
    names = args.cases.split(",")
    print(
        f"device={args.device} rounds={args.rounds} "
        f"base={args.base_root} candidate={args.candidate_root}"
    )
    for name in names:
        mode, rows, cols = _CASES[name]
        base_runs = []
        candidate_runs = []
        for round_index in range(args.rounds):
            order = (
                ("base", "candidate")
                if round_index % 2 == 0
                else ("candidate", "base")
            )
            for arm in order:
                root = args.base_root if arm == "base" else args.candidate_root
                sample = _run_worker(root, mode, rows, cols, args.device)
                if arm == "base":
                    base_runs.append(sample)
                else:
                    candidate_runs.append(sample)
        base_peak = max(s["peak"] for s in base_runs)
        cand_peak = max(s["peak"] for s in candidate_runs)
        base_ms = statistics.median(s["ms"] for s in base_runs)
        cand_ms = statistics.median(s["ms"] for s in candidate_runs)
        base_spread = (max(s["ms"] for s in base_runs) - min(s["ms"] for s in base_runs)) / base_ms
        cand_spread = (max(s["ms"] for s in candidate_runs) - min(s["ms"] for s in candidate_runs)) / cand_ms
        print(
            f"{name:15s} peak {base_peak / _MIB:8.1f} -> {cand_peak / _MIB:8.1f} MiB  "
            f"median {base_ms:9.1f} -> {cand_ms:9.1f} ms  "
            f"spread {base_spread * 100:5.1f}%/{cand_spread * 100:5.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=4, metavar=("ROOT", "MODE", "ROWS", "COLS"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--base-root", default="/tmp/tetra-base")
    parser.add_argument("--candidate-root", default=".")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cases", default=",".join(_CASES))
    args = parser.parse_args()
    if args.worker:
        _worker(args)
    else:
        _main(args)


if __name__ == "__main__":
    main()
