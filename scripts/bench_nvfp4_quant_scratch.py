#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare NVFP4 GPTQ solver peak allocation and latency before/after tiling.

The baseline arm is the same repository tree with only
``gptqmodel/quantization/nvfp4.py`` reverted to ``--baseline-ref`` (default
``HEAD~1``).  Both arms run in one process; latency uses the alternating
protocol from ``scripts/bench_ab.py`` and the noise floor is reported next to
the speedup.  Peak memory is the CUDA allocator peak above the already
allocated weight and Hessian inputs, measured after an empty-cache reset for
each arm.

NVFP4 quantization is a weight-only solve over ``[out, in]`` projections; it
has no decode/prefill token dimension.  Representative shapes therefore cover
the decode GEMV-style projections (896-wide) and the wide prefill projections
(4096-14336 rows) of Llama-class layers.

Example:

    CUDA_VISIBLE_DEVICES=1 python -m scripts.bench_nvfp4_quant_scratch \
        --baseline-ref HEAD~1 --shapes 4864x896,4096x4096,14336x4096 \
        --selectors max,schur_replay
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from gptqmodel.quantization import nvfp4 as candidate_module
from scripts.bench_ab import ab


_MIB = 1024 * 1024


def _load_baseline(ref: str):
    """Load ``nvfp4.py`` at ``ref`` as a sibling module of the package."""

    source = subprocess.check_output(
        ["git", "show", f"{ref}:gptqmodel/quantization/nvfp4.py"],
        text=True,
    )
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".py", prefix="nvfp4_baseline_", delete=False
    )
    try:
        handle.write(source)
        path = handle.name
    finally:
        handle.close()
    name = "gptqmodel.quantization._bench_nvfp4_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import baseline module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    Path(path).unlink()
    return module


def _make_case(
    out_features: int, in_features: int, device: torch.device, seed: int
):
    generator = torch.Generator(device=device).manual_seed(seed)
    weight = (
        torch.randn(out_features, in_features, generator=generator, device=device)
        * 0.02
    )
    samples = torch.randn(
        in_features, 2 * in_features, generator=generator, device=device
    )
    hessian = samples @ samples.T / samples.shape[1]
    hessian.diagonal().add_(0.05)
    return weight, hessian


def _peak_bytes(fn, device: torch.device) -> tuple[int, int]:
    """Return ``(peak above inputs, live result bytes)`` for one call."""

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    live = torch.cuda.memory_allocated(device) - baseline
    del result
    torch.cuda.empty_cache()
    return peak, live


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-ref",
        default="HEAD~1",
        help="git revision whose nvfp4.py is the baseline arm (default HEAD~1).",
    )
    parser.add_argument(
        "--shapes",
        default="4864x896,4096x4096,14336x4096",
        help="Comma-separated OUTxIN layer shapes.",
    )
    parser.add_argument("--selectors", default="max,schur_replay")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("CUDA device required for the peak-allocation comparison")

    baseline_module = _load_baseline(args.baseline_ref)
    selectors = [item.strip() for item in args.selectors.split(",") if item.strip()]
    print(
        f"{'shape':>14}  {'selector':<13}  {'peak before':>11}  "
        f"{'peak after':>10}  {'live':>8}  {'before ms':>10}  "
        f"{'after ms':>9}  {'speedup':>8}  noise"
    )
    for shape in args.shapes.split(","):
        out_features, in_features = (
            int(value) for value in shape.lower().split("x")
        )
        weight, hessian = _make_case(
            out_features, in_features, device, args.seed
        )
        for selector in selectors:
            before = partial(
                baseline_module.gptq_nvfp4_quantize,
                weight,
                hessian,
                selector=selector,
            )
            after = partial(
                candidate_module.gptq_nvfp4_quantize,
                weight,
                hessian,
                selector=selector,
            )
            peak_before, _ = _peak_bytes(before, device)
            peak_after, live_after = _peak_bytes(after, device)
            result = ab(
                before,
                after,
                rounds=args.rounds,
                iters=args.iters,
                warmup=1,
            )
            print(
                f"{out_features}x{in_features:<8}  {selector:<13}  "
                f"{peak_before / _MIB:8.1f}MiB  {peak_after / _MIB:7.1f}MiB  "
                f"{live_after / _MIB:5.1f}MiB  "
                f"{result.baseline.median:9.2f}  {result.candidate.median:8.2f}  "
                f"{result.speedup:7.2f}x  {result.noise_floor * 100:4.1f}% "
                f"({result.verdict()})"
            )
        del weight, hessian
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
