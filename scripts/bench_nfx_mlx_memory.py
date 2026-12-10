# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure MLX active unified-memory peaks for isolated NFX projections.

Example: python scripts/bench_nfx_mlx_memory.py --shape 64 4096 4096

Each JSON row describes one fresh process. An unmeasured forward on the same
shape and execution path primes runtime and compiler caches. NFX preflights
a separate layer sharing only its packed inputs with the measured layer. Both
measured forwards include decoding and any call-local scratch. All sizes are MLX allocator bytes. Torch packing, process
RSS and system-wide unified memory are outside this metric. The allocator
cache at output release is reported separately from the active peak.
Metal has no native FP64 matmul. The dense FP64 comparator uses the MLX CPU
stream on the same Apple silicon device.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


CASES = ("metal-fp32", "nf28-metal", "cpu-fp64", "nf57-cpu", "nf57-metal-emulated", "nf57-metal-fast")


def measure(case: str, m: int, k: int, n: int) -> dict:
    import mlx.core as mx
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gptqmodel_nfx.mlx import MlxNF28Linear, MlxNF57Linear

    if not mx.metal.is_available():
        raise SystemExit("This benchmark requires an available Metal device.")

    fp32 = case in ("metal-fp32", "nf28-metal")
    dtype = torch.float32 if fp32 else torch.float64
    rng = torch.Generator().manual_seed(7639)
    weight = torch.randn(n, k, generator=rng, dtype=dtype)
    bias = torch.randn(n, generator=rng, dtype=dtype)
    with mx.stream(mx.cpu):
        x = mx.array(torch.randn(m, k, generator=rng, dtype=dtype).numpy())
        if case in ("metal-fp32", "cpu-fp64"):
            w, b = mx.array(weight.numpy()), mx.array(bias.numpy())
            mx.eval(x, w, b)

            def forward(module=None):
                with mx.stream(mx.gpu if fp32 else mx.cpu):
                    return x @ w.T + b

        else:
            cls = MlxNF28Linear if fp32 else MlxNF57Linear
            layer = cls.from_torch(weight, bias)
            mx.eval(x, layer.packed, layer.escapes, layer.bias)

            def forward(module=None):
                module = layer if module is None else module
                if fp32:
                    return module(x)
                return module(x, backend="cpu" if case == "nf57-cpu" else "gpu", fast=case == "nf57-metal-fast")

    del weight, bias
    if case in ("metal-fp32", "cpu-fp64"):
        mx.eval(forward())
    else:
        prime = cls(layer.packed, layer.escapes, layer.exp_base, k, n, layer.bias)
        mx.eval(forward(prime))
        del prime
    result = {
        "case": case, "M": m, "K": k, "N": n, "preflight_forwards": 1,
        "mlx": version("mlx"), "device": mx.device_info(mx.gpu).get("device_name"),
        "MLX_ENABLE_TF32": os.environ.get("MLX_ENABLE_TF32", "unset"),
    }
    for phase in ("first", "second"):
        gc.collect()
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        y = forward()
        mx.eval(y)
        peak = max(before, mx.get_peak_memory())
        del y
        gc.collect()
        result[phase] = {
            "active_before_bytes": before,
            "peak_bytes": peak,
            "additional_peak_bytes": peak - before,
            "active_after_output_release_bytes": mx.get_active_memory(),
            "cache_after_output_release_bytes": mx.get_cache_memory(),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shape", nargs=3, type=int, default=(1, 4096, 4096), metavar=("M", "K", "N"))
    parser.add_argument("--case", choices=CASES, help="Run a single case in this process.")
    args = parser.parse_args()
    if min(args.shape) <= 0 or args.shape[1] % 8:
        parser.error("M, K and N must be positive and K must be divisible by 8.")
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.exit(2, "This benchmark requires Apple silicon and MLX Metal.\n")
    if args.case:
        print(json.dumps(measure(args.case, *args.shape)), flush=True)
        return
    for case in CASES:
        subprocess.run(
            [sys.executable, __file__, "--case", case, "--shape", *map(str, args.shape)],
            check=True,
        )


if __name__ == "__main__":
    main()
