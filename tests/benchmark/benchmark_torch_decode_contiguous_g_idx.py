# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark TorchLinear group-broadcast decode for contiguous ``g_idx``.

Compares the current ``_decode_248_weight`` broadcast path against:

* the current per-row gather path (``contiguous_group_size=None``), and
* the per-row gather path loaded from a git ref (default ``origin/main``).

The operands match the issue reproduction: a 4096x4096 4-bit g128 matrix with
the canonical contiguous ``g_idx = arange(in_features) // group_size``.
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

import torch

from gptqmodel.nn_modules.qlinear.torch import _decode_248_weight


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def _load_baseline(ref: str, repo_root: Path):
    source = subprocess.check_output(
        ["git", "show", f"{ref}:gptqmodel/nn_modules/qlinear/torch.py"],
        cwd=str(repo_root),
        text=True,
    )
    name = f"gptqmodel.nn_modules.qlinear._torch_decode_baseline_{time.time_ns()}"
    module = types.ModuleType(name)
    module.__file__ = f"<{ref}:gptqmodel/nn_modules/qlinear/torch.py>"
    module.__package__ = "gptqmodel.nn_modules.qlinear"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module._decode_248_weight


def _operands(device, in_features, out_features, bits, group_size, seed):
    generator = torch.Generator().manual_seed(seed)
    pack_factor = 32 // bits
    maxq = (1 << bits) - 1
    dequant_dtype = torch.int16 if bits == 8 else torch.int8
    num_groups = in_features // group_size
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features // pack_factor, out_features),
        generator=generator,
        dtype=torch.int32,
    ).to(device)
    zeros = torch.randint(
        0,
        maxq + 1,
        (num_groups, out_features),
        generator=generator,
        dtype=dequant_dtype,
    ).to(device)
    scales = (torch.rand(num_groups, out_features, generator=generator) * 0.02 + 1e-4).to(torch.float16).to(device)
    g_idx = torch.arange(in_features, dtype=torch.int64, device=device) // group_size
    shifts = torch.arange(0, 32, bits, dtype=torch.int32).reshape(1, pack_factor, 1).to(device)
    return qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype


def _bench(fn, device: torch.device, *, runs: int, iters: int) -> float:
    for _ in range(10):
        fn()
    samples = []
    for _ in range(runs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize(device)
            samples.append(start.elapsed_time(end) * 1000.0 / iters)
        else:
            start = time.perf_counter()
            for _ in range(iters):
                fn()
            samples.append((time.perf_counter() - start) * 1e6 / iters)
    return statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default="origin/main")
    parser.add_argument("--shape", default="4096x4096")
    parser.add_argument("--bits", type=int, default=4, choices=(2, 4, 8))
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--dtypes",
        default="float16,bfloat16,float32",
        help="Comma-separated decode dtypes.",
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    in_features, out_features = (int(part) for part in args.shape.split("x"))
    if in_features % args.group_size or in_features % (32 // args.bits):
        parser.error("in_features must be divisible by group_size and the pack factor")
    device = torch.device(args.device)
    repo_root = Path(__file__).resolve().parents[2]
    baseline_decode = _load_baseline(args.baseline_ref, repo_root)

    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        device,
        in_features,
        out_features,
        args.bits,
        args.group_size,
        seed=0,
    )
    common = {
        "pack_factor": pack_factor,
        "wf_unsqueeze_neg_one": shifts,
        "dequant_dtype": dequant_dtype,
        "maxq": maxq,
        "in_features": in_features,
        "num_itr": 1,
    }

    print(
        f"device={device} torch={torch.__version__} shape={in_features}x{out_features} "
        f"bits={args.bits} group_size={args.group_size} baseline={args.baseline_ref}"
    )
    print(
        f"{'decode_dtype':16s} {'baseline_us':>12s} {'gather_us':>12s} "
        f"{'broadcast_us':>13s} {'speedup':>8s} {'bitwise':>8s}"
    )
    for dtype_name in [name.strip() for name in args.dtypes.split(",") if name.strip()]:
        decode_dtype = _DTYPES[dtype_name]

        def baseline_fn():
            return baseline_decode(
                qweight,
                zeros,
                g_idx,
                scales,
                decode_dtype=decode_dtype,
                **common,
            )

        def gather_fn():
            return _decode_248_weight(
                qweight,
                zeros,
                g_idx,
                scales,
                decode_dtype=decode_dtype,
                contiguous_group_size=None,
                **common,
            )

        def broadcast_fn():
            return _decode_248_weight(
                qweight,
                zeros,
                g_idx,
                scales,
                decode_dtype=decode_dtype,
                contiguous_group_size=args.group_size,
                **common,
            )

        baseline_out = baseline_fn()
        gather_out = gather_fn()
        broadcast_out = broadcast_fn()
        bitwise = bool(torch.equal(baseline_out, gather_out) and torch.equal(baseline_out, broadcast_out))
        baseline_us = _bench(baseline_fn, device, runs=args.runs, iters=args.iters)
        gather_us = _bench(gather_fn, device, runs=args.runs, iters=args.iters)
        broadcast_us = _bench(broadcast_fn, device, runs=args.runs, iters=args.iters)
        print(
            f"{dtype_name:16s} {baseline_us:12.1f} {gather_us:12.1f} "
            f"{broadcast_us:13.1f} {baseline_us / broadcast_us:7.2f}x "
            f"{str(bitwise):>8s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
