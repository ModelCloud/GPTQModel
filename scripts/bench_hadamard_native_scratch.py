#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare native fast Hadamard launcher staging before and after.

The candidate arm calls the JIT Hadamard op directly.  The baseline arm
reproduces the old launcher: pad the input to the kernel's vector alignment,
call the aligned op, then slice and reshape the padded output.  Both arms use
the same compiled kernel, so the comparison isolates the removed staging copy.
``--mode measure`` reports the direct op only (used against the base checkout).
"""

from __future__ import annotations

import argparse
import functools
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


try:
    from scripts.bench_ab import ab, format_result
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result


MIB = 1024 * 1024

# (label, op name, multiple, pad_to, width, rows, dtype)
CASES = [
    ("decode", "fast_hadamard_transform", 1, 8, 4096, 1, torch.float16),
    ("decode", "fast_hadamard_transform", 1, 8, 4096, 16, torch.float16),
    ("prefill", "fast_hadamard_transform", 1, 8, 4096, 2048, torch.float16),
    ("prefill", "fast_hadamard_transform", 1, 8, 4096, 8192, torch.float16),
    ("decode", "fast_hadamard_transform", 1, 8, 4097, 1, torch.float16),
    ("decode", "fast_hadamard_transform", 1, 8, 4097, 16, torch.float16),
    ("prefill", "fast_hadamard_transform", 1, 8, 4097, 512, torch.float16),
    ("prefill", "fast_hadamard_transform_12N", 12, 48, 60, 2048, torch.float16),
    ("prefill", "fast_hadamard_transform_12N", 12, 48, 60, 8192, torch.float16),
    ("prefill", "fast_hadamard_transform_12N", 12, 48, 100, 8192, torch.float16),
    ("prefill", "fast_hadamard_transform_20N", 20, 80, 100, 8192, torch.float16),
    ("decode", "fast_hadamard_transform_12N", 12, 48, 100, 16, torch.float16),
    ("decode", "fast_hadamard_transform_20N", 20, 80, 100, 16, torch.float16),
    ("decode", "fast_hadamard_transform", 1, 8, 100, 16, torch.float32),
    ("prefill", "fast_hadamard_transform", 1, 8, 100, 2048, torch.float32),
]


def _op(name):
    from gptqmodel.utils.hadamard import hadamard_available, hadamard_op

    assert hadamard_available(), "native gptqmodel_hadamard extension must build"
    return hadamard_op(name)


def _old_launcher(op, x, scale, pad_to):
    shape = x.shape
    dim = shape[-1]
    flat = x.reshape(-1, dim)
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    pad = (-dim) % pad_to
    if pad:
        flat = F.pad(flat, (0, pad))
    out = op(flat, scale)
    if pad:
        out = out[..., :dim]
    return out.reshape(shape)


def _new_launcher(op, x, scale):
    return op(x, scale)


def _cuda_peak_mib(fn):
    with torch.inference_mode():
        fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    return (peak - baseline) / MIB, out


def _case_inputs(rows, width, dtype, device):
    torch.manual_seed(rows * 131 + width)
    return torch.randn(rows, width, dtype=torch.float32).to(device=device, dtype=dtype)


def _parity(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return "shape/dtype mismatch"
    return "bitwise" if torch.equal(a, b) else "mismatch"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("compare", "measure"), default="compare")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    print(
        f"device={torch.cuda.get_device_name(device)} torch={torch.__version__} "
        f"mode={args.mode} rounds={args.rounds} iters={args.iters}"
    )

    for regime, op_name, multiple, pad_to, width, rows, dtype in CASES:
        op = _op(op_name)
        x = _case_inputs(rows, width, dtype, device)
        scale = 1.0 / math.sqrt(width)
        label = (
            f"{regime:7s} {op_name:28s} W={width:<5d} M={rows:<5d} "
            f"{str(dtype).split('.')[-1]}"
        )
        if args.mode == "measure":
            fn = functools.partial(op, x, scale)
            peak, out = _cuda_peak_mib(fn)
            result = ab(fn, fn, rounds=args.rounds, iters=args.iters, warmup=2,
                        warm_gpu_seconds=0.5)
            print(
                f"{label} peak {peak:8.2f} MiB  "
                f"median {result.candidate.median * 1000:9.1f}us"
            )
            del out, fn, x
            torch.cuda.empty_cache()
            continue

        cand_fn = functools.partial(_new_launcher, op, x, scale)
        if (-width) % pad_to:
            base_fn = functools.partial(_old_launcher, op, x, scale, pad_to)
        else:
            # Aligned widths are an A/A control: both paths call the op once.
            base_fn = cand_fn
        base_peak, base_out = _cuda_peak_mib(base_fn)
        cand_peak, cand_out = _cuda_peak_mib(cand_fn)
        result = ab(base_fn, cand_fn, rounds=args.rounds, iters=args.iters,
                    warmup=2, warm_gpu_seconds=0.5)
        print(
            f"{label} peak {base_peak:7.2f} -> {cand_peak:7.2f} MiB  "
            f"{format_result('', result).strip()}  parity={_parity(cand_out, base_out)}"
        )
        del base_out, cand_out, base_fn, cand_fn, x
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
