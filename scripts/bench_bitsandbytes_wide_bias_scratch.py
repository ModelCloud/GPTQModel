# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure the 4-bit BitsAndBytes wide-bias row-tile scratch and latency.

The baseline arm is the same checkout with the tiled wide-bias override
disabled on the module instance, so it runs the pre-change full-weight
dequantize path in the same process and on the same packed buffers.  Both
arms are timed with ``scripts/bench_ab.py`` (alternating rounds, reported
noise floor), and peak memory is the ``torch.cuda.max_memory_allocated``
delta around one call after warmup and ``empty_cache``.

    PYTHONPATH=. python scripts/bench_bitsandbytes_wide_bias_scratch.py
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptqmodel.nn_modules.qlinear.bitsandbytes import BitsAndBytesLinear  # noqa: E402
from gptqmodel.utils.kernel import KernelConfig  # noqa: E402
from scripts.bench_ab import ab  # noqa: E402


MIB = 1024**2


def _build_kernel(in_features, out_features, dtype, compressed):
    torch.manual_seed(7)
    linear = nn.Linear(in_features, out_features, bias=True).float().eval()
    with torch.no_grad():
        linear.weight.mul_(0.25)
    kernel = BitsAndBytesLinear(
        bits=4,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        format="nf4",
        block_size=64,
        compress_statistics=compressed,
        dtype=dtype,
        kernel=KernelConfig(bitsandbytes_triton=False),
        register_buffers=False,
    ).eval()
    kernel.pack_original(linear=linear, scales=None, zeros=None)
    kernel.post_init()
    return kernel.cuda().eval()


def _peak_delta(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline, out


def _parse_shapes(text: str):
    shapes = []
    for token in text.split(","):
        n_text, k_text = token.lower().split("x")
        shapes.append((int(n_text), int(k_text)))
    return shapes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shapes",
        default="4096x4096,11008x4096,4096x11008",
        help="comma-separated out_features x in_features pairs",
    )
    parser.add_argument("--rows", default="1,16,512,2048")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument(
        "--compress", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=0, help="0 selects 100/20 by rows")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required")

    dtype = getattr(torch, args.dtype)
    rows_list = [int(value) for value in args.rows.split(",") if value]
    shapes = _parse_shapes(args.shapes)
    device_name = torch.cuda.get_device_name(0)
    results = []

    for out_features, in_features in shapes:
        candidate = _build_kernel(in_features, out_features, dtype, args.compress)
        baseline = _build_kernel(in_features, out_features, dtype, args.compress)
        # The baseline arm is the same tree with the tiled override disabled.
        baseline._wide_bias_4bit_tiled = lambda x, bias, family="": None
        baseline._wide_bias_4bit_fp32_activation = lambda x, bias, input_dtype, compute_dtype: None

        for rows in rows_list:
            torch.manual_seed(rows)
            x = torch.randn(rows, in_features, device="cuda", dtype=dtype)
            with torch.inference_mode():
                reference = baseline(x)
                actual = candidate(x)
            torch.cuda.synchronize()
            max_abs = (actual.float() - reference.float()).abs().max().item()
            denominator = reference.float().abs().max().item()
            rel = max_abs / max(denominator, 1.0)

            base_peak, base_out = _peak_delta(partial(baseline, x))
            cand_peak, cand_out = _peak_delta(partial(candidate, x))
            output_bytes = cand_out.numel() * cand_out.element_size()

            iters = args.iters or (100 if rows <= 16 else 20)
            timing = ab(
                partial(baseline, x),
                partial(candidate, x),
                rounds=args.rounds,
                iters=iters,
                warmup=args.warmup,
                warm_gpu_seconds=args.warm_gpu_seconds,
            )
            results.append(
                {
                    "out_features": out_features,
                    "in_features": in_features,
                    "rows": rows,
                    "compressed": args.compress,
                    "dtype": args.dtype,
                    "output_mib": round(output_bytes / MIB, 2),
                    "baseline_peak_mib": round(base_peak / MIB, 2),
                    "candidate_peak_mib": round(cand_peak / MIB, 2),
                    "baseline_scratch_mib": round(
                        (base_peak - output_bytes) / MIB, 2
                    ),
                    "candidate_scratch_mib": round(
                        (cand_peak - output_bytes) / MIB, 2
                    ),
                    "baseline_ms": round(timing.baseline.median, 4),
                    "candidate_ms": round(timing.candidate.median, 4),
                    "speedup": round(timing.speedup, 3),
                    "noise_floor": round(timing.noise_floor, 3),
                    "verdict": timing.verdict(),
                    "max_abs_diff": max_abs,
                    "relative_diff": rel,
                }
            )
            del x, reference, actual, base_out, cand_out
            torch.cuda.empty_cache()

        del candidate, baseline
        torch.cuda.empty_cache()

    print(
        json.dumps(
            {
                "device": device_name,
                "dtype": args.dtype,
                "compressed": args.compress,
                "results": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
