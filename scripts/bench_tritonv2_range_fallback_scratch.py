#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure TritonV2 range-safe fallback scratch and latency before/after.

The baseline arm runs the pre-change forward with the tiled fallback disabled;
the candidate arm calls the public module forward, which uses bounded
output-column tiles and row chunks.  Both arms share one process, allocator,
and GPU clock.
Peak memory is the delta of ``torch.cuda.max_memory_allocated`` around one call
after a warm-up.  Latency uses the alternating protocol in
``scripts/bench_ab.py``.

    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_tritonv2_range_fallback_scratch.py --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules.qlinear import tritonv2 as tritonv2_module
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear
from gptqmodel.quantization import FORMAT


MIB = 1024**2

SHAPE_ROWS = {
    "2048x11008": (2048, 11008, (1, 64, 512, 1536, 2048)),
    "4096x4096": (4096, 4096, (1, 64, 512, 1536, 2048)),
    "4096x11008": (4096, 11008, (1, 64, 512, 1536, 2048)),
    "11008x4096": (11008, 4096, (1, 64, 512, 1536, 2048)),
    "8192x8192": (8192, 8192, (1, 64, 512, 1536, 2048)),
    "14336x4096": (14336, 4096, (1, 64, 512, 1536, 2048)),
    "28672x4096": (28672, 4096, (1, 64, 512, 1536, 2048)),
}


def _make_module(in_features, out_features, *, device, seed=0):
    torch.manual_seed(seed)
    module = (
        TritonV2Linear(
            bits=4,
            group_size=128,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=True,
            format=FORMAT.GPTQ_V2,
            register_buffers=True,
            compile=False,
        )
        .to(device=device, dtype=torch.float16)
        .eval()
    )
    module.qzero_format(format=2)
    with torch.no_grad():
        module.qweight.fill_(0x44444444)
        module.qzeros.zero_()
        # Code 4 decodes to 65536, just above the FP16 finite range and safely
        # inside FP32.  Small activations keep the output finite.
        module.scales.fill_(16384.0)
        module.bias.uniform_(-0.1, 0.1)
    module.post_init()
    module._rocm_gemv_enabled = False
    module._rocm_gemm_enabled = False
    return module


def _old_fallback(x, module):
    """Run the pre-change forward by disabling the tiled fallback."""

    saved = tritonv2_module._WIDE_PREFILL_MIN_ROWS
    tritonv2_module._WIDE_PREFILL_MIN_ROWS = 1 << 30
    try:
        return module(x)
    finally:
        tritonv2_module._WIDE_PREFILL_MIN_ROWS = saved


def _peak_delta(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def _time_pair(label, old_fn, new_fn, *, rounds, iters, warmup):
    old_peak = _peak_delta(old_fn)
    new_peak = _peak_delta(new_fn)
    result = ab(
        old_fn,
        new_fn,
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=0.2,
    )
    print(
        f"{label}: peak old={old_peak / MIB:.1f} MiB "
        f"new={new_peak / MIB:.1f} MiB "
        f"({new_peak / old_peak:.2f}x) | {format_result('latency', result)}"
    )
    return old_peak, new_peak, result


def _parse_rows(value: str) -> list[int] | None:
    if value == "all":
        return None
    return [int(item) for item in value.split(",")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--shape",
        action="append",
        choices=sorted(SHAPE_ROWS),
        help="shape to run; repeatable (default: all)",
    )
    parser.add_argument(
        "--rows",
        default="all",
        help="comma-separated row counts overriding the default matrix",
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--allow-noisy", action="store_true")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        parser.error("CUDA is required for TritonV2 range-fallback measurement")
    torch.cuda.set_device(torch.device(args.device))
    print(f"device={torch.cuda.get_device_name(torch.cuda.current_device())} torch={torch.__version__}")

    def self_check_work():
        a = torch.randn(512, 512, dtype=torch.float16, device=args.device)
        b = torch.randn(512, 512, dtype=torch.float16, device=args.device)
        return lambda: torch.mm(a, b)

    check = self_check(
        self_check_work(),
        rounds=max(6, args.rounds),
        iters=max(20, args.iters),
        warm_gpu_seconds=0.2,
    )
    print(format_result("A/A self-check", check))
    if check.is_effect and not args.allow_noisy:
        print("A/A self-check exceeded its noise floor; rerun on an idle GPU.")
        return 1
    if args.self_check_only:
        return 0

    shapes = args.shape or sorted(SHAPE_ROWS)
    rows_override = _parse_rows(args.rows)
    for shape_name in shapes:
        in_features, out_features, default_rows = SHAPE_ROWS[shape_name]
        rows_list = rows_override or default_rows
        module = _make_module(
            in_features,
            out_features,
            device=args.device,
            seed=1,
        )
        for rows in rows_list:
            x = torch.randn(rows, in_features, dtype=torch.float16, device=args.device) * 1e-4
            with torch.inference_mode():
                old_out = _old_fallback(x, module)
                new_out = module(x)
                assert old_out.dtype == new_out.dtype == torch.float16
                peak = max(old_out.abs().max().item(), 1.0)
                eps = torch.finfo(torch.float16).eps
                delta = (new_out.float() - old_out.float()).abs().max().item()
                assert delta <= 16 * eps * peak, (
                    f"{shape_name} rows={rows}: max drift {delta:.3e} exceeds 16 ULPs of {peak:.3e}"
                )
                _time_pair(
                    f"{shape_name} rows={rows}",
                    lambda x=x, module=module: _old_fallback(x, module),
                    lambda x=x, module=module: module(x),
                    rounds=args.rounds,
                    iters=args.iters,
                    warmup=args.warmup,
                )
            del x
            torch.cuda.empty_cache()
        module = None
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
