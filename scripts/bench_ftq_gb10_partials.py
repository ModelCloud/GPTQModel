#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B the bounded FTQ GB10 split-partial plane against the unchunked launch.

The baseline arm restores the pre-fix unlimited partial budget, which takes the
single-launch path for every token count.  The candidate arm uses the shipped
64 MiB budget and 16 MiB portable-reduction budget.  Both arms run in one
process through ``scripts/bench_ab.py`` so GPU clock state is shared.

The native reducer source is unchanged.  On a non-SM121 host this script
compiles that same source for the local architecture as a proxy, so the native
launch path is still timed; GB10 production keeps its SM121 build.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
        /root/venv/bin/python scripts/bench_ftq_gb10_partials.py \
        --rounds 6 --iters 10
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import torch

from gptqmodel.quantization import ftq_gb10
from gptqmodel.quantization.ftq import _builtin_lut, _resolve_fine_delta


try:
    from scripts.bench_ab import ab, format_result
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result


MIB = 1024 * 1024
_UNLIMITED = 1 << 40


def _align(value: int, block: int) -> int:
    return (value + block - 1) // block * block


def _packed(
    out_features: int,
    in_features: int,
    *,
    groups: tuple[int, ...] | None,
    gated: bool,
    rate: int = 16,
):
    experts = len(groups) if groups is not None else 1
    projections = 2 if gated else 1
    banks = experts * projections
    rows = _align(out_features, 16)
    columns = _align(in_features, 16)
    tiles = (rows // 16) * (columns // 16)
    generator = torch.Generator(device="cpu").manual_seed(20261231)
    payload = torch.randint(
        0, 256, (banks * tiles * 4 * rate,), generator=generator, dtype=torch.uint8
    ).cuda()
    scales = (torch.rand((banks, rows), generator=generator, dtype=torch.float32) + 0.5).cuda()
    lut = _builtin_lut(0, torch.device("cuda"))
    lut = lut.unsqueeze(0).expand(banks, -1, -1).contiguous()
    bias = torch.randn((banks, out_features), generator=generator, dtype=torch.float32).cuda()
    return payload, scales, lut, bias


def _install_reducer():
    if ftq_gb10.driver is None:
        raise SystemExit("CUDA driver bindings are unavailable")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) == (12, 1):
        return None, "native sm121"

    @functools.cache
    def reducer(device, dtype, bias, gated):
        return ftq_gb10.compile_cuda(
            ftq_gb10._SOURCE,
            b"cutlass_ftq_reduce",
            [
                f"-arch=sm_{major}{minor}",
                f"-DOUTPUT={ftq_gb10._DTYPES.index(dtype)}",
                f"-DBIAS={ftq_gb10._DTYPES.index(bias)}",
                f"-DGATED={int(gated)}",
            ],
        )

    original = ftq_gb10._reducer
    ftq_gb10._reducer = reducer
    return original, f"proxy sm{major}{minor} (same reduce.cu)"


def _peak_mib(fn) -> float:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    torch.cuda.empty_cache()
    return peak / MIB


def _cases():
    return [
        ("decode", 1, 14336, 4096, None),
        ("decode", 4, 14336, 4096, None),
        ("decode", 16, 14336, 4096, None),
        ("prefill", 512, 14336, 4096, None),
        ("prefill", 2048, 14336, 4096, None),
        ("prefill", 8192, 14336, 4096, None),
        ("grouped", 3072, 4096, 2048, (1024, 1024, 0, 1024)),
    ]


def _project(x, payload, scales, lut, bias, out_features, groups, budget):
    ftq_gb10._PARTIAL_SCRATCH_BYTES = budget
    return ftq_gb10.project(
        x,
        payload,
        scales,
        lut,
        bias,
        out_features=out_features,
        rate=16,
        delta=_resolve_fine_delta(16, 0.0),
        output_dtype=torch.float16,
        groups=groups,
        gated=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.cuda.init()
    original_reducer, reducer_label = _install_reducer()
    shipped_budget = ftq_gb10._PARTIAL_SCRATCH_BYTES
    rows = []
    print(
        f"GPU={torch.cuda.get_device_name(0)} sms={torch.cuda.get_device_properties(0).multi_processor_count} "
        f"reducer={reducer_label} budget={shipped_budget / MIB:.0f}MiB "
        f"torch={torch.__version__}",
        flush=True,
    )
    try:
        for regime, tokens, out_features, in_features, groups in _cases():
            payload, scales, lut, bias = _packed(
                out_features, in_features, groups=groups, gated=True
            )
            x = torch.randn(tokens, in_features, device="cuda", dtype=torch.float16)
            baseline = functools.partial(
                _project, x, payload, scales, lut, bias, out_features, groups, _UNLIMITED
            )
            candidate = functools.partial(
                _project, x, payload, scales, lut, bias, out_features, groups, shipped_budget
            )
            with torch.inference_mode():
                before = baseline()
                after = candidate()
                bitwise = torch.equal(before, after)
                del before, after
                peak_before = _peak_mib(baseline)
                peak_after = _peak_mib(candidate)
                result = ab(
                    baseline,
                    candidate,
                    rounds=args.rounds,
                    iters=args.iters,
                    warmup=args.warmup,
                    warm_gpu_seconds=0.5,
                )
            row = {
                "regime": regime,
                "tokens": tokens,
                "out_features": out_features,
                "in_features": in_features,
                "groups": groups,
                "peak_before_mib": peak_before,
                "peak_after_mib": peak_after,
                "median_before_ms": result.baseline.median,
                "median_after_ms": result.candidate.median,
                "speedup": result.speedup,
                "noise_floor": result.noise_floor,
                "verdict": result.verdict(),
                "bitwise": bitwise,
            }
            rows.append(row)
            print(
                f"{regime:7s} M={tokens:5d} N={out_features:5d} K={in_features:5d} "
                f"peak {peak_before:7.1f} -> {peak_after:7.1f} MiB "
                f"{format_result('', result)} bitwise={bitwise}",
                flush=True,
            )
            del payload, scales, lut, bias, x
            torch.cuda.empty_cache()
    finally:
        ftq_gb10._PARTIAL_SCRATCH_BYTES = shipped_budget
        if original_reducer is not None:
            ftq_gb10._reducer = original_reducer
    if args.json:
        print(json.dumps(rows, indent=2))
    return 0 if all(row["bitwise"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
