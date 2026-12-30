#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure SliM-LLM solver and inference scratch memory and latency.

Peak memory is ``torch.cuda.max_memory_allocated`` around one call, excluding
prepared inputs.  For linear forwards the returned output bytes are subtracted
so ``scratch_mib`` is transient scratch; the solver peak includes the returned
quantized weight plane.  Latency is the median of synchronized CUDA-event
batches.  Pass ``--baseline-root`` to run the same measurements in a checkout of
the baseline tree.

Usage:
    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_slim_llm_memory.py --baseline-root /tmp/slim-base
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


DEFAULT_ROWS = [1, 4, 16, 512, 2048, 8192]


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--mode", choices=("fit", "forward", "all"), default="all")
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--fit-out", type=int, default=2048)
    parser.add_argument("--fit-in", type=int, default=4096)
    parser.add_argument("--tau-steps", type=int, default=50)
    parser.add_argument("--rows", type=int, nargs="+", default=DEFAULT_ROWS)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--json", type=Path, default=None)
    return parser.parse_args(argv)


def _prepare_forward_module(in_features, out_features, bits, group_size):
    from gptqmodel.nn_modules.qlinear.slim_llm import SlimLLMLinear
    from gptqmodel.quantization.slim_llm_codec import (
        group_byte_lengths,
        slim_llm_group_lengths,
    )

    torch.manual_seed(20261230)
    module = SlimLLMLinear(
        bits=bits,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        group_size=group_size,
        dtype=torch.float16,
    ).cuda()
    lengths = slim_llm_group_lengths(in_features, group_size)
    row_bytes = sum(group_byte_lengths(lengths, [bits] * len(lengths)))
    module.slim_codes = torch.zeros(out_features * row_bytes, dtype=torch.uint8, device="cuda")
    module.slim_bits.fill_(bits)
    module.slim_scales.fill_(0.01)
    module.slim_zeros.zero_()
    module._packed_validated = True
    return module


def _measure_forward(args):
    from gptqmodel.nn_modules.qlinear.slim_llm import SlimLLMLinear

    module = _prepare_forward_module(args.in_features, args.out_features, args.bits, args.group_size)
    rows_out = []
    with torch.inference_mode():
        for rows in args.rows:
            x = torch.randn(rows, args.in_features, dtype=torch.float16, device="cuda")
            for _ in range(args.warmup):
                module(x)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            out = module(x)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            out_bytes = out.numel() * out.element_size()
            del out

            samples = []
            for _ in range(args.rounds):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(10):
                    module(x)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / 10.0)
            rows_out.append(
                {
                    "rows": rows,
                    "scratch_mib": round((peak - base - out_bytes) / 2**20, 3),
                    "latency_ms": round(statistics.median(samples), 4),
                }
            )
    return {
        "decode_tile": int(SlimLLMLinear.DECODE_TILE_VALUES),
        "prefill_tile": int(getattr(SlimLLMLinear, "PREFILL_TILE_VALUES", SlimLLMLinear.DECODE_TILE_VALUES)),
        "rows": rows_out,
    }


def _measure_fit(args):
    from gptqmodel.quantization.slim_llm import fit_slim_llm_weight

    torch.manual_seed(20261230)
    weight = torch.randn(args.fit_out, args.fit_in, device="cuda")
    activation = torch.randn(64, args.fit_in, device="cuda")
    hessian = (2.0 / activation.shape[0]) * (activation.t() @ activation)
    kwargs = {
        "bits": args.bits,
        "group_size": args.group_size,
        "use_sba": True,
        "use_sqc": True,
        "tau_steps": args.tau_steps,
        "sba_tokens": 64,
        "damp_percent": 0.01,
        "use_fused_block": False,
    }
    for _ in range(args.warmup):
        fit_slim_llm_weight(weight, hessian=hessian, activation=activation, **kwargs)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result = fit_slim_llm_weight(weight, hessian=hessian, activation=activation, **kwargs)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result

    samples = []
    for _ in range(args.rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fit_slim_llm_weight(weight, hessian=hessian, activation=activation, **kwargs)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "peak_mib": round((peak - base) / 2**20, 3),
        "latency_ms": round(statistics.median(samples), 3),
        "shape": [args.fit_out, args.fit_in],
        "tau_steps": args.tau_steps,
    }


def _worker(args):
    if args.repo_root is not None:
        sys.path.insert(0, str(Path(args.repo_root).resolve()))
    import gptqmodel

    payload = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "package": gptqmodel.__file__,
    }
    if args.mode in ("fit", "all"):
        payload["fit"] = _measure_fit(args)
    if args.mode in ("forward", "all"):
        payload["forward"] = _measure_forward(args)
    print(json.dumps(payload))
    return 0


def _run_worker(repo_root, args):
    if repo_root is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        if args.repo_root is not None:
            sys.path.insert(0, str(Path(args.repo_root).resolve()))
        import gptqmodel

        payload = {
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "package": gptqmodel.__file__,
        }
        if args.mode in ("fit", "all"):
            payload["fit"] = _measure_fit(args)
        if args.mode in ("forward", "all"):
            payload["forward"] = _measure_forward(args)
        return payload
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(repo_root).resolve())
    env["CUDA_VISIBLE_DEVICES"] = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--mode",
        args.mode,
        "--in-features",
        str(args.in_features),
        "--out-features",
        str(args.out_features),
        "--group-size",
        str(args.group_size),
        "--bits",
        str(args.bits),
        "--fit-out",
        str(args.fit_out),
        "--fit-in",
        str(args.fit_in),
        "--tau-steps",
        str(args.tau_steps),
        "--rounds",
        str(args.rounds),
        "--warmup",
        str(args.warmup),
        "--rows",
        *(str(row) for row in args.rows),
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


def main(argv=None):
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        print("CUDA is required for the SliM-LLM memory benchmark", file=sys.stderr)
        return 1
    if args.worker:
        return _worker(args)
    candidate = _run_worker(None, args)
    baseline = _run_worker(args.baseline_root, args) if args.baseline_root else None
    print(f"GPU: {candidate['device']}  capability={candidate['capability']}")
    print(f"candidate package: {candidate['package']}")
    if baseline:
        print(f"baseline package: {baseline['package']}")
    if "fit" in candidate:
        c = candidate["fit"]
        if baseline:
            b = baseline["fit"]
            print(
                f"fit {c['shape'][0]}x{c['shape'][1]} tau={c['tau_steps']}: "
                f"peak {b['peak_mib']:.1f} -> {c['peak_mib']:.1f} MiB, "
                f"median {b['latency_ms']:.3f} -> {c['latency_ms']:.3f} ms"
            )
        else:
            print(
                f"fit {c['shape'][0]}x{c['shape'][1]} tau={c['tau_steps']}: "
                f"peak {c['peak_mib']:.1f} MiB, median {c['latency_ms']:.3f} ms"
            )
    if "forward" in candidate:
        print(f"forward in={args.in_features} out={args.out_features} bits={args.bits} group={args.group_size} fp16")
        if baseline:
            print(f"{'M':>6} {'scratch B':>10} {'scratch A':>10} {'ms B':>9} {'ms A':>9}")
            for base_row, row in zip(baseline["forward"]["rows"], candidate["forward"]["rows"], strict=True):
                print(
                    f"{row['rows']:6d} {base_row['scratch_mib']:10.1f} "
                    f"{row['scratch_mib']:10.1f} {base_row['latency_ms']:9.3f} "
                    f"{row['latency_ms']:9.3f}"
                )
        else:
            for row in candidate["forward"]["rows"]:
                print(f"M={row['rows']:5d} scratch={row['scratch_mib']:7.1f} MiB latency={row['latency_ms']:7.3f} ms")
    if args.json:
        args.json.write_text(json.dumps({"candidate": candidate, "baseline": baseline}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
