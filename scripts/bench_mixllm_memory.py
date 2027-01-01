#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure MixLLM quantization and inference scratch memory and latency.

Peak memory is ``torch.cuda.max_memory_allocated`` around one call, excluding
prepared inputs.  Quantization includes the returned packed payload and replay
weight plane.  Linear forward subtracts the returned output bytes so
``scratch_mib`` is transient scratch.  Latency is the median of synchronized
CUDA-event runs.  Pass ``--baseline-root`` to run the same measurements in a
checkout of the baseline tree.

Usage:
    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_mixllm_memory.py --baseline-root /tmp/mixllm-base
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

from gptqmodel import OffloadConfig
from gptqmodel.utils.load_policy import PlacementConfig


DEFAULT_ROWS = [1, 4, 16, 512, 2048, 8192]


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--mode", choices=("quantize", "forward", "all"), default="all")
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--fit-in", type=int, default=4096)
    parser.add_argument("--fit-out", type=int, default=4096)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--rows", type=int, nargs="+", default=DEFAULT_ROWS)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--alternate",
        action="store_true",
        help="run baseline and candidate worker rounds in alternating order",
    )
    parser.add_argument("--json", type=Path, default=None)
    return parser.parse_args(argv)


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def _prepare_forward_module(in_features, out_features, dtype):
    from gptqmodel.nn_modules.qlinear.mixllm import MixLLMLinear

    torch.manual_seed(20261230)
    module = MixLLMLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        group_size=128,
        dtype=dtype,
        bias_dtype=dtype,
    ).cuda()
    generator = torch.Generator(device="cuda")
    generator.manual_seed(7)
    high_rows = max(1, out_features // 10)
    low_rows = out_features - high_rows
    groups = in_features // 128
    module.mixllm_w4_codes = torch.randint(
        0,
        256,
        (low_rows, in_features // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    module.mixllm_w4_scales = (torch.rand((low_rows, groups), device="cuda", generator=generator) * 0.5 + 0.5).half()
    module.mixllm_w4_zeros = torch.randint(
        0,
        16,
        (low_rows, groups),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    module.mixllm_w8_codes = torch.randint(
        -127,
        128,
        (high_rows, in_features),
        dtype=torch.int8,
        device="cuda",
        generator=generator,
    )
    module.mixllm_w8_scales = (torch.rand((high_rows, groups), device="cuda", generator=generator) * 0.5 + 0.5).half()
    perm = torch.randperm(out_features, device="cuda", generator=generator)
    module.mixllm_w4_indices = perm[:low_rows].to(torch.int32)
    module.mixllm_w8_indices = perm[low_rows:].to(torch.int32)
    module.bias = torch.randn(out_features, dtype=dtype, device="cuda", generator=generator)
    module._packed_validated = True
    return module


def _measure_quantize(args):
    from gptqmodel.quantization.config import MixLLMConfig
    from gptqmodel.quantization.mixllm import MixLLM

    torch.manual_seed(20261230)
    linear = torch.nn.Linear(args.fit_in, args.fit_out, bias=False).cuda()
    qcfg = MixLLMConfig(
        bits=4,
        high_bits=8,
        group_size=128,
        high_percent=10,
        use_clip=True,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cuda"),
    )
    high_rows = [row for row in range(args.fit_out) if row % 10 == 0]
    for _ in range(args.warmup):
        result, _, _ = MixLLM(module=linear, qcfg=qcfg, high_rows=high_rows).quantize()
        del result
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result, _, _ = MixLLM(module=linear, qcfg=qcfg, high_rows=high_rows).quantize()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result

    samples = []
    for _ in range(args.rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result, _, _ = MixLLM(module=linear, qcfg=qcfg, high_rows=high_rows).quantize()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del result
    return {
        "peak_mib": round((peak - base) / 2**20, 3),
        "latency_ms": round(statistics.median(samples), 3),
        "shape": [args.fit_out, args.fit_in],
    }


def _measure_forward(args):
    dtype = _dtype(args.dtype)
    module = _prepare_forward_module(args.in_features, args.out_features, dtype)
    rows_out = []
    with torch.inference_mode():
        for rows in args.rows:
            x = torch.randn(rows, args.in_features, dtype=dtype, device="cuda")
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
        "dtype": args.dtype,
        "decode_tile": int(module.DECODE_TILE_VALUES),
        "activation_chunk": int(getattr(module, "ACTIVATION_CHUNK_VALUES", 0)),
        "rows": rows_out,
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
    if args.mode in ("quantize", "all"):
        payload["quantize"] = _measure_quantize(args)
    if args.mode in ("forward", "all"):
        payload["forward"] = _measure_forward(args)
    return payload


def _run_worker(repo_root, args, *, rounds=None):
    if repo_root is None:
        args.repo_root = Path(__file__).resolve().parents[1]
        return _worker(args)
    if rounds is None:
        rounds = args.rounds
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
        "--fit-in",
        str(args.fit_in),
        "--fit-out",
        str(args.fit_out),
        "--dtype",
        args.dtype,
        "--repo-root",
        str(Path(repo_root).resolve()),
        "--rounds",
        str(rounds),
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


def _merge_rounds(runs):
    merged = {
        "device": runs[0]["device"],
        "capability": runs[0]["capability"],
        "package": runs[0]["package"],
    }
    if "quantize" in runs[0]:
        merged["quantize"] = {
            "peak_mib": round(
                statistics.median(run["quantize"]["peak_mib"] for run in runs), 3
            ),
            "latency_ms": round(
                statistics.median(run["quantize"]["latency_ms"] for run in runs), 3
            ),
            "shape": runs[0]["quantize"]["shape"],
        }
    if "forward" in runs[0]:
        rows = []
        for index, row in enumerate(runs[0]["forward"]["rows"]):
            rows.append(
                {
                    "rows": row["rows"],
                    "scratch_mib": round(
                        statistics.median(
                            run["forward"]["rows"][index]["scratch_mib"] for run in runs
                        ),
                        3,
                    ),
                    "latency_ms": round(
                        statistics.median(
                            run["forward"]["rows"][index]["latency_ms"] for run in runs
                        ),
                        4,
                    ),
                }
            )
        merged["forward"] = {
            "dtype": runs[0]["forward"]["dtype"],
            "decode_tile": runs[0]["forward"]["decode_tile"],
            "activation_chunk": runs[0]["forward"]["activation_chunk"],
            "rows": rows,
        }
    return merged


def _run_alternating(args):
    candidate_root = Path(__file__).resolve().parents[1]
    candidate_runs = []
    baseline_runs = []
    for round_index in range(args.rounds):
        order = (
            ("baseline", "candidate")
            if round_index % 2 == 0
            else ("candidate", "baseline")
        )
        for arm in order:
            root = args.baseline_root if arm == "baseline" else candidate_root
            result = _run_worker(root, args, rounds=1)
            if arm == "baseline":
                baseline_runs.append(result)
            else:
                candidate_runs.append(result)
    return _merge_rounds(candidate_runs), _merge_rounds(baseline_runs)


def main(argv=None):
    args = _parse_args(argv)
    if args.worker:
        print(json.dumps(_worker(args)))
        return 0
    if not torch.cuda.is_available():
        print("CUDA is required for the MixLLM memory benchmark", file=sys.stderr)
        return 1
    if args.alternate:
        if args.baseline_root is None:
            print("--alternate requires --baseline-root", file=sys.stderr)
            return 2
        candidate, baseline = _run_alternating(args)
    else:
        candidate = _run_worker(None, args)
        baseline = _run_worker(args.baseline_root, args) if args.baseline_root else None
    print(f"GPU: {candidate['device']}  capability={candidate['capability']}")
    print(f"candidate package: {candidate['package']}")
    if baseline:
        print(f"baseline package: {baseline['package']}")
    if "quantize" in candidate:
        c = candidate["quantize"]
        if baseline:
            b = baseline["quantize"]
            print(
                f"quantize {c['shape'][0]}x{c['shape'][1]}: "
                f"peak {b['peak_mib']:.1f} -> {c['peak_mib']:.1f} MiB, "
                f"median {b['latency_ms']:.3f} -> {c['latency_ms']:.3f} ms"
            )
        else:
            print(
                f"quantize {c['shape'][0]}x{c['shape'][1]}: "
                f"peak {c['peak_mib']:.1f} MiB, median {c['latency_ms']:.3f} ms"
            )
    if "forward" in candidate:
        c = candidate["forward"]
        print(f"forward in={args.in_features} out={args.out_features} dtype={c['dtype']} group=128")
        if baseline:
            b = baseline["forward"]
            print(f"{'M':>6} {'scratch B':>10} {'scratch A':>10} {'ms B':>9} {'ms A':>9}")
            for base_row, row in zip(b["rows"], c["rows"], strict=True):
                print(
                    f"{row['rows']:6d} {base_row['scratch_mib']:10.1f} "
                    f"{row['scratch_mib']:10.1f} {base_row['latency_ms']:9.3f} "
                    f"{row['latency_ms']:9.3f}"
                )
        else:
            for row in c["rows"]:
                print(f"M={row['rows']:5d} scratch={row['scratch_mib']:7.1f} MiB latency={row['latency_ms']:7.3f} ms")
    if args.json:
        args.json.write_text(json.dumps({"candidate": candidate, "baseline": baseline}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
