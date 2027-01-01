#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure SliM-LLM solver, processor and inference scratch memory and latency.

Peak memory is ``torch.cuda.max_memory_allocated`` around one call, excluding
prepared inputs.  For linear forwards the returned output bytes are subtracted
so ``scratch_mib`` is transient scratch; the solver peak includes the returned
quantized weight plane.  Latency is the median of synchronized CUDA-event
batches.  Pass ``--baseline-root`` to run the same measurements in a checkout of
the baseline tree.

Usage:
    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_slim_llm_memory.py --baseline-root /tmp/slim-base
    # Alternating candidate/base subprocess rounds with IQR/median noise:
    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_slim_llm_memory.py --baseline-root /tmp/slim-base \
        --alternating-rounds 5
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
    parser.add_argument(
        "--mode",
        choices=("fit", "forward", "processor", "quantize", "pack", "all"),
        default="all",
    )
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--fit-out", type=int, default=2048)
    parser.add_argument("--fit-in", type=int, default=4096)
    parser.add_argument("--tau-steps", type=int, default=50)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--pack-rows", type=int, default=11008)
    parser.add_argument("--pack-cols", type=int, default=128)
    parser.add_argument("--rows", type=int, nargs="+", default=DEFAULT_ROWS)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--alternating-rounds",
        type=int,
        default=0,
        help="When >0, run candidate and baseline subprocesses alternating N times.",
    )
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


def _processor_fixture(rows, cols, device):
    from types import SimpleNamespace

    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.looper.slim_llm_processor import SlimLLMProcessor
    from gptqmodel.quantization.config import CalibrationConfig, SlimLLMConfig
    from gptqmodel.quantization.slim_llm_codec import SLIM_LLM_LAYOUT_VERSION

    generator = torch.Generator(device=device).manual_seed(20261230)
    replay = torch.randn((rows, cols), generator=generator, dtype=torch.float32, device=device)
    linear = torch.nn.Linear(cols, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn((rows, cols), generator=generator, dtype=torch.float16, device=device)
        )
    source = linear.weight.data.clone()
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)
    payload = (
        torch.zeros(max(1, rows * cols // 4), dtype=torch.uint8, device=device),
        torch.full(((cols + 127) // 128,), 3, dtype=torch.uint8, device=device),
        torch.ones(rows, (cols + 127) // 128, dtype=torch.float16, device=device),
        torch.zeros(rows, (cols + 127) // 128, dtype=torch.float16, device=device),
    )

    class _Task:
        nsamples = 1

        def quantize(self):
            codes, group_bits, scales, zeros = payload
            result = SimpleNamespace(
                codes=codes,
                group_bits=group_bits,
                scales=scales,
                zeros=zeros,
                quantized_weight=replay,
                in_features=cols,
                out_features=rows,
                base_bits=3,
                group_size=128,
                layout_version=SLIM_LLM_LAYOUT_VERSION,
                stats={"damp": 0.01},
            )
            return result, 1.0, 0.0

        def free(self):
            pass

    processor = SlimLLMProcessor(
        tokenizer=None,
        qcfg=SlimLLMConfig(bits=3, group_size=128),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.tasks["proj"] = _Task()
    processor.record_stat_row = lambda *args, **kwargs: None
    return named, linear, source, processor


def _measure_processor(args):
    rows, cols = args.fit_out, args.fit_in
    named, linear, source, processor = _processor_fixture(rows, cols, "cuda")
    for _ in range(args.warmup):
        with torch.no_grad():
            linear.weight.data.copy_(source)
        named.state.clear()
        processor.process(named)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        linear.weight.data.copy_(source)
    named.state.clear()
    base = torch.cuda.memory_allocated()
    processor.process(named)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()

    samples = []
    for _ in range(args.rounds):
        with torch.no_grad():
            linear.weight.data.copy_(source)
        named.state.clear()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        processor.process(named)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "peak_mib": round((peak - base) / 2**20, 3),
        "latency_ms": round(statistics.median(samples), 3),
        "shape": [rows, cols],
    }


def _measure_quantize(args):
    from gptqmodel import OffloadConfig
    from gptqmodel.quantization.config import SlimLLMConfig
    from gptqmodel.quantization.slim_llm import SlimLLM

    rows, cols = args.fit_out, args.fit_in
    generator = torch.Generator(device="cuda").manual_seed(20261230)
    linear = torch.nn.Linear(cols, rows, bias=False, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn((rows, cols), generator=generator, dtype=torch.float32, device="cuda")
        )
    activation = torch.randn(args.tokens, cols, dtype=torch.float32)
    config = SlimLLMConfig(
        bits=args.bits,
        group_size=args.group_size,
        use_sba=False,
        use_sqc=False,
        tau_steps=1,
        sba_tokens=args.tokens,
        offload=OffloadConfig(enabled=False),
    )

    def make_task():
        task = SlimLLM(linear, qcfg=config)
        task.finalize_hessian = lambda target_device=None: None
        task._slim_batches = {0: activation}
        return task

    for _ in range(args.warmup):
        make_task().quantize()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result, _, _ = make_task().quantize()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result

    samples = []
    for _ in range(args.rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result, _, _ = make_task().quantize()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del result
    return {
        "peak_mib": round((peak - base) / 2**20, 3),
        "latency_ms": round(statistics.median(samples), 3),
        "shape": [rows, cols],
        "tokens": args.tokens,
    }


def _measure_pack(args):
    from gptqmodel.quantization.slim_llm_codec import pack_codes

    rows, cols, bits = args.pack_rows, args.pack_cols, args.bits
    generator = torch.Generator(device="cuda").manual_seed(20261230)
    codes = torch.randint(
        0, 1 << bits, (rows, cols), generator=generator, dtype=torch.int64, device="cuda"
    )
    for _ in range(args.warmup):
        pack_codes(codes, bits)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    packed = pack_codes(codes, bits)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del packed

    samples = []
    for _ in range(args.rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            pack_codes(codes, bits)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 10.0)
    return {
        "peak_mib": round((peak - base) / 2**20, 3),
        "latency_ms": round(statistics.median(samples), 4),
        "shape": [rows, cols],
        "bits": bits,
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
    if args.mode in ("processor", "all"):
        payload["processor"] = _measure_processor(args)
    if args.mode in ("quantize", "all"):
        payload["quantize"] = _measure_quantize(args)
    if args.mode in ("pack", "all"):
        payload["pack"] = _measure_pack(args)
    print(json.dumps(payload))
    return 0


def _run_worker(repo_root, args, *, mode=None, rounds=None, warmup=None):
    mode = args.mode if mode is None else mode
    rounds = args.rounds if rounds is None else rounds
    warmup = args.warmup if warmup is None else warmup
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
        if mode in ("fit", "all"):
            payload["fit"] = _measure_fit(args)
        if mode in ("forward", "all"):
            payload["forward"] = _measure_forward(args)
        if mode in ("processor", "all"):
            payload["processor"] = _measure_processor(args)
        if mode in ("quantize", "all"):
            payload["quantize"] = _measure_quantize(args)
        if mode in ("pack", "all"):
            payload["pack"] = _measure_pack(args)
        return payload
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(repo_root).resolve())
    env["CUDA_VISIBLE_DEVICES"] = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--mode",
        mode,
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
        "--tokens",
        str(args.tokens),
        "--pack-rows",
        str(args.pack_rows),
        "--pack-cols",
        str(args.pack_cols),
        "--rounds",
        str(rounds),
        "--warmup",
        str(warmup),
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


def _iqr_ratio(values):
    values = sorted(float(value) for value in values)
    median = statistics.median(values)
    if median <= 0.0:
        return 0.0
    if len(values) >= 4:
        quartiles = statistics.quantiles(values, n=4, method="inclusive")
        return max(0.0, (quartiles[2] - quartiles[0]) / median)
    return (values[-1] - values[0]) / median


def _median_payload(payloads):
    first = payloads[0]
    combined = {
        "device": first["device"],
        "capability": first["capability"],
        "package": first["package"],
    }
    noise = {}
    if "fit" in first:
        peaks = [p["fit"]["peak_mib"] for p in payloads]
        latencies = [p["fit"]["latency_ms"] for p in payloads]
        combined["fit"] = {
            **{key: first["fit"][key] for key in ("shape", "tau_steps")},
            "peak_mib": round(statistics.median(peaks), 3),
            "latency_ms": round(statistics.median(latencies), 3),
        }
        noise["fit_latency"] = round(_iqr_ratio(latencies), 4)
    if "forward" in first:
        rows = first["forward"]["rows"]
        combined_rows = []
        noise_rows = {}
        for index, row in enumerate(rows):
            scratches = [p["forward"]["rows"][index]["scratch_mib"] for p in payloads]
            latencies = [p["forward"]["rows"][index]["latency_ms"] for p in payloads]
            combined_rows.append(
                {
                    "rows": row["rows"],
                    "scratch_mib": round(statistics.median(scratches), 3),
                    "latency_ms": round(statistics.median(latencies), 4),
                }
            )
            noise_rows[str(row["rows"])] = round(_iqr_ratio(latencies), 4)
        combined["forward"] = {
            key: first["forward"][key]
            for key in first["forward"]
            if key != "rows"
        }
        combined["forward"]["rows"] = combined_rows
        noise["forward_latency"] = noise_rows
    for key in ("processor", "quantize", "pack"):
        if key not in first:
            continue
        peaks = [p[key]["peak_mib"] for p in payloads]
        latencies = [p[key]["latency_ms"] for p in payloads]
        combined[key] = {
            **{
                field: first[key][field]
                for field in first[key]
                if field not in ("peak_mib", "latency_ms")
            },
            "peak_mib": round(statistics.median(peaks), 3),
            "latency_ms": round(statistics.median(latencies), 4),
        }
        noise[f"{key}_latency"] = round(_iqr_ratio(latencies), 4)
    combined["noise"] = noise
    return combined


def _run_alternating(args):
    candidate_root = Path(__file__).resolve().parents[1]
    candidate_rounds = []
    baseline_rounds = []
    for round_index in range(args.alternating_rounds):
        order = [("candidate", candidate_root), ("baseline", args.baseline_root)]
        if round_index % 2:
            order.reverse()
        for label, root in order:
            payload = _run_worker(
                root,
                args,
                mode=args.mode,
                rounds=1,
                warmup=args.warmup,
            )
            (candidate_rounds if label == "candidate" else baseline_rounds).append(payload)
    return _median_payload(candidate_rounds), _median_payload(baseline_rounds)


def main(argv=None):
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        print("CUDA is required for the SliM-LLM memory benchmark", file=sys.stderr)
        return 1
    if args.worker:
        return _worker(args)
    if args.alternating_rounds > 0 and args.baseline_root is not None:
        candidate, baseline = _run_alternating(args)
    else:
        candidate = _run_worker(None, args)
        baseline = _run_worker(args.baseline_root, args) if args.baseline_root else None
    print(f"GPU: {candidate['device']}  capability={candidate['capability']}")
    print(f"candidate package: {candidate['package']}")
    if baseline:
        print(f"baseline package: {baseline['package']}")
        if "noise" in candidate:
            print(f"candidate noise (IQR/median): {candidate['noise']}")
            print(f"baseline noise (IQR/median): {baseline['noise']}")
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
    for key in ("processor", "quantize", "pack"):
        if key not in candidate:
            continue
        c = candidate[key]
        if baseline:
            b = baseline[key]
            print(
                f"{key} {c['shape'][0]}x{c['shape'][1]}: "
                f"peak {b['peak_mib']:.1f} -> {c['peak_mib']:.1f} MiB, "
                f"median {b['latency_ms']:.3f} -> {c['latency_ms']:.3f} ms"
            )
        else:
            print(
                f"{key} {c['shape'][0]}x{c['shape'][1]}: "
                f"peak {c['peak_mib']:.1f} MiB, median {c['latency_ms']:.3f} ms"
            )
    if args.json:
        args.json.write_text(json.dumps({"candidate": candidate, "baseline": baseline}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
