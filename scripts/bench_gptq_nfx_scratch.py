#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Iterative-GPTQ NFX escape-table retention and packing latency.

The baseline arm reproduces the pre-change ``pack_rows`` wrapper, which
returned a logical ``escapes[:used]`` slice over the full kernel reserve.  The
candidate arm calls the shipped wrapper.  Both arms use the same native
``nfx_pack`` kernel in one process, with alternating A/B rounds through
``scripts/bench_ab.py``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gptqmodel.quantization import gptq_cuda
from gptqmodel.quantization.iterative_nfx import PackedRows, _predict_nf57_overflow, pack_rows
from scripts.bench_ab import ab, format_result


MIB = 1024 * 1024


def _legacy_pack_rows(matrix, stats=None):
    """The pre-change wrapper: return the kernel's escape reserve as a view."""

    def record(reason, used=0, stored=None):
        if stats is not None:
            for key, value in (
                (reason, 1), ("escape_groups", used), ("dense_bytes", matrix.nbytes),
                ("allocated_bytes", matrix.nbytes if stored is None else stored),
            ):
                stats[key] = stats.get(key, 0) + value

    if (
        matrix.device.type != "cuda" or torch.version.hip is not None
        or matrix.dtype not in (torch.float32, torch.float64) or not matrix.is_contiguous()
        or matrix.ndim != 2 or matrix.size(1) % 128 or not 0 < matrix.numel() < 2**31
    ):
        record("unsupported")
        return matrix
    from gptqmodel_nfx import format_for

    spec = format_for(matrix.dtype).SPEC
    pack = gptq_cuda._ITERATIVE.op("nfx_pack")
    try:
        if matrix.dtype == torch.float64 and _predict_nf57_overflow(matrix):
            record("predicted_overflow")
            return matrix
        low, high = torch.aminmax(matrix)
        peak = torch.maximum(low.abs(), high.abs()).view(spec.int_dtype)
        exponent = (peak >> spec.mantissa_bits) & spec.exp_mask
        base = 2 * int(((exponent - 14) // 2).clamp(0, spec.max_exp_base))
        capacity = max(1, matrix.numel() // 8 // (32 if matrix.dtype == torch.float32 else 100))
        packed, escapes, count = pack(matrix, base, capacity)
        used = int(count)
    except torch.cuda.OutOfMemoryError:
        record("oom")
        return matrix
    if used > capacity:
        record("overflow", used)
        return matrix
    record("packed", used, packed.nbytes + escapes.nbytes)
    return PackedRows(packed, escapes[:used], base)


def _retained_bytes(result):
    return (
        result.packed.untyped_storage().nbytes()
        + result.escapes.untyped_storage().nbytes()
    )


def _memory_sample(fn, repeats):
    peaks, retained = [], []
    for _ in range(repeats):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = fn()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - baseline)
        retained.append(_retained_bytes(result))
        del result
    return statistics.median(peaks), statistics.median(retained)


def _decode_equal(dtype, left, right):
    from gptqmodel_nfx import format_for

    codec = format_for(dtype)
    decoded_left = codec.decode(left.packed, left.escapes, left.base // 2)
    decoded_right = codec.decode(right.packed, right.escapes, right.base // 2)
    return torch.equal(decoded_left.view(codec.SPEC.int_dtype),
                       decoded_right.view(codec.SPEC.int_dtype))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--memory-repeats", type=int, default=3)
    parser.add_argument(
        "--shapes",
        default="2048x2048,4096x4096,4096x14336,14336x4096",
        help="comma-separated ROWSxCOLS cases",
    )
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError("NVIDIA CUDA is required")

    shapes = [
        tuple(int(part) for part in spec.lower().split("x"))
        for spec in args.shapes.split(",")
        if spec
    ]
    device = torch.device("cuda", torch.cuda.current_device())

    def sync():
        torch.cuda.synchronize(device)

    # Warm the extension and the allocator before any measurement.
    warm = torch.ones(64, 128, device=device, dtype=torch.float32)
    for _ in range(3):
        _legacy_pack_rows(warm)
        pack_rows(warm)
    del warm

    records = []
    print(
        f"device={torch.cuda.get_device_name(device)} "
        f"torch={torch.__version__} rounds={args.rounds} iters={args.iters} "
        f"memory_repeats={args.memory_repeats}"
    )
    print(
        "dtype shape used_escapes capacity "
        "peak_base_MiB peak_cand_MiB retained_base_MiB retained_cand_MiB "
        "latency_base_ms latency_cand_ms noise_floor verdict"
    )
    for dtype in (torch.float32, torch.float64):
        for rows, cols in shapes:
            torch.manual_seed(7)
            x = torch.randn(rows, cols, device=device, dtype=dtype)

            def baseline(x=x):
                return _legacy_pack_rows(x)

            def candidate(x=x):
                return pack_rows(x)

            assert _decode_equal(dtype, baseline(), candidate())
            sample = candidate()
            used = sample.escapes.shape[0]
            capacity = max(1, x.numel() // 8 // (32 if dtype == torch.float32 else 100))
            logical = sample.packed.nbytes + sample.escapes.nbytes
            del sample
            peak_base, retained_base = _memory_sample(baseline, args.memory_repeats)
            peak_cand, retained_cand = _memory_sample(candidate, args.memory_repeats)
            timing = ab(
                baseline, candidate, rounds=args.rounds, iters=args.iters,
                warmup=args.warmup, warm_gpu_seconds=1.5, warm_gpu_device=device, sync=sync,
            )
            print(
                f"{str(dtype).removeprefix('torch.')} {rows}x{cols} {used} {capacity} "
                f"{peak_base / MIB:.2f} {peak_cand / MIB:.2f} "
                f"{retained_base / MIB:.2f} {retained_cand / MIB:.2f} "
                f"{timing.baseline.median:.3f} {timing.candidate.median:.3f} "
                f"{timing.noise_floor * 100:.1f}% {timing.verdict()}"
            )
            records.append({
                "dtype": str(dtype), "rows": rows, "cols": cols,
                "used_escapes": used, "capacity": capacity,
                "logical_retained_bytes": logical,
                "peak_baseline_bytes": peak_base, "peak_candidate_bytes": peak_cand,
                "retained_baseline_bytes": retained_base,
                "retained_candidate_bytes": retained_cand,
                "latency_baseline_ms": timing.baseline.median,
                "latency_candidate_ms": timing.candidate.median,
                "noise_floor": timing.noise_floor,
                "verdict": timing.verdict(),
            })
            print(format_result(f"  {dtype} {rows}x{cols}", timing))
            del x
            torch.cuda.empty_cache()
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
