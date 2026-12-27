#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the CPTC CPU encoder against the FP32 Torch reference.

Each weight shape is flattened into ``out_features * ceil(in_features /
block_size)`` independent blocks. The script times the native CPU kernel and
the Torch reference search on the same blocks and reports medians, so the
speedup is measured rather than extrapolated.

Usage::

    python scripts/benchmark_cptc_cpu.py --threads 8
    python scripts/benchmark_cptc_cpu.py --shape 128x128 --shape 512x512
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from gptqmodel.quantization.cptc import (
    CPTCSpec,
    decode_e2m5,
    gaussian_table,
    state_indices,
    viterbi_encode,
)
from gptqmodel.utils import cptc_cpu


def _decoded_table(spec: CPTCSpec) -> torch.Tensor:
    table = gaussian_table(spec, "cpu")
    indices = state_indices(
        torch.arange(1 << spec.trellis_depth),
        torch.tensor(spec.coefficients(), dtype=torch.int32),
        spec.shift,
    )
    values = decode_e2m5(table)
    return torch.cat((values, -values[:-1].flip(0)))[indices]


def _median_seconds(call, reps: int) -> float:
    call()
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        call()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", action="append", default=None, help="weight shape as OUTxIN, repeatable")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--trellis-depth", type=int, default=16)
    parser.add_argument("--native-reps", type=int, default=5)
    parser.add_argument("--reference-reps", type=int, default=1)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    shapes = args.shape or ["128x128", "512x512"]
    spec = CPTCSpec(bits=args.bits, block_size=args.block_size, trellis_depth=args.trellis_depth)
    decoded = _decoded_table(spec)
    ops = cptc_cpu.cpu_ops()
    isa = "unavailable" if ops is None else cptc_cpu.ISA_NAMES.get(ops.isa(), "unknown")
    print(
        f"threads={torch.get_num_threads()} bits={spec.bits} block={spec.block_size} "
        f"depth={spec.trellis_depth} cpu_encoder={isa}"
    )

    for shape in shapes:
        out_features, in_features = (int(part) for part in shape.lower().split("x"))
        blocks = out_features * spec.blocks(in_features)
        generator = torch.Generator().manual_seed(0)
        targets = torch.randn((blocks, spec.block_size), generator=generator)

        native = (
            _median_seconds(
                lambda: viterbi_encode(targets, decoded, spec, native=ops),
                args.native_reps,
            )
            if ops is not None
            else float("nan")
        )
        reference = _median_seconds(
            lambda: viterbi_encode(targets, decoded, spec, native=None),
            args.reference_reps,
        )
        speedup = reference / native if ops is not None else float("nan")
        print(
            f"{shape}: blocks={blocks} torch={reference * 1e3:.1f} ms "
            f"native={native * 1e3:.1f} ms speedup={speedup:.1f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
