# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure one GPTQ layer on MPS with and without the cached quantizer grid.

The column loop quantizes one column at a time and refits the grid once per
group, so a dispatch-bound device pays ``_replace_zero_scale`` once per column
unless the sanitized grid is reused. ``--uncached`` restores the per-column
behaviour so the two runs share every other op.

    .venv/bin/python -m tests.benchmark_gptq_layer_mps
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from torch import nn

from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.quantizer import Quantizer, _replace_zero_scale


def _uncached_prepared_grid(self):
    return _replace_zero_scale(self.scale, self.zero)


def _quantize_layer(size: int, samples: int) -> float:
    device = torch.device("mps")
    generator = torch.Generator().manual_seed(0)
    layer = nn.Linear(size, size, bias=False, dtype=torch.float16, device=device).eval()
    layer.weight.data.copy_(torch.randn(size, size, generator=generator, dtype=torch.float16))
    x = torch.randn(samples, size, generator=generator, dtype=torch.float16).to(device)
    x[:, 0] *= 30.0

    solver = GPTQ(layer, qcfg=QuantizeConfig(bits=4, group_size=128))
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    torch.mps.synchronize()

    started = time.perf_counter()
    solver.quantize()
    torch.mps.synchronize()
    return (time.perf_counter() - started) * 1e3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is required")

    original = Quantizer._prepared_grid
    rows = []
    for label, uncached in (("cached", False), ("uncached", True)):
        Quantizer._prepared_grid = _uncached_prepared_grid if uncached else original
        runs = [_quantize_layer(args.size, args.samples) for _ in range(args.iterations)]
        rows.append((label, statistics.median(runs)))
    Quantizer._prepared_grid = original

    print(f"| {args.size}x{args.size} layer | Median quantize |")
    print("| --- | ---: |")
    for label, ms in rows:
        print(f"| {label} | {ms:.1f} ms |")
    print(f"\nspeedup: {rows[1][1] / rows[0][1]:.2f}x")


if __name__ == "__main__":
    main()
