# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure one GPTQ-family layer on MPS under two toggles.

Default mode compares the cached quantizer grid with the per-column rebuild.
``--kernels`` compares the row-parallel Metal block update with the eager
column loop, and ``--gptaq`` runs that comparison through GPTAQ'"'"'s
activation-correction loop. Both modes share every other op, so the difference
is the toggle.

    .venv/bin/python -m tests.benchmark_gptq_layer_mps
    .venv/bin/python -m tests.benchmark_gptq_layer_mps --kernels
    .venv/bin/python -m tests.benchmark_gptq_layer_mps --gptaq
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
from gptqmodel.utils.kernel import KernelConfig, configure_kernel


def _uncached_prepared_grid(self):
    return _replace_zero_scale(self.scale, self.zero)


def _quantize_layer(size: int, samples: int, *, bits: int = 4, group: int = 128):
    device = torch.device("mps")
    generator = torch.Generator().manual_seed(0)
    layer = nn.Linear(size, size, bias=False, dtype=torch.float16, device=device).eval()
    layer.weight.data.copy_(
        torch.randn(size, size, generator=generator, dtype=torch.float16)
    )
    x = torch.randn(samples, size, generator=generator, dtype=torch.float16).to(device)
    x[:, 0] *= 30.0

    solver = GPTQ(layer, qcfg=QuantizeConfig(bits=bits, group_size=group))
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    torch.mps.synchronize()

    started = time.perf_counter()
    result = solver.quantize()
    torch.mps.synchronize()
    return (time.perf_counter() - started) * 1e3, result[0].clone(), result[5]


def _grid_cache_rows(size: int, samples: int, iterations: int):
    """Isolate the grid cache, so the eager column loop is forced here."""

    original = Quantizer._prepared_grid
    rows = []
    try:
        configure_kernel(KernelConfig(mlx_gptq_block=False))
        for label, uncached in (("cached grid", False), ("per-column rebuild", True)):
            Quantizer._prepared_grid = _uncached_prepared_grid if uncached else original
            runs = [_quantize_layer(size, samples)[0] for _ in range(iterations)]
            rows.append((label, statistics.median(runs)))
    finally:
        Quantizer._prepared_grid = original
        configure_kernel(None)
    return rows, None


def _gptaq_solver(size: int, samples: int):
    import copy

    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
    from gptqmodel.quantization.config import GPTAQConfig
    from gptqmodel.quantization.gptaq import GPTAQ

    device = torch.device("mps")
    generator = torch.Generator().manual_seed(0)
    layer = nn.Linear(size, size, bias=False, dtype=torch.float16, device=device).eval()
    layer.weight.data.copy_(
        torch.randn(size, size, generator=generator, dtype=torch.float16)
    )
    x = torch.randn(samples, size, generator=generator, dtype=torch.float16).to(device)
    x[:, 0] *= 30.0
    named = NamedModule(
        copy.deepcopy(layer), name="proj", full_name="model.layers.0.proj", layer_index=0
    )
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    solver = GPTAQ(
        named,
        qcfg=QuantizeConfig(
            bits=4,
            group_size=128,
            sym=True,
            fallback=None,
            gptaq=GPTAQConfig(alpha=0.25),
        ),
    )
    solver.quantizer.configure(perchannel=True)
    solver.H = 2.0 / samples * (x.T.float() @ x.float())
    solver.nsamples = samples
    solver.dXXT = (
        torch.randn(size, size, generator=torch.Generator().manual_seed(7)) * 0.01
    ).to(device)
    return solver


def _gptaq_rows(size: int, samples: int, iterations: int):
    rows = []
    results = []
    try:
        for label, disabled in (("Metal block update", False), ("eager column loop", True)):
            configure_kernel(KernelConfig(mlx_gptq_block=not disabled))
            runs = []
            for _ in range(iterations):
                solver = _gptaq_solver(size, samples)
                torch.mps.synchronize()
                started = time.perf_counter()
                result = solver.quantize(blocksize=128)
                torch.mps.synchronize()
                runs.append((time.perf_counter() - started) * 1e3)
                last = result
            rows.append((label, statistics.median(runs)))
            results.append((last[0].clone(), last[5]))
    finally:
        configure_kernel(None)
    identical = bool(torch.equal(results[0][0], results[1][0]))
    return rows, (identical, results[0][1] == results[1][1])


def _kernel_rows(size: int, samples: int, iterations: int, bits: int):
    rows = []
    results = []
    try:
        for label, disabled in (("Metal block update", False), ("eager column loop", True)):
            configure_kernel(KernelConfig(mlx_gptq_block=not disabled))
            runs = []
            for _ in range(iterations):
                ms, weight, loss = _quantize_layer(size, samples, bits=bits)
                runs.append(ms)
            rows.append((label, statistics.median(runs)))
            results.append((weight, loss))
    finally:
        configure_kernel(None)
    identical = bool(torch.equal(results[0][0], results[1][0]))
    loss_identical = results[0][1] == results[1][1]
    return rows, (identical, loss_identical)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument(
        "--gptaq",
        action="store_true",
        help="compare the Metal block update with the eager loop through GPTAQ",
    )
    parser.add_argument(
        "--kernels",
        action="store_true",
        help="compare the Metal block update with the eager column loop",
    )
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is required")

    if args.gptaq:
        rows, verdict = _gptaq_rows(args.size, args.samples, args.iterations)
    elif args.kernels:
        rows, verdict = _kernel_rows(args.size, args.samples, args.iterations, args.bits)
    else:
        rows, verdict = _grid_cache_rows(args.size, args.samples, args.iterations)

    print(f"| {args.size}x{args.size} layer | Median quantize |")
    print("| --- | ---: |")
    for label, ms in rows:
        print(f"| {label} | {ms:.1f} ms |")
    print(f"\nspeedup: {rows[1][1] / rows[0][1]:.2f}x")
    if verdict is not None:
        print(f"weights bit-identical: {verdict[0]}, avg_loss identical: {verdict[1]}")


if __name__ == "__main__":
    main()
