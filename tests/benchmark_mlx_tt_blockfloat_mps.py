# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure the MLX block-float linear against the torch MPS path.

Accuracy is reported first, against the torch result on the same codes: a
decode that is faster but not bit-identical is not a drop-in replacement.
Speed is the median of warm runs of one full forward (decode plus matmul) on
both sides, so the comparison includes the weight rebuild that neither path
can skip.

    .venv/bin/python -m tests.benchmark_mlx_tt_blockfloat_mps --size 4096
"""

from __future__ import annotations

import argparse
import copy
import statistics
import time

import numpy as np
import torch


def _relative(actual, expected) -> float:
    actual = np.asarray(actual, np.float64)
    expected = np.asarray(expected, np.float64)
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def _median_ms(fn, iterations: int, sync) -> float:
    for _ in range(3):
        fn()
    sync()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        sync()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--bits", type=int, default=4, choices=[2, 4, 8])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8, 48, 128, 512])
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--cpu", action="store_true", help="also time the CPU fallback")
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is required")

    import mlx.core as mx

    from gptqmodel.nn_modules.qlinear.mlx_tt_blockfloat import MlxTTBlockfloatLinear
    from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
    from gptqmodel.utils.backend import BACKEND
    from gptqmodel.utils.tt_blockfloat_quant import quantize_blockfloat

    size = args.size
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(size, size, generator=generator) * 0.02
    grid = quantize_blockfloat(weight, args.bits)[0]
    module = TTBlockfloatLinear(
        bits=args.bits,
        in_features=size,
        out_features=size,
        bias=False,
        backend=BACKEND.TT_BLOCKFLOAT,
        block_axis="in",
    )
    module.load_codes_from(grid)
    host_module = copy.deepcopy(module) if args.cpu else None
    module = module.to("mps")

    mlx_linear = MlxTTBlockfloatLinear(
        size,
        size,
        module.codes.cpu().numpy(),
        module.exponents.cpu().numpy(),
        tuple(int(v) for v in module.code_shape),
        bits=args.bits,
        block=module.block,
        block_axis="in",
    )

    accuracy_rows = []
    speed_rows = []
    for rows in args.rows:
        x = torch.randn(rows, size, generator=torch.Generator().manual_seed(rows)).to("mps")

        def torch_forward():
            return torch.nn.functional.linear(x, module.dequantize(dtype=torch.float32))

        mlx_x = mx.array(x.cpu().numpy()).astype(mx.float32)

        def mlx_forward():
            return mx.eval(mlx_linear(mlx_x))

        expected = torch_forward().cpu().numpy()
        actual = np.array(mlx_linear(mlx_x))
        accuracy_rows.append((rows, _relative(actual, expected)))

        torch_ms = _median_ms(torch_forward, args.iterations, torch.mps.synchronize)
        mlx_ms = _median_ms(mlx_forward, args.iterations, mx.synchronize)
        cpu_ms = None
        if host_module is not None:
            host_x = x.cpu()
            cpu_ms = _median_ms(
                lambda: torch.nn.functional.linear(
                    host_x, host_module.dequantize(dtype=torch.float32)
                ),
                max(3, args.iterations // 3),
                lambda: None,
            )
        speed_rows.append((rows, cpu_ms, torch_ms, mlx_ms))

    print(f"| {args.bits}-bit, {size}x{size} | relative L2 vs torch |")
    print("| --- | ---: |")
    for rows, error in accuracy_rows:
        print(f"| {rows} tokens | {error:.2e} |")

    print()
    if args.cpu:
        print("| Tokens | Torch CPU | Torch MPS | MLX | MLX vs fastest Torch |")
        print("| ---: | ---: | ---: | ---: | ---: |")
        for rows, cpu_ms, torch_ms, mlx_ms in speed_rows:
            fastest = min(cpu_ms, torch_ms)
            print(
                f"| {rows} | {cpu_ms:.2f} ms | {torch_ms:.2f} ms | **{mlx_ms:.2f} ms** "
                f"| **{fastest / mlx_ms:.2f}x** |"
            )
    else:
        print("| Tokens | Torch MPS | MLX | Speedup |")
        print("| ---: | ---: | ---: | ---: |")
        for rows, _, torch_ms, mlx_ms in speed_rows:
            print(
                f"| {rows} | {torch_ms:.2f} ms | **{mlx_ms:.2f} ms** "
                f"| **{torch_ms / mlx_ms:.2f}x** |"
            )


if __name__ == "__main__":
    main()
