# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare NF57 paths against a high-precision mpmath reference.

The throughput benchmark uses native CPU fp64 as its reference, which cannot
show CPU fp64's own rounding error.  This script computes the projection at
80 decimal digits with mpmath and reports each path's error against it:

    CPU fp64  (native Metal host CPU GEMM)
    NF57 exact (Metal 2-limb / 3-product double-double GEMV)
    NF57 fast  (Metal six fp32 limb GEMMs)
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import mpmath as mp
import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptqmodel_nfx.mlx import MlxNF28Linear, MlxNF57Linear  # noqa: E402


def reference(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> list[list[mp.mpf]]:
    mp.mp.dps = 80
    xm = [[mp.mpf(v) for v in row] for row in x]
    wm = [[mp.mpf(v) for v in row] for row in w]
    bm = [mp.mpf(v) for v in b]
    out = []
    for i in range(len(xm)):
        row = []
        for j in range(len(wm)):
            acc = mp.mpf(0)
            for k in range(len(xm[i])):
                acc += xm[i][k] * wm[j][k]
            row.append(acc + bm[j])
        out.append(row)
    return out


def errors(actual: np.ndarray, ref: list[list[mp.mpf]]) -> tuple[float, float]:
    worst_abs = 0.0
    worst_rel = 0.0
    for i in range(actual.shape[0]):
        for j in range(actual.shape[1]):
            exact = ref[i][j]
            got = mp.mpf(float(actual[i, j]))
            diff = abs(got - exact)
            worst_abs = max(worst_abs, float(diff))
            if exact != 0:
                worst_rel = max(worst_rel, float(diff / abs(exact)))
    return worst_abs, worst_rel


def main() -> None:
    shapes = ((2, 8, 64), (4, 16, 256))
    print(f"{'M':>3} {'N':>3} {'K':>4} {'path':>12} {'max abs':>11} {'max rel':>11}")
    for m, n, k in shapes:
        torch.manual_seed(0)
        x = torch.randn(m, k, dtype=torch.float64)
        w = torch.randn(n, k, dtype=torch.float64)
        b = torch.randn(n, dtype=torch.float64)
        ref = reference(x.numpy(), w.numpy(), b.numpy())

        a = mx.array(x.numpy(), dtype=mx.float64)
        l57 = MlxNF57Linear.from_torch(w, b)
        with mx.stream(mx.cpu):
            y_cpu = np.array(a @ mx.array(w.numpy(), dtype=mx.float64).T + b.numpy())
        y_exact2 = np.array(l57(a, backend="gpu", limbs=2))
        y_exact3 = np.array(l57(a, backend="gpu", limbs=3))
        y_fast = np.array(l57(a, fast=True))

        l28 = MlxNF28Linear.from_torch(w.float(), b.float())
        y28 = np.array(l28(mx.array(x.float().numpy())))
        ref32 = reference(x.float().double().numpy(), w.float().double().numpy(), b.float().double().numpy())

        for name, value, target in (
            ("CPU fp64", y_cpu, ref),
            ("NF57 exact2", y_exact2, ref),
            ("NF57 exact3", y_exact3, ref),
            ("NF57 fast", y_fast, ref),
            ("NF28 (fp32)", y28, ref32),
        ):
            abs_err, rel_err = errors(value, target)
            print(f"{m:>3} {n:>3} {k:>4} {name:>12} {abs_err:>11.3e} {rel_err:>11.3e}")


if __name__ == "__main__":
    main()
