#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the JIT Metal linalg ops against native torch on Apple Silicon.

Example:
    python scripts/bench_metal_linalg.py --quick

Each case uses the op's primary measured envelope. The script warms up,
synchronizes the MPS stream, and reports the best-of-N wall time for the Metal
path and the matching ``torch.linalg`` call. It exits cleanly when MLX or MPS
is absent, and prints ``opt-out`` instead of timing an op whose predicate is
always false (currently ``solve``).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@dataclass(frozen=True)
class Case:
    name: str
    shape: str
    supported: Callable[[], bool]
    metal: Callable[[], object] | None
    torch: Callable[[], object] | None
    opt_out: bool = False


@dataclass(frozen=True)
class _NfxCase:
    """A packed-input case; ``metal`` reads packed bytes, ``torch`` decodes first."""

    name: str
    shape: str
    metal: Callable[[], object]
    torch: Callable[[], object]
    packed_bytes: int
    dense_bytes: int


def _sync() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def _best_ms(fn: Callable[[], object], warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _sync()
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def _spd(n: int, *, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=generator).to("mps")
    return a @ a.T + n * torch.eye(n, device="mps")


def _triangular(batch: int, n: int, *, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    dense = torch.randn(batch, n, n, generator=generator).to("mps")
    tri = torch.tril(dense) * 0.01
    diagonal = torch.diagonal(tri, dim1=-2, dim2=-1)
    diagonal.copy_(1.5 + torch.rand(diagonal.shape, generator=generator).to("mps"))
    return tri


def _qa_feedback(width: int, tile: int, *, seed: int = 0):
    """The CPTC YAQA host operands: a permuted-view factor and right side.

    ``columns`` is a permuted view of the contiguous ``width x width`` factor,
    which is what makes the transfer repack expensive (see
    ``solve_triangular._blocked_rows_contiguous``).
    """

    generator = torch.Generator().manual_seed(seed)
    chol = torch.randn(width, width, generator=generator, dtype=torch.float64)
    chol = torch.tril(chol)
    chol.diagonal().add_(3.0)
    groups = width // tile
    diagonal = chol.reshape(groups, tile, groups, tile).diagonal(dim1=0, dim2=2).movedim(-1, 0)
    columns = chol.reshape(width, groups, tile).permute(1, 2, 0)
    return diagonal.mT, columns


def _build_cases(linalg, *, include_eigh: bool) -> list[Case]:
    cases: list[Case] = []

    matrix = _spd(512, seed=1)
    cases.append(
        Case(
            "cholesky",
            "512x512",
            lambda: linalg.cholesky_supported(matrix),
            lambda: linalg.cholesky(matrix),
            lambda: torch.linalg.cholesky(matrix),
        )
    )

    hessian = _spd(2048, seed=2)
    lower = torch.linalg.cholesky(hessian)
    cases.append(
        Case(
            "cholesky_inverse",
            "2048x2048",
            lambda: linalg.cholesky_inverse_supported(lower),
            lambda: linalg.cholesky_inverse(lower),
            lambda: torch.cholesky_inverse(lower),
        )
    )
    cases.append(
        Case(
            "inverse_cholesky_factor",
            "2048x2048",
            lambda: linalg.inverse_cholesky_factor_supported(hessian),
            lambda: linalg.inverse_cholesky_factor(hessian),
            lambda: torch.linalg.cholesky(
                torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
            ),
        )
    )

    n, k, batch = 256, 1024, 8
    factor = _triangular(batch, n, seed=3)
    rhs = torch.randn(batch, n, k, device="mps")
    cases.append(
        Case(
            "solve_triangular",
            f"b={batch}, n={n}, k={k}",
            lambda: linalg.solve_triangular_supported(factor, rhs),
            lambda: linalg.solve_triangular(factor, rhs),
            lambda: torch.linalg.solve_triangular(factor, rhs, upper=False),
        )
    )

    # Host FP64 envelope: the CPTC YAQA feedback layout on the CPU stream.
    for width, tile in ((768, 16), (2048, 8)):
        host_factor, host_rhs = _qa_feedback(width, tile)
        cases.append(
            Case(
                "solve_triangular",
                f"host fp64, groups={width // tile}, n={tile}, k={width}",
                lambda f=host_factor, r=host_rhs: linalg.solve_triangular_supported(
                    f, r, upper=True
                ),
                lambda f=host_factor, r=host_rhs: linalg.solve_triangular(f, r, upper=True),
                lambda f=host_factor, r=host_rhs: torch.linalg.solve_triangular(
                    f, r, upper=True
                ),
            )
        )

    norm_input = torch.randn(8192, 8192, device="mps")
    cases.append(
        Case(
            "vector_norm",
            "8192x8192, ord=3, dim=-1",
            lambda: linalg.vector_norm_supported(norm_input, ord=3, dim=-1),
            lambda: linalg.vector_norm(norm_input, ord=3, dim=-1),
            lambda: torch.linalg.vector_norm(norm_input, ord=3, dim=-1),
        )
    )

    tall = torch.randn(4096, 128, device="mps")
    cases.append(
        Case(
            "qr",
            "4096x128",
            lambda: linalg.qr_supported(tall),
            lambda: linalg.qr(tall),
            lambda: torch.linalg.qr(tall),
        )
    )

    small = torch.randn(64, 64, device="mps")
    cases.append(
        Case(
            "svd",
            "64x64",
            lambda: linalg.svd_supported(small, full_matrices=False),
            lambda: linalg.svd(small, full_matrices=False),
            lambda: torch.linalg.svd(small, full_matrices=False),
        )
    )
    cases.append(
        Case(
            "inv",
            "64x64",
            lambda: linalg.inv_supported(small),
            lambda: linalg.inv(small),
            lambda: torch.linalg.inv(small),
        )
    )
    cases.append(
        Case(
            "inv_ex",
            "64x64",
            lambda: linalg.inv_ex_supported(small),
            lambda: linalg.inv_ex(small),
            lambda: torch.linalg.inv_ex(small),
        )
    )

    system = _spd(64, seed=4)
    rhs8 = torch.randn(64, 8, device="mps")
    cases.append(
        Case(
            "solve_ex",
            "64x64, k=8",
            lambda: linalg.solve_ex_supported(system, rhs8),
            lambda: linalg.solve_ex(system, rhs8),
            lambda: torch.linalg.solve_ex(system, rhs8),
        )
    )

    pinv_input = torch.randn(128, 64, device="mps")
    cases.append(
        Case(
            "pinv",
            "128x64",
            lambda: linalg.pinv_supported(pinv_input),
            lambda: linalg.pinv(pinv_input),
            lambda: torch.linalg.pinv(pinv_input),
        )
    )

    cases.append(
        Case(
            "solve",
            "64x64, k=8",
            lambda: linalg.solve_supported(system, rhs8),
            lambda: linalg.solve(system, rhs8),
            lambda: torch.linalg.solve(system, rhs8),
        )
    )

    if include_eigh:
        eig_input = _spd(128, seed=5)
        cases.append(
            Case(
                "eigh",
                "128x128",
                lambda: linalg.eigh_supported(eig_input),
                lambda: linalg.eigh(eig_input),
                lambda: torch.linalg.eigh(eig_input),
            )
        )

    return cases


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="one warmup and three timed repeats")
    parser.add_argument("--warmup", type=int, default=3, help="warmup calls per arm (default: 3)")
    parser.add_argument("--repeats", type=int, default=7, help="timed calls per arm (default: 7)")
    parser.add_argument(
        "--include-eigh",
        action="store_true",
        help="also time the experimental eigh kernel",
    )
    parser.add_argument(
        "--include-nfx",
        action="store_true",
        help="also time the fused NF12/NF28 packed-input kernels against decode+torch",
    )
    return parser.parse_args()


def _nfx_cases():
    """Fused NFX decode+op versus dense torch on the same matrix.

    The honest baseline is ``torch.linalg`` on the dense operand: a caller who
    already holds packed weights would otherwise decode them and call torch,
    which is dominated by the Python codec and says nothing about the kernel.
    Each case reports the bytes each arm reads.
    """

    import gptqmodel_nfx as nfx
    import gptqmodel_nfx.fused_cholesky as fused_cholesky
    import gptqmodel_nfx.fused_norm as fused_norm
    import gptqmodel_nfx.fused_solve as fused_solve
    from gptqmodel_nfx.nf12 import codec as nf12

    cases = []
    for n in (2048, 4096, 8192):
        weight = torch.randn(n, n, dtype=torch.float32)
        packed, escapes, base = nfx.encode(weight)
        on_device = weight.to("mps")
        handle = (packed.to("mps"), escapes.to("mps"), base)
        cases.append(
            _NfxCase(
                "nfx_norm",
                f"nf28 {n}x{n}",
                lambda handle=handle: fused_norm.vector_norm(
                    handle[0], handle[1], handle[2], torch.float32, ord=2, dim=-1
                ),
                lambda on_device=on_device: torch.linalg.vector_norm(on_device, ord=2, dim=-1),
                packed_bytes=packed.numel(),
                dense_bytes=weight.numel() * 4,
            )
        )

    bf16 = torch.randn(4096, 4096, dtype=torch.bfloat16)
    p12, e12, b12 = nf12.encode(bf16)
    on_device = bf16.to("mps")
    handle12 = (p12.to("mps"), e12.to("mps"), b12)
    cases.append(
        _NfxCase(
            "nfx_norm",
            "nf12 4096x4096",
            lambda: fused_norm.vector_norm(
                handle12[0], handle12[1], handle12[2], torch.bfloat16, ord=2, dim=-1
            ),
            lambda: torch.linalg.vector_norm(on_device.float(), ord=2, dim=-1),
            packed_bytes=p12.numel(),
            dense_bytes=bf16.numel() * 2,
        )
    )

    spd = torch.randn(128, 128)
    spd = spd @ spd.T + 128 * torch.eye(128)
    p_chol, e_chol, b_chol = nfx.encode(spd)
    p_chol_mps, e_chol_mps = p_chol.to("mps"), e_chol.to("mps")
    spd_mps = spd.to("mps")
    cases.append(
        _NfxCase(
            "nfx_cholesky",
            "nf28 128x128",
            lambda: fused_cholesky.cholesky(p_chol_mps, e_chol_mps, b_chol, torch.float32),
            lambda: torch.linalg.cholesky(spd_mps),
            packed_bytes=p_chol.numel(),
            dense_bytes=spd.numel() * 4,
        )
    )

    rhs = torch.randn(128, 8)
    rhs_mps = rhs.to("mps")
    cases.append(
        _NfxCase(
            "nfx_solve",
            "nf28 128x128, k=8",
            lambda: fused_solve.solve(p_chol_mps, e_chol_mps, b_chol, rhs_mps),
            lambda: torch.linalg.solve(spd_mps, rhs_mps),
            packed_bytes=p_chol.numel(),
            dense_bytes=spd.numel() * 4,
        )
    )
    return cases


def main() -> int:
    args = _parse_args()
    warmup = 1 if args.quick else args.warmup
    repeats = 3 if args.quick else args.repeats

    try:
        import mlx.core as mx  # noqa: F401
    except ImportError:
        print("skip: mlx.core is not installed")
        return 0
    if not torch.backends.mps.is_available():
        print("skip: no MPS device")
        return 0

    try:
        import gptqmodel_torch.linalg as linalg
    except ImportError as exc:
        print(f"skip: cannot import gptqmodel_torch.linalg ({exc})")
        return 0

    if not linalg.metal_available():
        print("skip: Metal linear algebra is not available")
        return 0

    cases = _build_cases(linalg, include_eigh=args.include_eigh)
    print(f"{'op':<24} {'shape':<28} {'metal ms':>10} {'torch ms':>10} {'speedup':>9}  status")
    print("-" * 98)
    for case in cases:
        if case.opt_out:
            print(f"{case.name:<24} {case.shape:<28} {'':>10} {'':>10} {'':>9}  opt-out")
            continue
        try:
            supported = case.supported()
        except Exception as exc:  # a predicate must never abort the table
            print(f"{case.name:<24} {case.shape:<28} {'':>10} {'':>10} {'':>9}  skip: {exc}")
            continue
        if not supported:
            print(f"{case.name:<24} {case.shape:<28} {'':>10} {'':>10} {'':>9}  skip (outside envelope)")
            continue
        try:
            metal_ms = _best_ms(case.metal, warmup, repeats)
            torch_ms = _best_ms(case.torch, warmup, repeats)
        except Exception as exc:  # keep the rest of the table running
            print(f"{case.name:<24} {case.shape:<28} {'':>10} {'':>10} {' ':>9}  error: {exc}")
            continue
        speedup = torch_ms / metal_ms if metal_ms else math.inf
        print(
            f"{case.name:<24} {case.shape:<28} {metal_ms:>10.3f} {torch_ms:>10.3f} "
            f"{speedup:>8.2f}x  ok"
        )

    if args.include_nfx:
        try:
            nfx_cases = _nfx_cases()
        except Exception as exc:  # the packed codecs are optional
            print(f"\\nnfx: skip ({type(exc).__name__}: {exc})")
            return 0
        print()
        print(
            f"{'op':<24} {'shape':<28} {'fused ms':>10} {'dense ms':>10} "
            f"{'speedup':>9}  {'packed MB':>9} {'dense MB':>8}"
        )
        print("-" * 108)
        for case in nfx_cases:
            try:
                fused_ms = _best_ms(case.metal, warmup, repeats)
                dense_ms = _best_ms(case.torch, warmup, repeats)
            except Exception as exc:
                print(f"{case.name:<24} {case.shape:<28} {'':>10} {'':>10} {'':>9}  error: {exc}")
                continue
            speedup = dense_ms / fused_ms if fused_ms else math.inf
            packed_mb = case.packed_bytes / 2**20
            dense_mb = case.dense_bytes / 2**20
            print(
                f"{case.name:<24} {case.shape:<28} {fused_ms:>10.3f} {dense_ms:>10.3f} "
                f"{speedup:>8.2f}x  {packed_mb:>9.1f} {dense_mb:>8.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
