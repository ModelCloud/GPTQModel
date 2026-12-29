# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded scratch for the VQRound solver.

The solver used to materialize full-size temporary planes for the rectified
sigmoid, residual initialization, code assembly, decoding, hardening and loss,
plus a full-size finiteness mask.  These tests pin the bounded scratch peaks and
prove parity with independent full-plane formulas: bitwise for elementwise
stages and within the `1e-6` oracle tolerance for transcendental tiles.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.quantization.vqround import (
    VQRoundGrid,
    assemble_codes,
    decode_codes,
    hessian_residual_init,
    inverse_rectified_sigmoid,
    rtn_residual_init,
    vector_quantize_rounding,
    vqround_solve,
)


MIB = 1024 * 1024


def _grid(rows, columns, *, device="cpu", dtype=torch.float32, scale=0.5, zero=2.0):
    return VQRoundGrid(
        0,
        columns,
        torch.full((rows,), scale, dtype=dtype, device=device),
        torch.full((rows,), zero, dtype=dtype, device=device),
        7,
    )


def _measure_peak(device, fn):
    """Return (peak additional bytes, output) for one call on CPU or CUDA."""

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - baseline, out
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as profiler:
        out = fn()
    live = 0
    peak = 0
    for event in profiler.events():
        live += getattr(event, "self_cpu_memory_usage", 0) or 0
        if live > peak:
            peak = live
    return peak, out


# ---------------------------------------------------------------------------
# Independent full-plane references
# ---------------------------------------------------------------------------


def _ref_inverse(value, *, gamma=-0.1, zeta=1.1):
    work = value.to(dtype=torch.float64 if value.dtype is torch.float64 else torch.float32)
    lower = work.new_tensor(math.log(-gamma))
    upper = work.new_tensor(math.log(zeta - 1.0))
    alpha = torch.logaddexp(work.log(), lower) - torch.logaddexp(torch.log1p(-work), upper)
    if zeta == 1.0 - gamma:
        alpha.masked_fill_(work == 0.5, 0.0)
    return alpha


def _ref_row(value, rows, device, dtype):
    tensor = value.to(device=device, dtype=dtype)
    return tensor.reshape(1).expand(rows) if tensor.numel() == 1 else tensor.reshape(rows)


def _ref_rtn(weight, grids):
    dtype = torch.float64 if weight.dtype is torch.float64 else torch.float32
    work = weight.to(dtype=dtype, device=weight.device)
    base = torch.empty_like(work)
    residual = torch.empty_like(work)
    for grid in grids:
        scale = _ref_row(grid.scale, weight.shape[0], weight.device, dtype)
        block = work[:, grid.start : grid.end] / scale.unsqueeze(1)
        floored = torch.floor(block)
        base[:, grid.start : grid.end] = floored
        residual[:, grid.start : grid.end] = (block - floored).clamp(0.0, 1.0)
    return base, residual


def _ref_bounds(grid, rows, device, dtype):
    low = (
        torch.zeros(rows, dtype=dtype, device=device)
        if grid.code_lo is None
        else _ref_row(grid.code_lo, rows, device, dtype)
    )
    high = (
        torch.full((rows,), float(grid.maxq), dtype=dtype, device=device)
        if grid.code_hi is None
        else _ref_row(grid.code_hi, rows, device, dtype)
    )
    return low, high


def _ref_assemble(base, rounding, grids):
    dtype = torch.float64 if base.dtype is torch.float64 or rounding.dtype is torch.float64 else torch.float32
    work_base = base.to(dtype=dtype)
    work_rounding = rounding.to(dtype=dtype)
    codes = torch.empty_like(work_base)
    rows = base.shape[0]
    for grid in grids:
        zero = _ref_row(grid.zero, rows, base.device, dtype)
        low, high = _ref_bounds(grid, rows, base.device, dtype)
        block = work_base[:, grid.start : grid.end] + work_rounding[:, grid.start : grid.end]
        block = block + zero.unsqueeze(1)
        codes[:, grid.start : grid.end] = torch.clamp(block, min=low.unsqueeze(1), max=high.unsqueeze(1))
    return codes


def _ref_decode(codes, grids):
    dtype = torch.float64 if codes.dtype is torch.float64 else torch.float32
    work = codes.to(dtype=dtype)
    decoded = torch.empty_like(work)
    rows = codes.shape[0]
    for grid in grids:
        scale = _ref_row(grid.scale, rows, codes.device, dtype)
        zero = _ref_row(grid.zero, rows, codes.device, dtype)
        block = work[:, grid.start : grid.end] - zero.unsqueeze(1)
        decoded[:, grid.start : grid.end] = scale.unsqueeze(1) * block
    return decoded


def _ref_vector_quantize_one_center(residual, *, vector_dim, gamma, zeta):
    clipped = residual.clamp(0.0, 1.0)
    alpha = _ref_inverse(clipped, gamma=gamma, zeta=zeta)
    flat = alpha.reshape(-1)
    pad = (-flat.numel()) % vector_dim
    if pad:
        flat = torch.cat((flat, flat.new_zeros(pad)), dim=0)
    vectors = flat.reshape(-1, vector_dim)
    dtype = torch.float64 if vectors.dtype is torch.float64 else torch.float32
    center = (vectors.to(dtype=torch.float64).sum(dim=0, keepdim=True) / vectors.shape[0]).to(dtype)
    rebuilt = center.expand(vectors.shape[0], vector_dim).reshape(-1)[: alpha.numel()]
    labels = torch.zeros(vectors.shape[0], dtype=torch.long, device=vectors.device)
    return rebuilt.reshape(alpha.shape), center, labels


def _ref_hessian(weight, factor, grids, blocksize):
    dtype = torch.float64 if weight.dtype is torch.float64 or factor.dtype is torch.float64 else torch.float32
    rows, columns = weight.shape
    work = weight.to(dtype=dtype).clone()
    upper = factor.to(dtype=dtype)
    base = torch.empty_like(work)
    residual = torch.empty_like(work)
    grid = grids[0]
    scale = _ref_row(grid.scale, rows, weight.device, dtype)
    zero = _ref_row(grid.zero, rows, weight.device, dtype)
    low, high = _ref_bounds(grid, rows, weight.device, dtype)
    for start in range(0, columns, blocksize):
        end = min(start + blocksize, columns)
        block = work[:, start:end].clone()
        errors = torch.zeros_like(block)
        for offset in range(end - start):
            column = start + offset
            current = block[:, offset]
            quotient = current / scale
            floored = torch.floor(quotient)
            code = torch.clamp(torch.round(quotient) + zero, min=low, max=high)
            quantized = scale * (code - zero)
            error = (current - quantized) / upper[column, column]
            base[:, column] = floored
            residual[:, column] = torch.clamp(quotient - floored - error / scale, 0.0, 1.0)
            block[:, offset:] = block[:, offset:] - error.unsqueeze(1) * upper[column, column:end].unsqueeze(0)
            errors[:, offset] = error
        if end < columns:
            work[:, end:] = work[:, end:] - errors @ upper[start:end, end:]
    return base, residual


# ---------------------------------------------------------------------------
# Peak bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inverse_rectified_sigmoid_peak_is_bounded(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    residual = torch.rand(2048, 2048, device=device)
    peak, output = _measure_peak(device, lambda: inverse_rectified_sigmoid(residual))
    assert output.shape == residual.shape
    # Full-plane version held 3 planes (48 MiB); bounded version holds the
    # 16 MiB output plus chunk scratch.
    assert peak <= 40 * MIB, f"{peak / MIB:.1f} MiB exceeds 40 MiB"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rtn_residual_init_peak_is_bounded(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    weight = torch.randn(2048, 2048, device=device)
    grid = _grid(2048, 2048, device=device)
    peak, (base, residual) = _measure_peak(device, lambda: rtn_residual_init(weight, [grid]))
    assert base.shape == residual.shape == weight.shape
    # Full-plane version held 6 planes (96 MiB); bounded version holds the two
    # 16 MiB outputs plus chunk scratch.
    assert peak <= 64 * MIB, f"{peak / MIB:.1f} MiB exceeds 64 MiB"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_assemble_and_decode_codes_peak_is_bounded(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    base = torch.randint(-5, 10, (2048, 2048), device=device).float()
    rounding = torch.rand(2048, 2048, device=device)
    grid = _grid(2048, 2048, device=device)

    def run():
        codes = assemble_codes(base, rounding, [grid])
        return decode_codes(codes, [grid])

    peak, decoded = _measure_peak(device, run)
    assert decoded.shape == base.shape
    # Full-plane version held 4 planes (64 MiB); bounded version holds the two
    # 16 MiB outputs plus chunk scratch.
    assert peak <= 48 * MIB, f"{peak / MIB:.1f} MiB exceeds 48 MiB"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vector_quantize_rounding_peak_is_bounded(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    residual = torch.rand(2048, 2048, device=device)
    peak, result = _measure_peak(
        device,
        lambda: vector_quantize_rounding(
            residual,
            vector_dim=8,
            codebook_size=16,
            kmeans_iters=1,
            chunk_elements=1 << 20,
        ),
    )
    assert result.alpha.shape == residual.shape
    # Full-plane version held 4 planes (64 MiB); bounded version holds the
    # 16 MiB output plus the bounded k-means chunk scratch.
    assert peak <= 48 * MIB, f"{peak / MIB:.1f} MiB exceeds 48 MiB"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vqround_solve_peak_is_bounded(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(123)
    weight = torch.randn(2048, 2048, device=device)
    grid = _grid(2048, 2048)

    def run():
        return vqround_solve(
            weight,
            grids=[grid],
            factor=None,
            initialization="rtn",
            vector_dim=8,
            codebook_size=2,
            kmeans_iters=1,
        )

    peak, solution = _measure_peak(device, run)
    assert solution.quantized.shape == weight.shape
    # Full-plane version held 132 MiB; bounded version holds the two output
    # planes, the reused residual plane, and the k-means scratch.
    assert peak <= 112 * MIB, f"{peak / MIB:.1f} MiB exceeds 112 MiB"


# ---------------------------------------------------------------------------
# Bitwise parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inverse_rectified_sigmoid_chunked_matches_full_plane(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(7)
    # More than the 1M-element work budget, so the implementation must chunk.
    residual = torch.rand(1200, 1000, device=device)
    actual = inverse_rectified_sigmoid(residual, gamma=-0.1, zeta=1.1)
    expected = _ref_inverse(residual, gamma=-0.1, zeta=1.1)
    # Transcendental kernels can differ by a few ulps when chunked under
    # multithreaded CPU execution; stay within the quantization tolerance.
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    symmetric = inverse_rectified_sigmoid(residual, gamma=-0.5, zeta=1.5)
    torch.testing.assert_close(symmetric, _ref_inverse(residual, gamma=-0.5, zeta=1.5), rtol=1e-6, atol=1e-6)
    # The exact half tie remains exactly zero, so hardening is unchanged.
    tie = torch.tensor([0.5], device=device, dtype=torch.float32)
    assert float(inverse_rectified_sigmoid(tie, gamma=-0.5, zeta=1.5)) == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rtn_residual_init_chunked_matches_full_plane(dtype):
    torch.manual_seed(11)
    weight = torch.randn(1200, 1000, dtype=dtype)
    rows = weight.shape[0]
    grids = [
        VQRoundGrid(
            0,
            400,
            torch.rand(rows, dtype=dtype) * 0.5 + 0.2,
            torch.rand(rows, dtype=dtype) * 4,
            7,
        ),
        VQRoundGrid(
            400,
            1000,
            torch.rand(rows, dtype=dtype) * 0.3 + 0.1,
            torch.rand(rows, dtype=dtype) * 3,
            7,
            code_lo=torch.full((rows,), 1.0, dtype=dtype),
            code_hi=torch.full((rows,), 6.0, dtype=dtype),
        ),
    ]
    actual_base, actual_residual = rtn_residual_init(weight, grids)
    expected_base, expected_residual = _ref_rtn(weight, grids)
    assert torch.equal(actual_base, expected_base)
    assert torch.equal(actual_residual, expected_residual)


@pytest.mark.parametrize(
    "base_dtype,rounding_dtype",
    [(torch.float32, torch.float32), (torch.float64, torch.float32)],
)
def test_assemble_and_decode_codes_chunked_matches_full_plane(base_dtype, rounding_dtype):
    torch.manual_seed(13)
    base = torch.randint(-5, 10, (1200, 1000)).to(base_dtype)
    rounding = torch.rand(1200, 1000, dtype=rounding_dtype)
    rows = base.shape[0]
    grids = [
        VQRoundGrid(
            0,
            400,
            torch.rand(rows, dtype=torch.float64) * 0.5 + 0.2,
            torch.rand(rows, dtype=torch.float64) * 4,
            7,
            code_lo=torch.full((rows,), 1.0, dtype=torch.float64),
            code_hi=torch.full((rows,), 6.0, dtype=torch.float64),
        ),
        VQRoundGrid(
            400,
            1000,
            torch.rand(rows, dtype=torch.float64) * 0.3 + 0.1,
            torch.rand(rows, dtype=torch.float64) * 3,
            7,
        ),
    ]
    actual_codes = assemble_codes(base, rounding, grids)
    expected_codes = _ref_assemble(base, rounding, grids)
    assert torch.equal(actual_codes, expected_codes)
    actual_decoded = decode_codes(actual_codes, grids)
    expected_decoded = _ref_decode(expected_codes, grids)
    assert torch.equal(actual_decoded, expected_decoded)


@pytest.mark.parametrize(
    "shape,vector_dim",
    [((1200, 1000), 8), ((5, 7), 4), ((3, 3), 8)],
)
@pytest.mark.parametrize(
    "dtype,device",
    [
        (torch.float32, "cpu"),
        (torch.float64, "cpu"),
        (torch.float32, "cuda"),
    ],
)
def test_vector_quantize_rounding_matches_independent_oracle(shape, vector_dim, dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(17)
    residual = torch.rand(*shape, dtype=dtype, device=device)
    before = residual.clone()
    result = vector_quantize_rounding(
        residual,
        vector_dim=vector_dim,
        codebook_size=1,
        kmeans_iters=2,
        chunk_elements=1 << 24,
    )
    expected_alpha, expected_centers, expected_labels = _ref_vector_quantize_one_center(
        residual, vector_dim=vector_dim, gamma=-0.1, zeta=1.1
    )
    torch.testing.assert_close(result.alpha, expected_alpha, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(result.centers, expected_centers, rtol=1e-6, atol=1e-6)
    assert torch.equal(result.labels, expected_labels)
    # The public call must not overwrite its input.
    assert torch.equal(residual, before)


@pytest.mark.parametrize(
    "weight_dtype,blocksize",
    [(torch.float32, 3), (torch.float64, 4), (torch.float32, 1)],
)
def test_hessian_residual_init_chunked_matches_full_plane(weight_dtype, blocksize):
    torch.manual_seed(19)
    rows, columns = 7, 9
    weight = torch.randn(rows, columns, dtype=weight_dtype) * 0.7
    factor = torch.randn(columns, columns, dtype=weight_dtype)
    factor = factor.triu() + torch.eye(columns, dtype=weight_dtype) * 0.5
    grid = VQRoundGrid(
        0,
        columns,
        torch.rand(rows, dtype=weight_dtype) * 0.5 + 0.2,
        torch.rand(rows, dtype=weight_dtype) * 4,
        7,
    )
    actual_base, actual_residual = hessian_residual_init(weight, factor, [grid], blocksize=blocksize)
    expected_base, expected_residual = _ref_hessian(weight, factor, [grid], blocksize=blocksize)
    assert torch.equal(actual_base, expected_base)
    assert torch.equal(actual_residual, expected_residual)


@pytest.mark.parametrize(
    "device,vector_dim",
    [("cpu", 1), ("cpu", 4), ("cuda", 1), ("cuda", 4)],
)
def test_vqround_solve_matches_independent_oracle(device, vector_dim):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(23)
    weight = torch.randn(4, 6, device=device) * 0.8
    grid = VQRoundGrid(
        0,
        6,
        torch.full((4,), 0.25, device=device),
        torch.full((4,), 2.0, device=device),
        7,
        code_lo=torch.full((4,), 1.0, device=device),
        code_hi=torch.full((4,), 6.0, device=device),
    )
    solution = vqround_solve(
        weight,
        grids=[grid],
        factor=None,
        initialization="rtn",
        vector_dim=vector_dim,
        codebook_size=1,
        kmeans_iters=2,
    )
    expected_base, expected_residual = _ref_rtn(weight, [grid])
    expected_alpha, _centers, _labels = _ref_vector_quantize_one_center(
        expected_residual, vector_dim=vector_dim, gamma=-0.1, zeta=1.1
    )
    rounding = (expected_alpha >= 0).to(dtype=expected_alpha.dtype)
    expected_codes = _ref_assemble(expected_base, rounding, [grid])
    expected_quantized = _ref_decode(expected_codes, [grid])
    assert torch.equal(solution.codes, expected_codes)
    assert torch.equal(solution.quantized, expected_quantized)
