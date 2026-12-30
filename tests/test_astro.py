# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent numerical oracles for the Astro weight preprocessor.

Expected values are computed from arXiv:2602.07596v1 with a separate FP64
NumPy implementation (bisection for the L1-ball projection), not from the
production sorting and projection code.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gptqmodel.quantization.astro import astro_preprocess, prox_l_infinity_groups


def _oracle_prox(v: np.ndarray, radius: float) -> np.ndarray:
    """Proximal operator of ``radius * ||.||_inf`` by bisection."""

    v = np.asarray(v, dtype=np.float64)
    if radius <= 0.0:
        return v.copy()
    if np.abs(v).sum() <= radius:
        return np.zeros_like(v)
    lo, hi = 0.0, float(np.abs(v).max())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        residual = np.maximum(np.abs(v) - mid, 0.0).sum() - radius
        if residual > 0.0:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    return np.sign(v) * np.minimum(np.abs(v), theta)


def _group_width(columns: int, group_size: int) -> int:
    return columns if group_size <= 0 else min(int(group_size), columns)


def _group_amplitudes(hessian: np.ndarray, width: int) -> np.ndarray:
    diagonal = np.diag(np.asarray(hessian, dtype=np.float64))
    amplitudes = []
    for start in range(0, diagonal.size, width):
        energy = float(diagonal[start : start + width].sum())
        amplitudes.append(np.sqrt(max(energy, 0.0)))
    return np.asarray(amplitudes, dtype=np.float64)


def _oracle_astro(
    weight: np.ndarray,
    hessian: np.ndarray,
    *,
    beta: float,
    iterations: int,
    group_size: int,
    hessian_scale: float = 1.0,
) -> np.ndarray:
    """Independent FP64 reference of the paper's Astro objective and solver."""

    w0 = np.asarray(weight, dtype=np.float64)
    h = np.asarray(hessian, dtype=np.float64) * hessian_scale
    if iterations <= 0 or beta <= 0.0 or w0.size == 0:
        return w0.copy()
    eigmax = float(np.linalg.eigvalsh(h)[-1])
    if eigmax <= 0.0:
        if np.count_nonzero(h) == 0:
            return w0.copy()
        raise ValueError("oracle requires a positive Hessian eigenvalue")
    eta = 1.0 / eigmax
    columns = w0.shape[1]
    width = _group_width(columns, group_size)
    amplitudes = _group_amplitudes(h, width)
    if amplitudes.sum() == 0.0:
        return w0.copy()
    alpha = amplitudes / amplitudes.mean()
    radii = eta * beta * alpha
    starts = list(range(0, columns, width))
    u = w0.copy()
    for _ in range(iterations):
        v = u - eta * ((u - w0) @ h)
        nxt = np.empty_like(v)
        for row in range(v.shape[0]):
            for index, start in enumerate(starts):
                end = min(start + width, columns)
                nxt[row, start:end] = _oracle_prox(v[row, start:end], float(radii[index]))
        u = nxt
    return u


def _objective(
    weight: np.ndarray,
    w0: np.ndarray,
    hessian: np.ndarray,
    beta: float,
    group_size: int,
) -> float:
    h = np.asarray(hessian, dtype=np.float64)
    difference = np.asarray(weight, dtype=np.float64) - np.asarray(w0, dtype=np.float64)
    quadratic = 0.5 * float(np.einsum("ij,jk,ik->", difference, h, difference))
    columns = difference.shape[1]
    width = _group_width(columns, group_size)
    amplitudes = _group_amplitudes(h, width)
    if amplitudes.sum() == 0.0:
        return quadratic
    alpha = amplitudes / amplitudes.mean()
    weights = np.asarray(weight, dtype=np.float64)
    regularizer = 0.0
    for row in range(weights.shape[0]):
        for index, start in enumerate(range(0, columns, width)):
            end = min(start + width, columns)
            regularizer += alpha[index] * float(np.abs(weights[row, start:end]).max())
    return quadratic + beta * regularizer


@pytest.mark.parametrize(
    "vector,radius,expected",
    [
        ([3.0, -3.0, 1.0], 2.0, [2.0, -2.0, 1.0]),
        ([0.5, -0.5], 2.0, [0.0, 0.0]),
        ([1.5, -1.5], 2.0, [0.5, -0.5]),
        ([1.0, -1.0], 2.0, [0.0, 0.0]),
        ([3.0, -1.0], 0.25, [2.75, -1.0]),
        ([3.0, -3.0, 1.0], 0.0, [3.0, -3.0, 1.0]),
        ([2.0, 2.0, -2.0, -2.0, 1.0], 3.0, None),
        ([3.0, -3.0, 1.0], 7.0, [0.0, 0.0, 0.0]),
    ],
    ids=[
        "spec-example",
        "inside-ball",
        "half-boundary",
        "exact-boundary",
        "one-step-radius",
        "zero-radius",
        "ties",
        "ball-boundary",
    ],
)
def test_prox_l_infinity_groups_boundaries(vector, radius, expected):
    values = torch.tensor([vector], dtype=torch.float64)
    before = values.clone()
    got = prox_l_infinity_groups(values, radius)[0]
    if expected is None:
        expected = _oracle_prox(np.asarray(vector, dtype=np.float64), radius)
    torch.testing.assert_close(
        got,
        torch.tensor(expected, dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )
    assert torch.equal(values, before)


def test_prox_l_infinity_groups_ties_follow_original_positions():
    first = torch.tensor([[2.0, -2.0, 1.0]], dtype=torch.float64)
    second = torch.tensor([[-2.0, 2.0, 1.0]], dtype=torch.float64)
    got_first = prox_l_infinity_groups(first, 2.5)
    got_second = prox_l_infinity_groups(second, 2.5)
    assert torch.equal(got_first, got_second[:, [1, 0, 2]])
    assert torch.equal(got_first, prox_l_infinity_groups(first, 2.5))
    expected = _oracle_prox(first[0].numpy(), 2.5)
    torch.testing.assert_close(
        got_first[0],
        torch.from_numpy(expected),
        atol=1e-12,
        rtol=0.0,
    )


def test_prox_l_infinity_groups_broadcasts_leading_radii():
    values = torch.tensor(
        [
            [[3.0, -3.0, 1.0, 0.0], [1.0, -1.0, 2.0, -2.0]],
            [[0.5, -0.5, 0.25, -0.25], [4.0, -4.0, 2.0, -2.0]],
        ],
        dtype=torch.float64,
    )
    radii = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
    before = values.clone()
    got = prox_l_infinity_groups(values, radii)
    for group in range(2):
        radius = float(radii[group, 0])
        for row in range(2):
            expected = _oracle_prox(values[group, row].numpy(), radius)
            torch.testing.assert_close(
                got[group, row],
                torch.from_numpy(expected),
                atol=1e-12,
                rtol=0.0,
            )
    assert torch.equal(values, before)

    per_row = torch.tensor([[3.0, -3.0, 1.0], [1.0, -1.0, 2.0]], dtype=torch.float64)
    row_radii = torch.tensor([0.0, 2.0], dtype=torch.float64)
    got_rows = prox_l_infinity_groups(per_row, row_radii)
    for row in range(2):
        expected = _oracle_prox(per_row[row].numpy(), float(row_radii[row]))
        torch.testing.assert_close(
            got_rows[row],
            torch.from_numpy(expected),
            atol=1e-12,
            rtol=0.0,
        )


def test_prox_l_infinity_groups_accumulates_beyond_fp32_range():
    values = torch.tensor([[2e38, -2e38, 1e37]], dtype=torch.float32)
    got = prox_l_infinity_groups(values, 1e38)
    expected = _oracle_prox(values.double().numpy()[0], 1e38)
    torch.testing.assert_close(
        got[0],
        torch.tensor(expected, dtype=torch.float32),
        atol=0.0,
        rtol=1e-6,
    )

    wide = torch.tensor([[3e38, -3e38]], dtype=torch.float32)
    got_wide = prox_l_infinity_groups(wide, 4e38)
    expected_wide = _oracle_prox(wide.double().numpy()[0], 4e38)
    torch.testing.assert_close(
        got_wide[0],
        torch.tensor(expected_wide, dtype=torch.float32),
        atol=0.0,
        rtol=1e-6,
    )


def test_prox_l_infinity_groups_preserves_large_fp64_ties():
    values = torch.tensor([[1e308, -1e308], [3.0, -2.0]], dtype=torch.float64)
    radii = torch.tensor([1e308, 0.5], dtype=torch.float64)
    # Both tied magnitudes absorb half the first radius. Only the largest
    # magnitude in the control row absorbs the second radius.
    expected = torch.tensor([[5e307, -5e307], [2.5, -2.0]], dtype=torch.float64)
    torch.testing.assert_close(prox_l_infinity_groups(values, radii), expected, rtol=1e-15, atol=0.0)


def test_astro_one_step_raw_and_normalized_units():
    weight = torch.tensor([[3.0, -3.0, 1.0]], dtype=torch.float64)
    before = weight.clone()

    raw = astro_preprocess(
        weight,
        4.0 * torch.eye(3, dtype=torch.float64),
        beta=8.0,
        iterations=1,
        group_size=-1,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )
    normalized = astro_preprocess(
        weight,
        torch.eye(3, dtype=torch.float64),
        beta=2.0,
        iterations=1,
        group_size=-1,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )
    expected = torch.tensor([[2.0, -2.0, 1.0]], dtype=torch.float64)
    torch.testing.assert_close(raw, expected, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(normalized, expected, atol=1e-12, rtol=0.0)
    assert torch.equal(weight, before)


def test_astro_first_step_uses_group_activation_ratios_and_swaps():
    weight = torch.tensor([[3.0, 0.0, 3.0, 0.0]], dtype=torch.float64)
    x_first = torch.tensor(
        [[2.0, 2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]],
        dtype=torch.float64,
    )
    x_second = torch.tensor(
        [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 2.0]],
        dtype=torch.float64,
    )
    hessian_first = x_first.T @ x_first
    hessian_second = x_second.T @ x_second
    first = astro_preprocess(
        weight,
        hessian_first,
        beta=6.0,
        iterations=1,
        group_size=2,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )
    second = astro_preprocess(
        weight,
        hessian_second,
        beta=6.0,
        iterations=1,
        group_size=2,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )
    expected_first = _oracle_astro(
        weight.numpy(),
        hessian_first.numpy(),
        beta=6.0,
        iterations=1,
        group_size=2,
    )
    expected_second = _oracle_astro(
        weight.numpy(),
        hessian_second.numpy(),
        beta=6.0,
        iterations=1,
        group_size=2,
    )
    torch.testing.assert_close(first, torch.from_numpy(expected_first), atol=1e-12, rtol=0.0)
    torch.testing.assert_close(second, torch.from_numpy(expected_second), atol=1e-12, rtol=0.0)
    torch.testing.assert_close(
        first,
        torch.tensor([[2.0, 0.0, 2.5, 0.0]], dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )
    torch.testing.assert_close(
        second,
        torch.tensor([[2.5, 0.0, 2.0, 0.0]], dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )


@pytest.mark.parametrize("group_size", [-1, 1, 2, 3, 5, 8])
def test_astro_matches_fp64_oracle_for_groups_and_tail(group_size):
    generator = torch.Generator().manual_seed(101 + group_size)
    rows, columns = 5, 7
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64)
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float64)
    hessian = factor.T @ factor
    weight_before = weight.clone()
    hessian_before = hessian.clone()
    beta = 0.37
    iterations = 4

    got = astro_preprocess(
        weight,
        hessian,
        beta=beta,
        iterations=iterations,
        group_size=group_size,
        hessian_scale=1.0,
        work_dtype=torch.float64,
        device="cpu",
    )
    expected = _oracle_astro(
        weight.numpy(),
        hessian.numpy(),
        beta=beta,
        iterations=iterations,
        group_size=group_size,
    )
    assert np.max(np.abs(got.numpy() - expected)) <= 1e-10
    assert torch.equal(weight, weight_before)
    assert torch.equal(hessian, hessian_before)


def test_astro_matches_fp64_oracle_rank_deficient_and_repeated_peaks():
    generator = torch.Generator().manual_seed(203)
    rows, columns = 4, 7
    factor = torch.randn((3, columns), generator=generator, dtype=torch.float64)
    hessian = factor.T @ factor
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64)
    weight[0] = torch.tensor(
        [3.0, 3.0, -3.0, -3.0, 0.5, -0.5, 1.0], dtype=torch.float64
    )
    beta = 0.8
    iterations = 5

    got = astro_preprocess(
        weight,
        hessian,
        beta=beta,
        iterations=iterations,
        group_size=3,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )
    expected = _oracle_astro(
        weight.numpy(),
        hessian.numpy(),
        beta=beta,
        iterations=iterations,
        group_size=3,
    )
    assert np.max(np.abs(got.numpy() - expected)) <= 1e-10


def test_astro_zero_beta_zero_iterations_and_zero_hessian_preserve_weight():
    weight = torch.randn(
        (3, 4), generator=torch.Generator().manual_seed(3), dtype=torch.float32
    )
    hessian = torch.eye(4, dtype=torch.float32)

    zero_beta = astro_preprocess(
        weight, hessian, beta=0.0, iterations=3, group_size=2, work_dtype=torch.float64
    )
    zero_iterations = astro_preprocess(
        weight, hessian, beta=0.5, iterations=0, group_size=2, work_dtype=torch.float32
    )
    zero_hessian = astro_preprocess(
        weight,
        torch.zeros_like(hessian),
        beta=0.5,
        iterations=3,
        group_size=2,
        work_dtype=torch.float32,
    )
    assert torch.equal(zero_beta, weight)
    assert torch.equal(zero_iterations, weight)
    assert torch.equal(zero_hessian, weight)


def test_astro_partial_zero_group_counts_in_the_alpha_mean():
    weight = torch.tensor([[3.0, 0.0, 3.0, 0.0]], dtype=torch.float64)
    hessian = torch.diag(torch.tensor([4.0, 4.0, 0.0, 0.0], dtype=torch.float64))
    got = astro_preprocess(
        weight,
        hessian,
        beta=4.0,
        iterations=1,
        group_size=2,
        work_dtype=torch.float64,
    )
    expected = _oracle_astro(
        weight.numpy(),
        hessian.numpy(),
        beta=4.0,
        iterations=1,
        group_size=2,
    )
    torch.testing.assert_close(got, torch.from_numpy(expected), atol=1e-12, rtol=0.0)
    torch.testing.assert_close(
        got,
        torch.tensor([[1.0, 0.0, 3.0, 0.0]], dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )


def test_astro_gptq_hessian_scale_conversion():
    weight = torch.tensor([[2.5, -1.25, 0.75]], dtype=torch.float64)
    raw_hessian = torch.tensor(
        [[2.0, 0.5, -0.2], [0.5, 1.5, 0.3], [-0.2, 0.3, 1.0]],
        dtype=torch.float64,
    )
    samples = 8
    gptq_hessian = raw_hessian * (2.0 / samples)

    from_raw = astro_preprocess(
        weight,
        raw_hessian,
        beta=0.02,
        iterations=2,
        group_size=2,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )
    from_gptq = astro_preprocess(
        weight,
        gptq_hessian,
        beta=0.02,
        iterations=2,
        group_size=2,
        hessian_scale=samples / 2.0,
        work_dtype=torch.float64,
    )
    torch.testing.assert_close(from_raw, from_gptq, atol=1e-12, rtol=0.0)


def test_astro_raw_objective_scale_invariance():
    weight = torch.tensor([[3.0, -1.0], [0.5, 2.0]], dtype=torch.float64)
    eye = torch.eye(2, dtype=torch.float64)

    base = astro_preprocess(
        weight,
        4.0 * eye,
        beta=1.0,
        iterations=3,
        group_size=-1,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )
    scaled = astro_preprocess(
        weight,
        16.0 * eye,
        beta=4.0,
        iterations=3,
        group_size=-1,
        hessian_scale=1.0,
        work_dtype=torch.float64,
    )
    torch.testing.assert_close(base, scaled, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("exponent", [0, 127, -137])
def test_astro_normalizes_hessian_before_narrowing(exponent):
    weight = torch.tensor([[3.0, -1.0]])
    # Rank-one Gram matrix: the normalized gradient couples both columns.
    # At exponent 127 its entries fit FP32 but its largest eigenvalue does not.
    scale = 2.0 ** exponent
    hessian = torch.full((2, 2), scale, dtype=torch.float64).float()
    expected = _oracle_astro(weight.numpy(), np.ones((2, 2)), beta=0.5, iterations=3, group_size=-1)
    actual = astro_preprocess(weight, hessian, beta=0.5 * scale, iterations=3)
    torch.testing.assert_close(actual, torch.from_numpy(expected).float(), atol=1e-6, rtol=0.0)
    assert torch.equal(hessian.double(), torch.full((2, 2), scale, dtype=torch.float64))


def test_astro_mps_solver_uses_host_for_fp64_operations():
    weight = torch.tensor([[3.0, -1.0, 2.0]])
    hessian = torch.tensor([[2.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 1.5]])
    expected = _oracle_astro(weight.numpy(), hessian.numpy(), beta=0.6, iterations=3, group_size=2)
    actual = astro_preprocess(
        weight, hessian, beta=0.6, iterations=3, group_size=2, device="mps"
    )
    assert actual.device == weight.device
    torch.testing.assert_close(actual, torch.from_numpy(expected).float(), atol=1e-6, rtol=0.0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires an MPS device")
def test_astro_mps_auto_returns_preprocessed_weight_to_mps():
    weight = torch.tensor([[3.0, -1.0, 2.0]])
    hessian = torch.tensor([[2.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 1.5]])
    expected = _oracle_astro(weight.numpy(), hessian.numpy(), beta=0.6, iterations=3, group_size=2)
    actual = astro_preprocess(weight.to("mps"), hessian.to("mps"), beta=0.6, iterations=3, group_size=2)
    assert actual.device.type == "mps"
    assert actual.dtype == weight.dtype
    torch.testing.assert_close(actual.cpu(), torch.from_numpy(expected).float(), atol=1e-6, rtol=0.0)


def test_astro_fp32_is_independent_of_cpu_autocast():
    weight = torch.tensor([[3.125, -1.25, 0.75]], dtype=torch.float32)
    hessian = torch.tensor(
        [[2.0, 0.5, -0.2], [0.5, 1.5, 0.3], [-0.2, 0.3, 1.0]],
        dtype=torch.float32,
    )
    expected = _oracle_astro(
        weight.numpy(),
        hessian.numpy(),
        beta=0.37,
        iterations=5,
        group_size=2,
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = astro_preprocess(
            weight,
            hessian,
            beta=0.37,
            iterations=5,
            group_size=2,
        )
    torch.testing.assert_close(
        actual,
        torch.from_numpy(expected).float(),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf")])
def test_astro_rejects_nonfinite_weight(bad_weight):
    weight = torch.zeros((2, 3), dtype=torch.float64)
    weight[0, 0] = bad_weight
    with pytest.raises(ValueError, match="non-finite"):
        astro_preprocess(
            weight,
            torch.eye(3, dtype=torch.float64),
            beta=0.1,
            iterations=1,
            group_size=1,
            work_dtype=torch.float64,
        )


@pytest.mark.parametrize("bad_hessian", [float("nan"), float("inf")])
def test_astro_rejects_nonfinite_hessian(bad_hessian):
    hessian = torch.eye(3, dtype=torch.float64)
    hessian[1, 1] = bad_hessian
    with pytest.raises(ValueError, match="non-finite"):
        astro_preprocess(
            torch.zeros((2, 3), dtype=torch.float64),
            hessian,
            beta=0.1,
            iterations=1,
            group_size=1,
            work_dtype=torch.float64,
        )


def test_astro_rejects_non_psd_largest_eigenvalue():
    hessian = -torch.eye(2, dtype=torch.float64)
    with pytest.raises(ValueError, match="positive"):
        astro_preprocess(
            torch.zeros((2, 2), dtype=torch.float64),
            hessian,
            beta=0.1,
            iterations=1,
            group_size=-1,
            work_dtype=torch.float64,
        )


def test_astro_rejects_narrowing_overflow_after_dtype_conversion():
    weight = torch.zeros((2, 4), dtype=torch.float64)
    weight[1, 0] = 1e300
    with pytest.raises(ValueError, match="non-finite"):
        astro_preprocess(
            weight,
            torch.eye(4, dtype=torch.float64),
            beta=0.1,
            iterations=1,
            group_size=2,
            work_dtype=torch.float32,
        )


def test_astro_handles_noncontiguous_weight():
    generator = torch.Generator().manual_seed(13)
    storage = torch.randn((6, 4), generator=generator, dtype=torch.float64)
    weight = storage.T
    assert not weight.is_contiguous()
    storage_before = storage.clone()
    hessian = torch.eye(6, dtype=torch.float64)

    got = astro_preprocess(
        weight,
        hessian,
        beta=0.4,
        iterations=2,
        group_size=3,
        work_dtype=torch.float64,
    )
    expected = astro_preprocess(
        weight.contiguous(),
        hessian,
        beta=0.4,
        iterations=2,
        group_size=3,
        work_dtype=torch.float64,
    )
    torch.testing.assert_close(got, expected, atol=1e-12, rtol=0.0)
    assert torch.equal(storage, storage_before)
    assert got.dtype == weight.dtype
    assert got.device == weight.device


@pytest.mark.parametrize("work_dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
def test_astro_work_dtype_preserves_output_dtype(work_dtype):
    weight = torch.randn(
        (2, 4), dtype=torch.float32, generator=torch.Generator().manual_seed(9)
    )
    out = astro_preprocess(
        weight,
        torch.eye(4, dtype=work_dtype),
        beta=0.1,
        iterations=1,
        group_size=2,
        work_dtype=work_dtype,
    )
    assert out.dtype == torch.float32
    assert out.device == weight.device
    assert out.data_ptr() != weight.data_ptr()


def test_astro_repeats_are_bitwise_deterministic():
    generator = torch.Generator().manual_seed(29)
    weight = torch.randn((6, 12), generator=generator, dtype=torch.float64)
    factor = torch.randn((12, 12), generator=generator, dtype=torch.float64)
    hessian = factor.T @ factor
    kwargs = {"beta": 0.5, "iterations": 7, "group_size": 4, "work_dtype": torch.float64}

    first = astro_preprocess(weight, hessian, **kwargs)
    second = astro_preprocess(weight, hessian, **kwargs)
    assert torch.equal(first, second)


@pytest.mark.parametrize("group_size", [-1, 2])
def test_astro_objective_decreases_over_iterations(group_size):
    generator = torch.Generator().manual_seed(7)
    rows, columns = 6, 5
    w0 = torch.randn((rows, columns), generator=generator, dtype=torch.float64)
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float64)
    hessian = factor.T @ factor
    beta = 0.3
    values = []
    for iterations in range(6):
        out = astro_preprocess(
            w0,
            hessian,
            beta=beta,
            iterations=iterations,
            group_size=group_size,
            hessian_scale=1.0,
            work_dtype=torch.float64,
        )
        values.append(
            _objective(out.numpy(), w0.numpy(), hessian.numpy(), beta, group_size)
        )
    for before, after in zip(values, values[1:]):
        assert after <= before + 1e-10 * max(1.0, abs(before))


def test_astro_group_energy_sum_above_fp64_range():
    weight = torch.tensor([[3.0, 1.0, 3.0, 1.0]], dtype=torch.float64)
    hessian = torch.diag(torch.tensor([1e308, 1e308, 2.5e307, 2.5e307], dtype=torch.float64))
    result = astro_preprocess(
        weight, hessian, beta=7.5e307, iterations=1, group_size=2, work_dtype=torch.float64,
    )
    # The two group amplitudes have ratio 2:1, giving radii 1 and 0.5.
    torch.testing.assert_close(result, weight.new_tensor([[2.0, 1.0, 2.5, 1.0]]))


def test_prox_broadcasts_group_column_across_rows():
    values = torch.tensor([3.0, 1.0]).expand(3, 2, 2)
    radii = torch.tensor([[0.0], [1.0]])
    expected = torch.tensor([[3.0, 1.0], [2.0, 1.0]]).expand_as(values)
    torch.testing.assert_close(prox_l_infinity_groups(values, radii), expected)
