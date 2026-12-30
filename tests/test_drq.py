# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent FP64 oracle tests for DRQ integer-code refinement."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import drq
from gptqmodel.quantization.drq import DRQCapture, refine_drq


# ---------------------------------------------------------------------------
# Independent FP64 oracle (numpy; never calls production math helpers)
# ---------------------------------------------------------------------------


def _np64(tensor: torch.Tensor) -> np.ndarray:
    return np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)


def _rows_np(rows: torch.Tensor | None) -> np.ndarray | None:
    if rows is None or rows.shape[0] == 0:
        return None
    return _np64(rows)


def _group_map(
    columns: int, group_size: int, g_idx: torch.Tensor | None
) -> np.ndarray:
    if g_idx is not None:
        return np.asarray(
            g_idx.detach().cpu().numpy(), dtype=np.int64
        ).reshape(-1)
    effective = columns if group_size <= 0 else min(int(group_size), columns)
    return np.arange(columns, dtype=np.int64) // effective


def _oracle_decode(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: torch.Tensor | None,
    group_size: int,
) -> np.ndarray:
    codes_np = _np64(codes)
    scales_np = _np64(scales)
    zeros_np = _np64(zeros)
    group_map = _group_map(codes_np.shape[1], group_size, g_idx)
    scale_cols = scales_np[:, group_map]
    zero_cols = zeros_np[:, group_map]
    return scale_cols * (codes_np - zero_cols)


def _oracle_objective(
    codes: torch.Tensor,
    *,
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: torch.Tensor | None,
    group_size: int,
    rows: torch.Tensor | None,
    alpha: float,
    beta: float,
) -> tuple[float, float, float]:
    decoded = _oracle_decode(codes, scales, zeros, g_idx, group_size)
    errors = decoded - _np64(weight)
    rows_np = _rows_np(rows)
    columns = errors.shape[1]
    if rows_np is None:
        loss = float(np.sum(errors * errors))
        hessian = np.eye(columns, dtype=np.float64)
    else:
        projection = errors @ rows_np.T
        loss = float(np.sum(projection * projection) / rows_np.shape[0])
        hessian = rows_np.T @ rows_np / rows_np.shape[0]
    covariance = (1.0 - float(beta)) * hessian + float(beta) * np.eye(
        columns, dtype=np.float64
    )
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    assert float(eigenvalues.min()) > 0.0
    inv_sqrt = (
        eigenvectors * (1.0 / np.sqrt(eigenvalues))[None, :]
    ) @ eigenvectors.T
    whitened = errors @ inv_sqrt
    penalty_sq = float(np.linalg.eigvalsh(whitened.T @ whitened)[-1])
    penalty_sq = max(penalty_sq, 0.0)
    objective = loss + float(alpha) * penalty_sq
    return objective, loss, penalty_sq


def _assert_close(
    actual: float, expected: float, *, atol: float = 1e-10, rtol: float = 1e-9
) -> None:
    assert actual == pytest.approx(expected, abs=atol, rel=rtol)


def _call_refine(
    *,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: torch.Tensor | None = None,
    bits: int = 2,
    group_size: int = 2,
    rows: torch.Tensor | None = None,
    alpha: float = 0.5,
    beta: float = 1.0,
    rounds: int = 0,
    shortlist: int = 8,
    fractions: tuple[float, ...] = (1.0,),
    tolerance: float = 0.03,
    work_dtype: torch.dtype = torch.float64,
    search_size: int = 512,
    check_size: int = 256,
    seed: int = 42,
):
    return refine_drq(
        weight=weight,
        codes=codes,
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        bits=bits,
        group_size=group_size,
        rows=rows,
        alpha=alpha,
        beta=beta,
        rounds=rounds,
        shortlist=shortlist,
        fractions=fractions,
        tolerance=tolerance,
        work_dtype=work_dtype,
        search_size=search_size,
        check_size=check_size,
        seed=seed,
    )


def _assert_result_matches_oracle(
    result,
    *,
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: torch.Tensor | None = None,
    group_size: int = 2,
    rows: torch.Tensor | None = None,
    alpha: float = 0.5,
    beta: float = 1.0,
) -> tuple[float, float, float]:
    expected_weight = _oracle_decode(
        result.codes, scales, zeros, g_idx, group_size
    )
    np.testing.assert_allclose(
        _np64(result.weight), expected_weight, atol=1e-10, rtol=1e-9
    )
    objective, loss, penalty = _oracle_objective(
        result.codes,
        weight=weight,
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        group_size=group_size,
        rows=rows,
        alpha=alpha,
        beta=beta,
    )
    _assert_close(float(result.diagnostics["final_j"]), objective)
    _assert_close(float(result.diagnostics["final_search_loss"]), loss)
    return objective, loss, penalty


# ---------------------------------------------------------------------------
# Algorithm spec fixtures
# ---------------------------------------------------------------------------


def test_example_a_objective_ranking_and_tolerance_rejection():
    weight = torch.zeros((1, 2), dtype=torch.float64)
    scales = torch.ones((1, 1), dtype=torch.float64)
    zeros = torch.zeros((1, 1), dtype=torch.float64)
    rows = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    q1 = torch.tensor([[0, 2]], dtype=torch.int64)
    q2 = torch.tensor([[1, 0]], dtype=torch.int64)
    common = {
        "weight": weight,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "group_size": 2,
        "rows": rows,
        "alpha": 0.5,
        "beta": 1.0,
    }

    j1, l1, _ = _oracle_objective(q1, **common)
    j2, l2, _ = _oracle_objective(q2, **common)
    _assert_close(l1, 0.0)
    _assert_close(j1, 2.0)
    _assert_close(l2, 1.0)
    _assert_close(j2, 1.5)

    r1_zero = _call_refine(codes=q1, rounds=0, bits=2, **common)
    r2_zero = _call_refine(codes=q2, rounds=0, bits=2, **common)
    _assert_close(float(r1_zero.diagnostics["initial_j"]), 2.0)
    _assert_close(float(r1_zero.diagnostics["final_j"]), 2.0)
    _assert_close(float(r2_zero.diagnostics["initial_j"]), 1.5)

    # Q1 is the initial solution.  Q2 lowers J but raises L from zero, so the
    # reconstruction cap must reject it.
    r1 = _call_refine(
        codes=q1,
        rounds=1,
        bits=2,
        fractions=(1.0,),
        tolerance=0.03,
        **common,
    )
    assert r1.codes.tolist() != [[1, 0]]
    assert float(r1.diagnostics["final_search_loss"]) == pytest.approx(
        0.0, abs=1e-12
    )
    j_final, _, _ = _oracle_objective(r1.codes, **common)
    _assert_close(float(r1.diagnostics["final_j"]), j_final)
    _assert_close(float(r1.diagnostics["final_j"]), 0.0)
    assert r1.codes.tolist() == [[0, 0]]

    # Starting from Q2, refinement may improve J further without breaking the
    # cap.
    r2 = _call_refine(
        codes=q2,
        rounds=1,
        bits=2,
        fractions=(1.0,),
        tolerance=0.03,
        **common,
    )
    j_final2, _, _ = _oracle_objective(r2.codes, **common)
    _assert_close(float(r2.diagnostics["final_j"]), j_final2)
    assert float(r2.diagnostics["final_j"]) <= j2 + 1e-12


def test_example_b_reevaluates_worst_case_direction():
    weight = torch.zeros((2, 2), dtype=torch.float64)
    codes = torch.eye(2, dtype=torch.int64)
    scales = torch.ones((2, 1), dtype=torch.float64)
    zeros = torch.zeros((2, 1), dtype=torch.float64)
    rows = math.sqrt(2.0) * torch.eye(2, dtype=torch.float64)

    common = {
        "weight": weight,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "group_size": 2,
        "rows": rows,
        "alpha": 0.5,
        "beta": 1.0,
    }
    j0, l0, s0 = _oracle_objective(codes, **common)
    _assert_close(l0, 2.0)
    _assert_close(s0, 1.0)
    _assert_close(j0, 2.5)

    result = _call_refine(
        codes=codes,
        rounds=1,
        bits=2,
        shortlist=8,
        fractions=(0.5,),
        tolerance=0.03,
        **common,
    )
    # Repeated singular values 1,1: the spec tie-break selects e1, so the first
    # diagonal is cleared first (prefix 1 of 2 active rows).
    assert result.codes.tolist() == [[0, 0], [0, 1]]
    j1, l1, s1 = _oracle_objective(result.codes, **common)
    _assert_close(l1, 1.0)
    _assert_close(s1, 1.0)
    _assert_close(j1, 1.5)
    _assert_close(float(result.diagnostics["initial_j"]), 2.5)
    _assert_close(float(result.diagnostics["final_j"]), 1.5)
    _assert_close(float(result.diagnostics["final_search_loss"]), 1.0)
    # A fixed old direction e1 would see zero penalty and report J = 1.0.
    assert abs(float(result.diagnostics["final_j"]) - 1.0) > 0.25


def test_zero_rank_one_and_repeated_singular_values():
    # Zero error matrix: J stays zero and codes stay unchanged.
    weight = torch.zeros((2, 2), dtype=torch.float64)
    codes = torch.zeros((2, 2), dtype=torch.int64)
    scales = torch.ones((2, 1), dtype=torch.float64)
    zeros = torch.zeros((2, 1), dtype=torch.float64)
    rows = torch.eye(2, dtype=torch.float64)
    zero_result = _call_refine(
        weight=weight,
        codes=codes,
        scales=scales,
        zeros=zeros,
        rows=rows,
        alpha=0.5,
        beta=1.0,
        rounds=1,
        fractions=(1.0,),
        tolerance=0.03,
    )
    assert zero_result.codes.tolist() == [[0, 0], [0, 0]]
    assert float(zero_result.diagnostics["initial_j"]) == pytest.approx(
        0.0, abs=1e-12
    )
    assert float(zero_result.diagnostics["final_j"]) == pytest.approx(
        0.0, abs=1e-12
    )
    assert int(zero_result.diagnostics["rounds"]) == 0

    # Rank-one error matrix: penalty is the squared spectral norm.
    rank_codes = torch.tensor([[1, 0], [2, 0]], dtype=torch.int64)
    common = {
        "weight": torch.zeros((2, 2), dtype=torch.float64),
        "scales": torch.ones((2, 1), dtype=torch.float64),
        "zeros": torch.zeros((2, 1), dtype=torch.float64),
        "g_idx": None,
        "group_size": 2,
        "rows": rows,
        "alpha": 0.5,
        "beta": 1.0,
    }
    j0, l0, s0 = _oracle_objective(rank_codes, **common)
    _assert_close(l0, 2.5)
    _assert_close(s0, 5.0)
    _assert_close(j0, 5.0)
    rank_initial = _call_refine(codes=rank_codes, rounds=0, bits=2, **common)
    _assert_close(float(rank_initial.diagnostics["initial_j"]), 5.0)
    rank_refined = _call_refine(
        codes=rank_codes,
        rounds=1,
        bits=2,
        fractions=(1.0,),
        tolerance=0.03,
        **common,
    )
    _assert_result_matches_oracle(
        rank_refined,
        weight=common["weight"],
        scales=common["scales"],
        zeros=common["zeros"],
        group_size=2,
        rows=rows,
        alpha=0.5,
        beta=1.0,
    )
    assert float(rank_refined.diagnostics["final_j"]) <= 5.0 + 1e-12

    # Repeated singular values on a proper subspace: maximal subspace is
    # span(e2, e3); the spec picks the first coordinate basis vector e2.
    subspace_weight = torch.zeros((3, 3), dtype=torch.float64)
    subspace_codes = torch.diag(
        torch.tensor([0, 1, 1], dtype=torch.int64)
    )
    subspace_scales = torch.ones((3, 1), dtype=torch.float64)
    subspace_zeros = torch.zeros((3, 1), dtype=torch.float64)
    subspace_rows = torch.tensor(
        [[0.0, math.sqrt(0.8), 0.0], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    subspace_common = {
        "weight": subspace_weight,
        "scales": subspace_scales,
        "zeros": subspace_zeros,
        "g_idx": None,
        "group_size": 3,
        "rows": subspace_rows,
        "alpha": 0.5,
        "beta": 1.0,
    }
    sj0, sl0, ss0 = _oracle_objective(subspace_codes, **subspace_common)
    _assert_close(sl0, 0.4)
    _assert_close(ss0, 1.0)
    _assert_close(sj0, 0.9)
    subspace_initial = _call_refine(
        codes=subspace_codes, rounds=0, bits=2, **subspace_common
    )
    _assert_close(
        float(subspace_initial.diagnostics["initial_j"]), 0.9
    )
    subspace_result = _call_refine(
        codes=subspace_codes,
        rounds=1,
        bits=2,
        fractions=(1.0,),
        tolerance=0.03,
        **subspace_common,
    )
    expected_codes = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
    assert subspace_result.codes.tolist() == expected_codes
    _assert_result_matches_oracle(
        subspace_result,
        weight=subspace_weight,
        scales=subspace_scales,
        zeros=subspace_zeros,
        group_size=3,
        rows=subspace_rows,
        alpha=0.5,
        beta=1.0,
    )
    _assert_close(float(subspace_result.diagnostics["final_j"]), 0.5)

    repeat = _call_refine(
        codes=subspace_codes,
        rounds=1,
        bits=2,
        fractions=(1.0,),
        tolerance=0.03,
        **subspace_common,
    )
    assert repeat.codes.tolist() == subspace_result.codes.tolist()
    assert float(repeat.diagnostics["final_j"]) == pytest.approx(
        float(subspace_result.diagnostics["final_j"]), abs=1e-12
    )


def test_alpha_zero_is_reconstruction_only_and_beta_independent():
    weight = torch.tensor([[0.2, -0.7], [1.1, 0.4]], dtype=torch.float64)
    codes = torch.tensor([[1, 2], [0, 3]], dtype=torch.int64)
    scales = torch.tensor([[0.5], [1.0]], dtype=torch.float64)
    zeros = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    rows = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    common = {
        "weight": weight,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "group_size": 2,
        "rows": rows,
        "alpha": 0.0,
    }
    initial_j, initial_loss, _ = _oracle_objective(codes, **common, beta=1.0)
    _assert_close(initial_j, initial_loss)

    results = []
    for beta in (0.25, 1.0, 1e-8):
        result = _call_refine(
            codes=codes,
            rounds=2,
            bits=2,
            fractions=(0.5, 1.0),
            tolerance=0.03,
            beta=beta,
            **{k: v for k, v in common.items() if k != "beta"},
        )
        results.append(result)
        _assert_close(float(result.diagnostics["initial_j"]), initial_loss)
        expected_j, expected_loss, _ = _oracle_objective(
            result.codes, **common, beta=beta
        )
        _assert_close(float(result.diagnostics["final_j"]), expected_j)
        _assert_close(float(result.diagnostics["final_j"]), expected_loss)
        _assert_close(
            float(result.diagnostics["final_search_loss"]), expected_loss
        )
        assert float(result.diagnostics["final_j"]) <= initial_loss + 1e-12

    for other in results[1:]:
        assert other.codes.tolist() == results[0].codes.tolist()
        _assert_close(
            float(other.diagnostics["final_j"]),
            float(results[0].diagnostics["final_j"]),
        )


def test_beta_one_and_very_small_beta_objective():
    weight = torch.zeros((2, 2), dtype=torch.float64)
    codes = torch.eye(2, dtype=torch.int64)
    scales = torch.ones((2, 1), dtype=torch.float64)
    zeros = torch.zeros((2, 1), dtype=torch.float64)
    # Rank-deficient rows make one eigenvalue of C equal to beta.
    rows = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64)

    for beta in (1.0, 1e-8, 1e-12):
        expected_j, _, _ = _oracle_objective(
            codes,
            weight=weight,
            scales=scales,
            zeros=zeros,
            g_idx=None,
            group_size=2,
            rows=rows,
            alpha=0.5,
            beta=beta,
        )
        result = _call_refine(
            weight=weight,
            codes=codes,
            scales=scales,
            zeros=zeros,
            rows=rows,
            alpha=0.5,
            beta=beta,
            rounds=0,
        )
        _assert_close(
            float(result.diagnostics["initial_j"]),
            expected_j,
            rtol=1e-8,
        )
        assert float(result.diagnostics["cholesky_jitter"]) == 0.0


def test_x_scaled_by_powers_of_two():
    weight = torch.zeros((1, 2), dtype=torch.float64)

    codes = torch.tensor([[1, 0]], dtype=torch.int64)
    scales = torch.ones((1, 1), dtype=torch.float64)

    zeros = torch.zeros((1, 1), dtype=torch.float64)

    base_rows = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64
    )
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
        rows = base_rows * scale
        common = {
            "weight": weight,
            "codes": codes,
            "scales": scales,
            "zeros": zeros,
            "g_idx": None,
            "group_size": 2,
            "rows": rows,
            "alpha": 0.5,
            "beta": 0.5,
        }
        expected_j, _, _ = _oracle_objective(**common)
        initial = _call_refine(rounds=0, bits=2, **common)
        _assert_close(float(initial.diagnostics["initial_j"]), expected_j)
        refined = _call_refine(
            rounds=1,
            bits=2,
            fractions=(1.0,),
            tolerance=0.03,
            **common,
        )
        _assert_result_matches_oracle(
            refined,
            weight=weight,
            scales=scales,
            zeros=zeros,
            group_size=2,
            rows=rows,
            alpha=0.5,
            beta=0.5,
        )
        assert float(refined.diagnostics["final_j"]) <= expected_j + 1e-12


@pytest.mark.parametrize(
    "n, expected",
    [
        (0, (0, 0, 0)),
        (1, (1, 0, 0)),
        (2, (2, 0, 0)),
        (3, (1, 1, 1)),
        (4, (2, 1, 1)),
        (8, (4, 2, 2)),
        (10, (6, 2, 2)),
        (1025, (512, 256, 256)),
    ],
)
def test_sparse_row_split_counts(n, expected):
    columns = 2
    rows = (
        None
        if n == 0
        else torch.arange(n * columns, dtype=torch.float64).reshape(n, columns)
    )
    result = _call_refine(
        weight=torch.zeros((2, columns), dtype=torch.float64),
        codes=torch.zeros((2, columns), dtype=torch.int64),
        scales=torch.ones((2, 1), dtype=torch.float64),
        zeros=torch.zeros((2, 1), dtype=torch.float64),
        rows=rows,
        alpha=0.0,
        beta=1.0,
        rounds=0,
    )
    got = (
        int(result.diagnostics["search_rows"]),
        int(result.diagnostics["check1_rows"]),
        int(result.diagnostics["check2_rows"]),
    )
    assert got == expected
    assert sum(got) == min(n, 512 + 2 * 256)


@pytest.mark.parametrize(
    "count, search_size, check_size, expected",
    [(1, 1, 2, (1, 0, 0)), (2, 1, 2, (1, 0, 0)),
     (5, 1, 2, (1, 2, 2)), (9, 3, 4, (3, 3, 3)), (10, 8, 2, (6, 2, 2))],
)
def test_row_split_respects_each_configured_capacity(count, search_size, check_size, expected):
    rows = torch.arange(count).view(-1, 1)
    split = drq._split_rows(rows, search_size=search_size, check_size=check_size, seed=42)
    assert tuple(0 if part is None else len(part) for part in split) == expected
    retained = torch.cat([part for part in split if part is not None])
    assert retained.unique().numel() == retained.numel()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lanczos_direction_is_invariant_to_small_weight_scale(dtype):
    error = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=dtype))
    sigma2, _ = drq._max_singular(error, exact_limit=1)
    scale = 2**-24
    tiny_sigma2, direction = drq._max_singular(error * scale, exact_limit=1)
    torch.testing.assert_close(sigma2, error.new_tensor(9.0), rtol=1e-6, atol=0)
    torch.testing.assert_close(tiny_sigma2 / scale**2, sigma2, rtol=1e-6, atol=0)
    torch.testing.assert_close(direction.abs(), error.new_tensor([0.0, 0.0, 1.0]), atol=1e-6, rtol=0)


def test_float32_refinement_uses_the_same_objective_under_autocast():
    kwargs = {
        "weight": torch.tensor([[0.75, 0.1], [0.25, 0.5]]),
        "codes": torch.tensor([[1, 0], [0, 1]]),
        "scales": torch.ones((2, 1)),
        "zeros": torch.zeros((2, 1)),
        "rows": torch.tensor([[1.0, 1.0625], [1.0625, 0.0]]),
        "work_dtype": torch.float32,
        "rounds": 1,
    }
    control = _call_refine(**kwargs)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = _call_refine(**kwargs)
    assert result.diagnostics == control.diagnostics
    assert torch.equal(result.codes, control.codes)


def test_sparse_row_split_is_disjoint_and_complete():
    weight = torch.zeros((3, 3), dtype=torch.float64)
    codes = torch.eye(3, dtype=torch.int64)
    scales = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [1.0, 10.0, 1.0],
            [1.0, 1.0, 100.0],
        ],
        dtype=torch.float64,
    )
    zeros = torch.zeros((3, 3), dtype=torch.float64)
    rows = torch.eye(3, dtype=torch.float64)
    result = _call_refine(
        weight=weight,
        codes=codes,
        scales=scales,
        zeros=zeros,
        g_idx=None,
        group_size=1,
        rows=rows,
        alpha=0.5,
        beta=1.0,
        rounds=0,
        bits=2,
    )
    losses = sorted(
        [
            float(result.diagnostics["initial_search_loss"]),
            float(result.diagnostics["initial_check1_loss"]),
            float(result.diagnostics["initial_check2_loss"]),
        ]
    )
    # Each split holds a different row; the row losses are 1^2, 10^2, 100^2.
    np.testing.assert_allclose(
        losses, [1.0, 100.0, 10000.0], atol=1e-10, rtol=1e-9
    )
    assert (
        int(result.diagnostics["search_rows"]),
        int(result.diagnostics["check1_rows"]),
        int(result.diagnostics["check2_rows"]),
    ) == (1, 1, 1)
    np.testing.assert_allclose(
        _np64(result.weight),
        np.diag([1.0, 10.0, 100.0]),
        atol=1e-12,
        rtol=1e-9,
    )


def test_zero_rows_uses_identity_hessian_and_frobenius_loss():
    weight = torch.zeros((2, 2), dtype=torch.float64)
    codes = torch.eye(2, dtype=torch.int64)
    scales = torch.ones((2, 1), dtype=torch.float64)
    zeros = torch.zeros((2, 1), dtype=torch.float64)
    common = {
        "weight": weight,
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "group_size": 2,
        "rows": None,
        "alpha": 0.5,
        "beta": 0.25,
    }
    # E = I_2, H = C = I, L = ||E||_F^2 = 2, sigma_max^2 = 1.
    expected_j, expected_loss, expected_penalty = _oracle_objective(
        **common
    )
    _assert_close(expected_loss, 2.0)
    _assert_close(expected_penalty, 1.0)
    _assert_close(expected_j, 2.5)

    for rows in (None, torch.empty((0, 2), dtype=torch.float64)):
        initial = _call_refine(
            rows=rows,
            rounds=0,
            bits=2,
            **{k: v for k, v in common.items() if k != "rows"},
        )
        assert int(initial.diagnostics["search_rows"]) == 0
        assert int(initial.diagnostics["check1_rows"]) == 0
        assert int(initial.diagnostics["check2_rows"]) == 0
        _assert_close(float(initial.diagnostics["initial_j"]), 2.5)

    refined = _call_refine(
        rounds=1,
        bits=2,
        fractions=(1.0,),
        tolerance=0.03,
        **common,
    )
    _assert_result_matches_oracle(
        refined,
        weight=weight,
        scales=scales,
        zeros=zeros,
        group_size=2,
        rows=None,
        alpha=0.5,
        beta=0.25,
    )
    assert float(refined.diagnostics["final_j"]) <= expected_j + 1e-12


def test_shortlist_larger_than_candidate_count_is_clamped():
    weight = torch.zeros((1, 1), dtype=torch.float64)
    codes = torch.tensor([[2]], dtype=torch.int64)
    scales = torch.ones((1, 1), dtype=torch.float64)
    zeros = torch.zeros((1, 1), dtype=torch.float64)
    rows = torch.tensor([[1.0]], dtype=torch.float64)
    common = {
        "weight": weight,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "group_size": 1,
        "rows": rows,
        "alpha": 0.0,
        "beta": 1.0,
    }
    expected_initial, _, _ = _oracle_objective(codes, **common)
    _assert_close(expected_initial, 4.0)
    result = _call_refine(
        codes=codes,
        rounds=1,
        bits=2,
        shortlist=8,
        fractions=(1.0,),
        tolerance=0.03,
        **common,
    )
    assert result.codes.tolist() == [[0]]
    _assert_result_matches_oracle(
        result,
        weight=weight,
        scales=scales,
        zeros=zeros,
        group_size=1,
        rows=rows,
        alpha=0.0,
        beta=1.0,
    )
    _assert_close(float(result.diagnostics["final_j"]), 0.0)


def test_group_tail_decode_and_objective():
    weight = torch.zeros((1, 5), dtype=torch.float64)
    codes = torch.tensor([[1, 2, 3, 0, 1]], dtype=torch.int64)
    scales = torch.tensor([[0.5, 1.0, 2.0]], dtype=torch.float64)
    zeros = torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float64)
    rows = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    common = {
        "weight": weight,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "group_size": 2,
        "rows": rows,
        "alpha": 0.5,
        "beta": 1.0,
    }
    expected_initial = np.array([[0.5, 1.0, 2.0, -1.0, 0.0]])
    np.testing.assert_allclose(
        _oracle_decode(codes, scales, zeros, None, 2),
        expected_initial,
        atol=1e-12,
        rtol=1e-9,
    )
    initial_j, _, _ = _oracle_objective(codes, **common)
    for rounds in (0, 1):
        result = _call_refine(
            codes=codes,
            rounds=rounds,
            bits=2,
            fractions=(1.0,),
            tolerance=0.03,
            **common,
        )
        _assert_close(
            float(result.diagnostics["initial_j"]), initial_j
        )
        _assert_result_matches_oracle(
            result,
            weight=weight,
            scales=scales,
            zeros=zeros,
            group_size=2,
            rows=rows,
            alpha=0.5,
            beta=1.0,
        )
        assert float(result.diagnostics["final_j"]) <= initial_j + 1e-12


def test_g_idx_noncontiguous_groups():
    weight = torch.zeros((1, 4), dtype=torch.float64)
    codes = torch.tensor([[1, 2, 3, 0]], dtype=torch.int64)
    scales = torch.tensor([[0.5, 2.0]], dtype=torch.float64)
    zeros = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    g_idx = torch.tensor([1, 0, 1, 0], dtype=torch.int64)
    rows = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float64
    )
    common = {
        "weight": weight,
        "scales": scales,
        "zeros": zeros,
        "g_idx": g_idx,
        "group_size": 2,
        "rows": rows,
        "alpha": 0.5,
        "beta": 1.0,
    }
    expected_initial = np.array([[0.0, 1.0, 4.0, 0.0]])
    np.testing.assert_allclose(
        _oracle_decode(codes, scales, zeros, g_idx, 2),
        expected_initial,
        atol=1e-12,
        rtol=1e-9,
    )
    initial_j, _, _ = _oracle_objective(codes, **common)
    for rounds in (0, 1):
        result = _call_refine(
            codes=codes,
            rounds=rounds,
            bits=2,
            fractions=(1.0,),
            tolerance=0.03,
            **common,
        )
        _assert_close(
            float(result.diagnostics["initial_j"]), initial_j
        )
        _assert_result_matches_oracle(
            result,
            weight=weight,
            scales=scales,
            zeros=zeros,
            g_idx=g_idx,
            group_size=2,
            rows=rows,
            alpha=0.5,
            beta=1.0,
        )
        assert float(result.diagnostics["final_j"]) <= initial_j + 1e-12


@pytest.mark.parametrize("zero_value", [0.0, 2.0], ids=["sym", "asym"])
def test_symmetric_and_asymmetric_zero_points(zero_value):
    weight = torch.tensor(
        [[0.1, -0.3, 0.2, 0.4], [0.5, -0.1, -0.2, 0.3]],
        dtype=torch.float64,
    )
    codes = torch.tensor(
        [[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.int64
    )
    scales = torch.tensor([[0.5], [1.25]], dtype=torch.float64)
    zeros = torch.full((2, 1), zero_value, dtype=torch.float64)

    rows = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    common = {
        "weight": weight,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "group_size": 4,
        "rows": rows,
        "alpha": 0.5,
        "beta": 1.0,
    }
    expected_initial = _oracle_decode(codes, scales, zeros, None, 4)
    initial_j, _, _ = _oracle_objective(codes, **common)
    for rounds in (0, 1):
        result = _call_refine(
            codes=codes,
            rounds=rounds,
            bits=2,
            fractions=(1.0,),
            tolerance=0.03,
            **common,
        )
        np.testing.assert_allclose(
            _np64(result.weight),
            _oracle_decode(result.codes, scales, zeros, None, 4),
            atol=1e-10,
            rtol=1e-9,
        )
        _assert_close(
            float(result.diagnostics["initial_j"]), initial_j
        )
        _assert_result_matches_oracle(
            result,
            weight=weight,
            scales=scales,
            zeros=zeros,
            group_size=4,
            rows=rows,
            alpha=0.5,
            beta=1.0,
        )
        assert float(result.diagnostics["final_j"]) <= initial_j + 1e-12
    assert expected_initial.shape == (2, 4)


def _valid_kwargs() -> dict:
    return {
        "weight": torch.zeros((2, 2), dtype=torch.float64),
        "codes": torch.zeros((2, 2), dtype=torch.int64),
        "scales": torch.ones((2, 1), dtype=torch.float64),
        "zeros": torch.zeros((2, 1), dtype=torch.float64),
        "g_idx": None,
        "bits": 2,
        "group_size": 2,
        "rows": torch.zeros((2, 2), dtype=torch.float64),
        "alpha": 0.5,
        "beta": 1.0,
        "rounds": 0,
        "shortlist": 8,
        "fractions": (1.0,),
        "tolerance": 0.03,
    }


def _invalid_case_updates():
    nan = float("nan")
    inf = float("inf")
    return [
        ("bits-1", {"bits": 1}),
        ("bits-5", {"bits": 5}),
        (
            "weight-3d",
            {
                "weight": torch.zeros((2, 2, 2), dtype=torch.float64),
                "codes": torch.zeros((2, 2, 2), dtype=torch.int64),
            },
        ),
        (
            "weight-1d",
            {
                "weight": torch.zeros((2,), dtype=torch.float64),
                "codes": torch.zeros((2,), dtype=torch.int64),
            },
        ),
        ("codes-shape", {"codes": torch.zeros((2, 3), dtype=torch.int64)}),
        (
            "codes-above-max",
            {"codes": torch.tensor([[4, 0], [0, 0]], dtype=torch.int64)},
        ),
        (
            "codes-negative",
            {"codes": torch.tensor([[-1, 0], [0, 0]], dtype=torch.int64)},
        ),
        (
            "codes-fractional",
            {"codes": torch.full((2, 2), 0.5, dtype=torch.float64)},
        ),
        (
            "weight-nan",
            {"weight": torch.full((2, 2), nan, dtype=torch.float64)},
        ),
        ("beta-zero", {"beta": 0.0}),
        ("beta-negative", {"beta": -0.1}),
        ("beta-above-one", {"beta": 1.5}),
        ("beta-nan", {"beta": nan}),
        ("alpha-negative", {"alpha": -0.1}),
        ("alpha-nan", {"alpha": nan}),
        ("alpha-inf", {"alpha": inf}),
        ("work-dtype", {"work_dtype": torch.float16}),
        ("tolerance-negative", {"tolerance": -0.1}),
        ("tolerance-nan", {"tolerance": nan}),
        ("rounds-negative", {"rounds": -1}),
        ("shortlist-zero", {"shortlist": 0}),
        ("search-size-zero", {"search_size": 0}),
        ("check-size-zero", {"check_size": 0}),
        ("fractions-above-one", {"fractions": (0.5, 1.5)}),
        ("fractions-negative", {"fractions": (-0.5, 0.5)}),
        ("rows-1d", {"rows": torch.zeros((2,), dtype=torch.float64)}),
        (
            "rows-columns",
            {"rows": torch.zeros((2, 3), dtype=torch.float64)},
        ),
        (
            "rows-nonfinite",
            {"rows": torch.full((2, 2), inf, dtype=torch.float64)},
        ),
        (
            "scales-1d",
            {"scales": torch.ones((2,), dtype=torch.float64)},
        ),
        (
            "zeros-shape",
            {"zeros": torch.zeros((1, 1), dtype=torch.float64)},
        ),
        (
            "scales-zero",
            {"scales": torch.zeros((2, 1), dtype=torch.float64)},
        ),
        (
            "scales-negative",
            {"scales": -torch.ones((2, 1), dtype=torch.float64)},
        ),
        (
            "scales-nan",
            {"scales": torch.full((2, 1), nan, dtype=torch.float64)},
        ),
        (
            "scales-inf",
            {"scales": torch.full((2, 1), inf, dtype=torch.float64)},
        ),
        (
            "zeros-fractional",
            {"zeros": torch.full((2, 1), 0.5, dtype=torch.float64)},
        ),
        (
            "zeros-negative",
            {"zeros": -torch.ones((2, 1), dtype=torch.float64)},
        ),
        (
            "zeros-above-max",
            {"zeros": torch.full((2, 1), 4.0, dtype=torch.float64)},
        ),
        (
            "zeros-nan",
            {"zeros": torch.full((2, 1), nan, dtype=torch.float64)},
        ),
        (
            "zeros-inf",
            {"zeros": torch.full((2, 1), inf, dtype=torch.float64)},
        ),
        (
             "no-groups",
            {
                "scales": torch.empty((2, 0), dtype=torch.float64),
                "zeros": torch.empty((2, 0), dtype=torch.float64),
            },
        ),
        (
             "g-idx-length",
            {"g_idx": torch.zeros((1,), dtype=torch.int64)},
        ),
        (
             "g-idx-negative",
            {"g_idx": torch.tensor([-1, 0], dtype=torch.int64)},
        ),
        (
            "g-idx-range",
            {"g_idx": torch.tensor([0, 1], dtype=torch.int64)},
        ),
    ]


def test_validation_rejects_invalid_arguments():
    for name, updates in _invalid_case_updates():
        kwargs = _valid_kwargs()
        kwargs.update(updates)
        try:
            refine_drq(**kwargs)
        except ValueError:
            continue
        pytest.fail(f"invalid case {name!r} did not raise ValueError")


# ---------------------------------------------------------------------------
# DRQCapture reservoir
# ---------------------------------------------------------------------------


def _capture_rows(n: int = 10, columns: int = 2) -> torch.Tensor:
    return torch.arange(n * columns, dtype=torch.float32).reshape(
        n, columns
    )


def test_drq_capture_no_int64_overflow_and_deterministic_order():
    rows = _capture_rows()
    capture = DRQCapture(2, capacity=4, seed=42)
    capture.add(rows)
    final = capture.finalize()
    assert final is not None
    assert final.shape == (4, 2)
    again = capture.finalize()
    assert torch.equal(final, again)

    # Every selected row comes from the input, without duplicates.
    row_tuples = {tuple(row.tolist()) for row in rows}
    selected = [tuple(row.tolist()) for row in final]
    assert len(selected) == len(set(selected))
    assert set(selected) <= row_tuples

    # Same seed, same rows, same finalize order.
    twin = DRQCapture(2, capacity=4, seed=42)
    twin.add(rows)
    assert torch.equal(twin.finalize(), final)

    # Empty and None adds are no-ops; no rows gives None.
    twin.add(None)
    twin.add(torch.empty((0, 2), dtype=torch.float32))
    assert torch.equal(twin.finalize(), final)
    empty = DRQCapture(2, capacity=4, seed=42)
    assert empty.finalize() is None
    empty.release()
    assert empty.finalize() is None

    # A different seed changes the selected rows/order.
    other_seed = DRQCapture(2, capacity=4, seed=43)
    other_seed.add(rows)
    assert not torch.equal(other_seed.finalize(), final)

    # Large seeds still stay inside signed int64 arithmetic.
    big_seed = DRQCapture(2, capacity=2, seed=(1 << 63) - 1)
    big_seed.add(rows)
    assert big_seed.finalize() is not None
    assert big_seed.finalize().shape == (2, 2)


def test_drq_capture_batch_invariance_and_eviction():
    rows = _capture_rows(10)
    all_at_once = DRQCapture(2, capacity=4, seed=42)
    all_at_once.add(rows)

    final_all = all_at_once.finalize()
    assert final_all is not None
    assert final_all.shape == (4, 2)

    chunk_sets = (
        (rows[:3], rows[3:6], rows[6:9], rows[9:]),
        tuple(rows[i : i + 1] for i in range(rows.shape[0])),
    )
    for chunks in chunk_sets:
        chunked = DRQCapture(2, capacity=4, seed=42)
        for chunk in chunks:
            chunked.add(chunk)
        final_chunked = chunked.finalize()
        assert final_chunked is not None
        assert torch.equal(final_all, final_chunked)

    # Adding more rows beyond capacity still yields exactly capacity unique
    # rows from the input stream.
    more = _capture_rows(25)
    evicting = DRQCapture(2, capacity=4, seed=42)
    evicting.add(more)
    final_more = evicting.finalize()
    assert final_more is not None
    assert final_more.shape == (4, 2)
    row_tuples = {tuple(row.tolist()) for row in more}
    selected = [tuple(row.tolist()) for row in final_more]
    assert len(selected) == len(set(selected))
    assert set(selected) <= row_tuples


def test_drq_capture_tagged_rows_are_independent_of_batch_completion_order():
    rows = _capture_rows(12)
    forward = DRQCapture(2, capacity=5, seed=42)
    forward.add(rows[:5], batch_index=0)
    forward.add(rows[5:], batch_index=1)
    reverse = DRQCapture(2, capacity=5, seed=42)
    reverse.add(rows[5:], batch_index=1)
    reverse.add(rows[:2], batch_index=0)
    reverse.add(rows[2:5], batch_index=0)

    assert torch.equal(reverse.finalize(), forward.finalize())
    reverse.release()
    reverse.add(rows[:5], batch_index=0)
    reverse.add(rows[5:], batch_index=1)
    assert torch.equal(reverse.finalize(), forward.finalize())


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is not available"
)
def test_drq_capture_cpu_cuda_parity():
    rows = _capture_rows(10)
    cpu = DRQCapture(2, capacity=4, seed=42)
    gpu = DRQCapture(2, capacity=4, seed=42)

    cpu.add(rows)
    gpu.add(rows.cuda())
    final_cpu = cpu.finalize()
    final_gpu = gpu.finalize()
    assert final_cpu is not None and final_gpu is not None
    assert torch.equal(final_cpu, final_gpu)
    assert final_gpu.device.type == "cpu"


class _CpuCopyRecorder(TorchDispatchMode):
    def __init__(self):
        self.copied_shapes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if func is torch.ops.aten._to_copy.default and out.device.type == "cpu":
            self.copied_shapes.append(tuple(args[0].shape))
        return out


def _row_copy_shapes(shapes, columns):
    return [shape[0] for shape in shapes if len(shape) == 2 and shape[-1] == columns]


def test_drq_capture_copies_only_selected_rows_to_cpu():
    columns = 256
    rows = torch.arange(4096 * columns, dtype=torch.float32).reshape(4096, columns).to(torch.float16)
    capture = DRQCapture(columns, capacity=32, seed=42)
    recorder = _CpuCopyRecorder()
    with recorder:
        capture.add(rows)
    final = capture.finalize()
    assert final is not None
    assert final.shape == (32, columns)
    assert final.dtype == torch.float32
    copied_rows = _row_copy_shapes(recorder.copied_shapes, columns)
    assert copied_rows, "expected the retained rows to be copied to CPU"
    assert max(copied_rows) <= 32


def test_drq_capture_copies_only_new_survivors_when_reservoir_is_full():
    columns = 64
    rows = torch.arange(-2048, 2048, dtype=torch.float16).unsqueeze(1).expand(-1, columns).contiguous()
    capture = DRQCapture(columns, capacity=32, seed=42)
    capture.add(rows[:2048])
    recorder = _CpuCopyRecorder()
    with recorder:
        capture.add(rows[2048:])
    final = capture.finalize()
    assert final is not None
    assert final.shape == (32, columns)
    copied_rows = _row_copy_shapes(recorder.copied_shapes, columns)
    new_survivors = int((final[:, 0] >= 0).sum())
    assert 0 < new_survivors < 32
    assert sum(copied_rows) == new_survivors
    whole = DRQCapture(columns, capacity=32, seed=42)
    whole.add(rows)
    assert torch.equal(final, whole.finalize())


def test_drq_capture_low_eviction_and_below_capacity_controls():
    columns = 8
    rows = torch.arange(64 * columns, dtype=torch.float32).reshape(64, columns)
    capture = DRQCapture(columns, capacity=64, seed=42)
    capture.add(rows)
    final = capture.finalize()
    assert final is not None
    assert final.shape == (64, columns)
    assert sorted(map(tuple, final.tolist())) == sorted(map(tuple, rows.tolist()))

    low_eviction = torch.arange(1100 * columns, dtype=torch.float32).reshape(1100, columns)
    whole = DRQCapture(columns, capacity=1024, seed=7)
    whole.add(low_eviction)
    split = DRQCapture(columns, capacity=1024, seed=7)
    split.add(low_eviction[:1000])
    split.add(low_eviction[1000:])
    assert torch.equal(whole.finalize(), split.finalize())
    assert whole.finalize().shape == (1024, columns)


def test_drq_capture_cpu_isolation_and_float64_storage():
    rows = torch.arange(10 * 2, dtype=torch.float32).reshape(10, 2)
    capture = DRQCapture(2, capacity=4, seed=42)
    capture.add(rows)
    expected = capture.finalize().clone()
    rows.fill_(-1)
    assert torch.equal(capture.finalize(), expected)

    double_rows = torch.arange(10 * 2, dtype=torch.float64).reshape(10, 2)
    double_capture = DRQCapture(2, capacity=4, seed=42)
    double_capture.add(double_rows)
    assert double_capture.finalize().dtype == torch.float64


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="No accelerator"))],
)
@pytest.mark.parametrize("first_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "priorities, retained",
    [([0, 1, 1, 2], [0, 1]), ([1, 1, 0, 1], [2, 0]), ([2, 3, 0, 1], [2, 3])],
    ids=["old-only-tie", "mixed-tie", "new-only"],
)
def test_drq_capture_promotes_mixed_batches(monkeypatch, device, first_dtype, priorities, retained):
    priorities = torch.tensor(priorities)
    monkeypatch.setattr(drq, "_row_priority", lambda indices, seed: priorities[indices])
    second_dtype = torch.float64 if first_dtype == torch.float32 else torch.float32
    rows = torch.arange(1, 5, dtype=torch.float64).unsqueeze(1) + 2**-40
    first = rows[:2].to(device=device, dtype=first_dtype)
    second = rows[2:].to(device=device, dtype=second_dtype)
    expected = torch.cat((first.cpu(), second.cpu()))[retained]
    capture = DRQCapture(1, capacity=2)
    capture.add(first)
    capture.add(second)
    torch.testing.assert_close(capture.finalize(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_drq_capture_gpu_copies_only_selected_rows_to_cpu():
    columns = 256
    rows = torch.arange(4096 * columns, dtype=torch.float32, device="cuda").reshape(4096, columns).to(torch.float16)
    capture = DRQCapture(columns, capacity=32, seed=42)
    recorder = _CpuCopyRecorder()
    with recorder:
        capture.add(rows)
    final = capture.finalize()
    assert final is not None
    assert final.shape == (32, columns)
    assert final.device.type == "cpu"
    copied_rows = _row_copy_shapes(recorder.copied_shapes, columns)
    assert copied_rows
    assert max(copied_rows) <= 32


# ---------------------------------------------------------------------------
# Determinism and ordering
# ---------------------------------------------------------------------------


def test_tie_heavy_candidate_and_row_selection_is_stable():
    weight = torch.zeros((1, 2), dtype=torch.float64)
    codes = torch.tensor([[1, 1]], dtype=torch.int64)
    scales = torch.ones((1, 1), dtype=torch.float64)
    zeros = torch.zeros((1, 1), dtype=torch.float64)
    rows = torch.tensor(
        [[2.0, 0.0], [0.0, 2.0]], dtype=torch.float64
    )

    # Two single-column candidates tie at -1.  The stable flat order
    # (column, target code) must pick column 0 for both float32 and float64.
    for work_dtype in (torch.float64, torch.float32):
        result = _call_refine(
            weight=weight,
            codes=codes,
            scales=scales,
            zeros=zeros,
            rows=rows,
            alpha=0.0,
            beta=1.0,
            rounds=1,
            shortlist=1,
            fractions=(1.0,),
            tolerance=0.03,
            work_dtype=work_dtype,
        )
        assert result.codes.tolist() == [[0, 1]]
        expected_j, _, _ = _oracle_objective(
            result.codes,
            weight=weight,
            scales=scales,
            zeros=zeros,
            g_idx=None,
            group_size=2,
            rows=rows,
            alpha=0.0,
            beta=1.0,
        )
        _assert_close(float(result.diagnostics["final_j"]), expected_j)

    # Two rows tie in benefit; the prefix selects the lower row index first.
    row_weight = torch.zeros((2, 2), dtype=torch.float64)
    row_codes = torch.tensor([[1, 0], [1, 0]], dtype=torch.int64)
    row_scales = torch.ones((2, 1), dtype=torch.float64)
    row_zeros = torch.zeros((2, 1), dtype=torch.float64)
    row_result = _call_refine(
        weight=row_weight,
        codes=row_codes,
        scales=row_scales,
        zeros=row_zeros,
        rows=rows,
        alpha=0.0,
        beta=1.0,
        rounds=1,
        shortlist=1,
        fractions=(0.5,),
        tolerance=0.03,
    )
    assert row_result.codes.tolist() == [[0, 0], [1, 0]]
    expected_j, _, _ = _oracle_objective(
        row_result.codes,
        weight=row_weight,
        scales=row_scales,
        zeros=row_zeros,
        g_idx=None,
        group_size=2,
        rows=rows,
        alpha=0.0,
        beta=1.0,
    )
    _assert_close(float(row_result.diagnostics["final_j"]), expected_j)


def test_drq_source_has_no_unstable_sort_or_raw_topk():
    source = Path(drq.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    violations = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            name = func.attr
        elif isinstance(func, ast.Name):
            name = func.id
        else:
            continue
        if name in ("sort", "argsort", "msort"):
            keywords = {kw.arg: kw.value for kw in node.keywords}
            stable = keywords.get("stable")
            if not (
                isinstance(stable, ast.Constant) and stable.value is True
            ):
                violations.append(f"unstable {name} at line {node.lineno}")
        if name == "topk":
            violations.append(f"raw topk at line {node.lineno}")
    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# Acceptance invariants and device parity
# ---------------------------------------------------------------------------


def test_multi_row_refinement_respects_acceptance_bounds():
    weight = torch.tensor(
        [
            [0.3, -0.2, 0.7, -0.4],
            [-0.1, 0.5, -0.3, 0.2],
            [0.6, 0.1, -0.8, 0.9],
            [-0.5, 0.4, 0.2, -0.6],
        ],
        dtype=torch.float64,
    )
    codes = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 0],
            [2, 3, 0, 1],
            [3, 0, 1, 2],
        ],
        dtype=torch.int64,
    )
    scales = torch.tensor(
        [
            [0.5, 1.0],
            [0.25, 2.0],
            [1.5, 0.75],
            [2.0, 0.5],
        ],
        dtype=torch.float64,
    )
    zeros = torch.tensor(
        [[0.0, 1.0], [1.0, 2.0], [2.0, 0.0], [3.0, 1.0]],
        dtype=torch.float64,
    )
    rows = torch.tensor(
        [
            [1.0, 0.2, 0.0, 0.4],
            [0.0, 1.0, 0.1, 0.3],
            [0.2, 0.0, 1.0, 0.5],
            [0.1, 0.3, 0.2, 1.0],
            [1.0, 0.5, 0.0, 0.2],
            [0.0, 0.7, 0.5, 0.1],
            [0.3, 0.0, 1.2, 0.4],
            [0.4, 0.2, 0.3, 1.1],
            [0.2, 0.8, 0.1, 0.4],
            [0.6, 0.1, 0.4, 0.9],
        ],
        dtype=torch.float64,
    )
    common = {
        "weight": weight,
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "bits": 2,
        "group_size": 2,
        "rows": rows,
        "alpha": 0.5,
        "beta": 0.5,
        "rounds": 3,
        "shortlist": 8,
        "fractions": (0.5, 1.0),
        "tolerance": 0.03,
        "seed": 42,
    }
    result = _call_refine(**common)
    repeat = _call_refine(**common)
    assert result.codes.tolist() == repeat.codes.tolist()
    assert float(result.diagnostics["final_j"]) == pytest.approx(
        float(repeat.diagnostics["final_j"]), abs=1e-12
    )
    assert float(result.diagnostics["final_search_loss"]) == pytest.approx(
        float(repeat.diagnostics["final_search_loss"]), abs=1e-12
    )

    # Decoded weight and changed-code accounting are consistent.
    expected_weight = _oracle_decode(
        result.codes, scales, zeros, None, 2
    )
    np.testing.assert_allclose(
        _np64(result.weight), expected_weight, atol=1e-10, rtol=1e-9
    )
    changed = int((result.codes != codes).sum())
    assert int(result.diagnostics["changed_codes"]) == changed
    assert int(result.diagnostics["rounds"]) <= 3
    assert (
        int(result.diagnostics["search_rows"]),
        int(result.diagnostics["check1_rows"]),
        int(result.diagnostics["check2_rows"]),
    ) == (6, 2, 2)

    # Acceptance bounds: each subset is capped relative to its initial loss
    # and J never rises.
    tolerance = 0.03
    for prefix in ("search", "check1", "check2"):
        initial = float(result.diagnostics[f"initial_{prefix}_loss"])
        final = float(result.diagnostics[f"final_{prefix}_loss"])
        assert final <= (1.0 + tolerance) * initial + 1e-9
        assert final >= -1e-12
    assert float(result.diagnostics["final_j"]) <= float(
        result.diagnostics["initial_j"]
    ) + 1e-9
    assert float(result.diagnostics["final_j"]) >= float(
        result.diagnostics["final_search_loss"]
    ) - 1e-9


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is not available"
)
def test_refine_drq_cpu_cuda_parity():
    weight = torch.zeros((2, 2), dtype=torch.float64)
    codes = torch.eye(2, dtype=torch.int64)
    scales = torch.ones((2, 1), dtype=torch.float64)
    zeros = torch.zeros((2, 1), dtype=torch.float64)
    rows = math.sqrt(2.0) * torch.eye(2, dtype=torch.float64)

    def run(device: str):
        return _call_refine(
            weight=weight.to(device),
            codes=codes.to(device),
            scales=scales.to(device),
            zeros=zeros.to(device),
            rows=rows.to(device),
            alpha=0.5,
            beta=1.0,
            rounds=1,
            shortlist=8,
            fractions=(0.5,),
            tolerance=0.03,
        )

    cpu = run("cpu")
    gpu = run("cuda")
    assert cpu.codes.tolist() == gpu.codes.tolist()
    assert gpu.codes.device.type == "cuda"
    assert gpu.weight.device.type == "cuda"
    _assert_close(
        float(gpu.diagnostics["final_j"]),
        float(cpu.diagnostics["final_j"]),
    )


@pytest.mark.parametrize("default_device", ["meta"] + (["cuda"] if torch.cuda.is_available() else []))
def test_drq_sampling_ignores_default_device(default_device):
    rows = torch.arange(48, dtype=torch.float64, device="cpu").reshape(12, 4)

    def sample():
        capture = drq.DRQCapture(4, capacity=10)
        capture.add(rows)
        selected = capture.finalize()
        subsets = drq._split_rows(selected, search_size=4, check_size=2, seed=42)
        return selected, *subsets, *drq._max_singular(selected, exact_limit=1)

    with torch.device("cpu"):
        expected = sample()
    with torch.device(default_device):
        actual = sample()
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("copies", [(32,), (3, 1, 5), (1, 1, 1)])
def test_cpu_repeated_rows_preserve_top_right_singular_pair(dtype, copies):
    # A nonuniform run changes the answer if its multiplicity is discarded.
    rows = torch.tensor([[0., -3., 1., 2.], [2., 0., 1., 0.], [1., 4., -2., 1.]], dtype=dtype)
    matrix = rows[:len(copies)].repeat_interleave(torch.tensor(copies), dim=0)
    sigma2, right = drq._max_singular(matrix)
    gram = matrix.double().T @ matrix.double()
    values, vectors = torch.linalg.eigh(gram)
    expected = vectors[:, -1]
    expected = expected * expected[expected.abs() > 1e-3][0].sign()
    torch.testing.assert_close(sigma2.double(), values[-1], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(right.double(), expected, atol=1e-6, rtol=1e-6)
