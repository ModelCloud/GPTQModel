# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent FP64/QR contract tests for ``osaq_preprocess``.

The oracle never calls the production solver or its helpers.  It builds the
least-squares system from the OSAQ spec directly,

    [ sqrt(D) U^T ]          [ -sqrt(D) w ]
    [ sqrt(mu1) I  ] b  ~=  [      0      ],
    [ sqrt(mu2) v^T]          [      0      ]

and solves it with an explicit reduced QR factorization plus back
substitution.  That keeps the expected answer independent of the production
Cholesky path.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from gptqmodel.quantization.osaq import osaq_preprocess


def _np64(tensor: torch.Tensor) -> np.ndarray:
    return np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)


def _canonicalize_rows(basis: np.ndarray) -> np.ndarray:
    """Match the deterministic per-row sign convention used for auxiliary output."""

    out = np.array(basis, dtype=np.float64, copy=True)
    for row in out:
        anchor = int(np.argmax(np.abs(row)))
        if row[anchor] < 0.0:
            row *= -1.0
    return out


def _oracle_select_basis(hessian: np.ndarray, gamma: float) -> tuple[np.ndarray, int, float, float, float]:
    h = np.asarray(hessian, dtype=np.float64)
    h = 0.5 * (h + h.T)
    eigenvalues, eigenvectors = np.linalg.eigh(h)
    absolute = np.abs(eigenvalues)
    order = np.argsort(absolute, kind="stable")
    sorted_abs = absolute[order]
    total = math.fsum(float(value) for value in sorted_abs)
    if total == 0.0:
        return np.zeros((0, h.shape[0]), dtype=np.float64), 0, 0.0, 0.0, 0.0

    threshold = float(gamma) * total
    cumulative = 0.0
    k = 0
    for value in sorted_abs:
        k += 1
        cumulative += float(value)
        if cumulative >= threshold:
            break
    tolerance = 1e-12 * max(float(sorted_abs[-1]), 1e-300)
    boundary = float(sorted_abs[k - 1])
    while k < len(sorted_abs) and abs(float(sorted_abs[k]) - boundary) <= tolerance:
        k += 1
    selected = math.fsum(float(value) for value in sorted_abs[:k])
    basis = _canonicalize_rows(eigenvectors[:, order[:k]].T)
    return basis, k, selected, total, selected / total


def _qr_least_squares(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a full-column-rank least-squares system by explicit reduced QR."""

    q, r = np.linalg.qr(matrix, mode="reduced")
    y = q.T @ rhs
    columns = matrix.shape[1]
    solution = np.zeros(columns, dtype=np.float64)
    diagonal_scale = float(np.max(np.abs(np.diag(r)))) if columns else 0.0
    for index in range(columns - 1, -1, -1):
        pivot = r[index, index]
        if abs(pivot) <= 1e-14 * max(1.0, diagonal_scale):
            raise AssertionError(f"singular QR system at column {index}")
        tail = r[index, index + 1 :] @ solution[index + 1 :]
        solution[index] = (y[index] - tail) / pivot
    return solution


def _oracle_osaq(
    weight: np.ndarray,
    hessian: np.ndarray,
    *,
    gamma: float,
    temperature: float,
    mu1: float,
    mu2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    w = np.asarray(weight, dtype=np.float64)
    basis, k, _, _, _ = _oracle_select_basis(hessian, gamma)
    if k == 0:
        return w.copy(), np.zeros((w.shape[0], 0)), basis, 0

    absolute = np.abs(w)
    row_max = absolute.max(axis=1, keepdims=True)
    logits = (absolute - row_max) / float(temperature)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    identity = np.eye(k, dtype=np.float64)
    v = basis.sum(axis=1)
    sqrt_mu1 = math.sqrt(float(mu1))
    sqrt_mu2 = math.sqrt(float(mu2)) if mu2 > 0.0 else 0.0

    coefficients = np.empty((w.shape[0], k), dtype=np.float64)
    for row in range(w.shape[0]):
        s = probabilities[row]
        sqrt_s = np.sqrt(s)
        blocks = [
            sqrt_s[:, None] * basis.T,
            sqrt_mu1 * identity,
        ]
        rhs_blocks = [
            -sqrt_s * w[row],
            np.zeros(k, dtype=np.float64),
        ]
        if mu2 > 0.0:
            blocks.append(sqrt_mu2 * v[None, :])
            rhs_blocks.append(np.zeros(1, dtype=np.float64))
        coefficients[row] = _qr_least_squares(np.vstack(blocks), np.concatenate(rhs_blocks))

    corrected = w + coefficients @ basis
    return corrected, coefficients, basis, k


def _objective(
    weight: np.ndarray,
    coefficients: np.ndarray,
    basis: np.ndarray,
    *,
    temperature: float,
    mu1: float,
    mu2: float,
) -> float:
    w = np.asarray(weight, dtype=np.float64)
    absolute = np.abs(w)
    row_max = absolute.max(axis=1, keepdims=True)
    logits = (absolute - row_max) / float(temperature)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    if coefficients.shape[1] == 0:
        delta = np.zeros_like(w)
    else:
        delta = coefficients @ basis
    v = basis.sum(axis=1) if basis.shape[0] else np.zeros(0, dtype=np.float64)
    data = 0.5 * float(np.sum(probabilities * (w + delta) ** 2))
    ridge = 0.5 * float(mu1) * float(np.sum(coefficients**2))
    shift = 0.5 * float(mu2) * float(np.sum((coefficients @ v) ** 2)) if coefficients.shape[1] else 0.0
    return data + ridge + shift


def _relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(expected)), 1e-30)
    return float(np.linalg.norm(actual - expected)) / denominator


def _well_conditioned_hessian(columns: int, eigenvalues: list[float], seed: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    orthogonal, _ = np.linalg.qr(rng.standard_normal((columns, columns)))
    spectrum = np.diag(np.asarray(eigenvalues, dtype=np.float64))
    hessian = orthogonal @ spectrum @ orthogonal.T
    return 0.5 * (hessian + hessian.T)


@pytest.mark.parametrize(
    "rows,columns,eigenvalues,gamma,temperature,mu1,mu2",
    [
        (4, 5, [0.2, 0.5, 1.5, 4.0, 10.0], 0.3, 0.1, 1e-3, 1e-3),
        (3, 4, [0.3, 1.0, 2.5, 8.0], 0.1, 0.2, 5e-4, 2e-3),
        (1, 4, [0.1, 0.7, 2.0, 6.0], 0.2, 0.5, 1e-2, 0.0),
    ],
    ids=["small", "tail", "zero-mu2"],
)
def test_solver_matches_qr_oracle_with_relative_error(rows, columns, eigenvalues, gamma, temperature, mu1, mu2):
    rng = np.random.Generator(np.random.PCG64(1000 + rows * 17 + columns))
    hessian_np = _well_conditioned_hessian(columns, eigenvalues, 77 + columns)
    weight_np = rng.standard_normal((rows, columns))
    hessian = torch.from_numpy(hessian_np)
    weight = torch.from_numpy(weight_np)

    expected_weight, expected_coeff, expected_basis, expected_k = _oracle_osaq(
        weight_np,
        hessian_np,
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    result = osaq_preprocess(
        weight,
        hessian,
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
        work_dtype=torch.float64,
        return_aux=True,
    )

    assert result.k == expected_k
    assert result.skipped is False
    assert result.coefficients.shape == (rows, expected_k)
    assert result.basis.shape == (expected_k, columns)
    assert _relative_error(_np64(result.weight), expected_weight) <= 1e-10
    assert _relative_error(_np64(result.coefficients), expected_coeff) <= 1e-10
    assert np.max(np.abs(_np64(result.basis) - expected_basis)) <= 1e-10

    # The production sign convention makes every selected row's largest
    # component positive.  Verify it directly so auxiliary comparisons cannot
    # be satisfied by an accidental sign flip.
    basis_np = _np64(result.basis)
    for row in basis_np:
        anchor = int(np.argmax(np.abs(row)))
        assert row[anchor] > 0.0

    before = _objective(
        weight_np,
        np.zeros((rows, expected_k), dtype=np.float64),
        expected_basis,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    after = _objective(
        weight_np,
        _np64(result.coefficients),
        _np64(result.basis),
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    oracle = _objective(
        weight_np,
        expected_coeff,
        expected_basis,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    assert after <= before + 1e-12
    assert after <= oracle + 1e-10 * max(1.0, abs(oracle))
    assert result.max_residual <= 1e-8


def test_exact_hand_example_and_k_two_failure_of_strict_invariance():
    """Spec hand example: X=diag(1,0), w=(1,8)^T.

    Manually restricting U=[0,1] gives b=-8 s2/(s2+mu1+mu2) and preserves the
    live output.  Recovering Eq. (8) from H=diag(1,0) selects K=2, so strict
    invariance must fail; both behaviors are asserted below.
    """

    temperature, mu1, mu2 = 0.1, 1e-3, 1e-3

    # The single-direction closed form is exercised on a Hessian whose
    # low-curvature eigenvector is exactly the dead column e2.
    weight = torch.tensor([[1.0, 8.0]], dtype=torch.float64)
    low_only = torch.diag(torch.tensor([10.0, 0.5], dtype=torch.float64))
    single = osaq_preprocess(
        weight,
        low_only,
        gamma=0.01,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
        return_aux=True,
    )
    s = torch.softmax(torch.abs(weight) / temperature, dim=1)
    expected_b = -8.0 * s[0, 1] / (s[0, 1] + mu1 + mu2)
    assert single.k == 1
    assert single.basis.shape == (1, 2)
    assert torch.allclose(single.basis[0], torch.tensor([0.0, 1.0], dtype=torch.float64))
    assert single.coefficients[0, 0].item() == pytest.approx(expected_b.item(), abs=1e-12, rel=1e-12)
    assert (single.weight[0, 1] - 8.0).item() == pytest.approx(expected_b.item(), abs=1e-12)
    assert (single.weight[0, 0] - 1.0).item() == pytest.approx(0.0, abs=1e-12)

    # Full Eq. (8) selection on the literal hand example takes K=2.
    hessian_np = np.diag([1.0, 0.0])
    weight_np = np.array([[1.0, 8.0]], dtype=np.float64)
    expected_weight, expected_coeff, expected_basis, expected_k = _oracle_osaq(
        weight_np,
        hessian_np,
        gamma=0.1,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    assert expected_k == 2
    hessian = torch.from_numpy(hessian_np)
    result = osaq_preprocess(
        torch.from_numpy(weight_np),
        hessian,
        gamma=0.1,
        temperature=temperature,
        mu2=mu2,
        mu1=mu1,
        return_aux=True,
    )
    assert result.k == 2
    assert _relative_error(_np64(result.weight), expected_weight) <= 1e-10
    assert _relative_error(_np64(result.coefficients), expected_coeff) <= 1e-10
    assert np.max(np.abs(_np64(result.basis) - expected_basis)) <= 1e-10

    live_before = weight_np[:, 0]
    live_after = _np64(result.weight)[:, 0]
    assert abs(float(live_after[0] - live_before[0])) > 1e-4
    assert abs(float(live_after[0] - expected_weight[0, 0])) <= 1e-12


def test_cholesky_failure_reports_condition_and_does_not_retry(monkeypatch):
    """A real FP32 boundary failure must raise, not re-regularize silently."""

    # This SPD Hessian and outlier row produce a numerically non-PD FP32
    # system at mu1=1e-9; the same inputs are well-behaved in FP64.
    hessian = torch.tensor(
        [
            [7.121792177064119, -1.6906648332021241],
            [-1.6906648332021241, 0.40921463972699773],
        ],
        dtype=torch.float64,
    )
    weight = torch.tensor([[100.0, 0.0]], dtype=torch.float64)
    kwargs = {
        "gamma": 0.99,
        "temperature": 0.1,
        "mu1": 1e-9,
        "mu2": 0.0,
        "work_dtype": torch.float32,
    }

    # Positive control: the same mathematical problem succeeds in FP64.
    control = osaq_preprocess(weight, hessian, **{**kwargs, "work_dtype": torch.float64})
    assert control.k == 2
    assert torch.isfinite(control.weight).all()

    real_cholesky_ex = torch.linalg.cholesky_ex
    calls: list[tuple[int, ...]] = []

    def counting_cholesky_ex(matrix, *args, **kwargs):
        calls.append(tuple(matrix.shape))
        return real_cholesky_ex(matrix, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", counting_cholesky_ex)
    with pytest.raises(ValueError) as excinfo:
        osaq_preprocess(weight, hessian, **kwargs)

    message = str(excinfo.value)
    assert "Cholesky factorization failed at output row 0" in message
    assert "refusing to silently increase regularization" in message
    assert "condition number" in message
    token = message.split("condition number ", 1)[1].split(";", 1)[0].strip()
    assert token != "unavailable"
    condition = float(token)
    assert math.isfinite(condition)
    assert condition > 1e6
    # Exactly one factorization attempt: no hidden regularization retry.
    assert len(calls) == 1


def test_batched_cholesky_failure_reports_first_row_before_consuming_factors(monkeypatch):
    rows, columns = 4, 3
    generator = torch.Generator().manual_seed(11890)
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64)
    hessian = torch.eye(columns, dtype=torch.float64)
    real_cholesky_ex = torch.linalg.cholesky_ex
    real_cholesky_solve = torch.cholesky_solve
    calls: list[tuple[int, ...]] = []
    failure_injected = [False]

    def injecting_cholesky_ex(matrices, *args, **kwargs):
        calls.append(tuple(matrices.shape))
        factor, info = real_cholesky_ex(matrices, *args, **kwargs)
        if matrices.ndim == 3:
            failure_injected[0] = True
            info = info.clone()
            info[1] = 2
            info[2] = 1
        elif len(calls) == 2:
            # A per-row implementation would fail at the second row here.
            failure_injected[0] = True
            info = info.clone()
            info[0] = 2
        return factor, info

    def guarded_cholesky_solve(*args, **kwargs):
        if failure_injected[0]:
            raise AssertionError("consumed factors before checking factorization status")
        return real_cholesky_solve(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", injecting_cholesky_ex)
    monkeypatch.setattr(torch, "cholesky_solve", guarded_cholesky_solve)
    with pytest.raises(ValueError) as excinfo:
        osaq_preprocess(
            weight,
            hessian,
            gamma=0.5,
            temperature=0.1,
            mu1=1e-3,
            mu2=1e-3,
        )

    message = str(excinfo.value)
    assert "Cholesky factorization failed at output row 1" in message
    assert "condition number" in message
    assert "refusing to silently increase regularization" in message
    token = message.split("condition number ", 1)[1].split(";", 1)[0].strip()
    assert math.isfinite(float(token))
    assert calls == [(rows, columns, columns)]


def test_full_rank_repeated_spectrum_batched_solves_match_qr_oracle(monkeypatch):
    from gptqmodel.quantization import osaq as osaq_module

    rows, columns = 6, 16
    hessian_np = np.diag([1e-6] * 4 + [1.0] * (columns - 4))
    rng = np.random.Generator(np.random.PCG64(11890))
    weight_np = rng.standard_normal((rows, columns))
    gamma, temperature, mu1, mu2 = 1e-4, 0.1, 1e-3, 1e-3

    # Two matrices per row plus factors: force a batch size of two so the
    # full-rank repeated spectrum crosses several solve batches.
    monkeypatch.setattr(
        osaq_module,
        "_WORK_BYTES",
        2 * 2 * columns * columns * 8,
    )
    expected_weight, expected_coeff, expected_basis, expected_k = _oracle_osaq(
        weight_np,
        hessian_np,
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    result = osaq_preprocess(
        torch.from_numpy(weight_np),
        torch.from_numpy(hessian_np),
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
        return_aux=True,
    )

    assert result.k == expected_k == columns
    assert _relative_error(_np64(result.weight), expected_weight) <= 1e-10
    assert _relative_error(_np64(result.coefficients), expected_coeff) <= 1e-10
    assert np.max(np.abs(_np64(result.basis) - expected_basis)) <= 1e-10
    assert result.max_residual <= 1e-8


def test_batched_nonfinite_coefficient_reports_unsolvable_row_system(monkeypatch):
    rows, columns = 4, 3
    generator = torch.Generator().manual_seed(11891)
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64)
    hessian = torch.eye(columns, dtype=torch.float64)
    real_cholesky_solve = torch.cholesky_solve
    calls: list[tuple[int, ...]] = []

    def injecting_cholesky_solve(rhs, factor, *args, **kwargs):
        calls.append(tuple(rhs.shape))
        result = real_cholesky_solve(rhs, factor, *args, **kwargs)
        if result.ndim == 3:
            result = result.clone()
            result[1, 0, 0] = float("nan")
        return result

    monkeypatch.setattr(torch, "cholesky_solve", injecting_cholesky_solve)
    with pytest.raises(ValueError, match="non-finite row coefficient"):
        osaq_preprocess(
            weight,
            hessian,
            gamma=0.5,
            temperature=0.1,
            mu1=1e-3,
            mu2=1e-3,
        )
    assert calls == [(rows, columns, 1)]


def test_hessian_spectrum_scaling_is_invariant_and_scale_only_affects_diagnostics():
    columns = 5
    eigenvalues = [0.2, 0.5, 1.5, 4.0, 10.0]
    hessian_np = _well_conditioned_hessian(columns, eigenvalues, 211)
    rng = np.random.Generator(np.random.PCG64(212))
    weight_np = rng.standard_normal((4, columns))
    hessian = torch.from_numpy(hessian_np)
    weight = torch.from_numpy(weight_np)

    base = osaq_preprocess(weight, hessian, gamma=0.3, return_aux=True)
    assert base.k > 0

    for factor in (2.0**-12, 2.0**12):
        scaled = osaq_preprocess(weight, hessian * factor, gamma=0.3, return_aux=True)
        assert scaled.k == base.k
        assert _relative_error(_np64(scaled.weight), _np64(base.weight)) <= 1e-10
        assert scaled.total_energy == pytest.approx(base.total_energy * factor, rel=1e-12, abs=0.0)
        assert scaled.selected_energy == pytest.approx(base.selected_energy * factor, rel=1e-12, abs=0.0)
        assert scaled.energy_fraction == pytest.approx(base.energy_fraction, rel=1e-12, abs=0.0)

    # hessian_scale changes only the reported spectral units, not K/U/b.
    quarter = osaq_preprocess(weight, hessian, gamma=0.3, hessian_scale=0.25, return_aux=True)
    quadruple = osaq_preprocess(weight, hessian, gamma=0.3, hessian_scale=4.0, return_aux=True)
    assert quarter.k == quadruple.k == base.k
    assert _relative_error(_np64(quarter.weight), _np64(quadruple.weight)) <= 1e-12
    assert _relative_error(_np64(quarter.weight), _np64(base.weight)) <= 1e-12
    assert quadruple.total_energy == pytest.approx(quarter.total_energy * 16.0, rel=1e-12)
    assert quadruple.selected_energy == pytest.approx(quarter.selected_energy * 16.0, rel=1e-12)
    assert quadruple.energy_fraction == pytest.approx(quarter.energy_fraction, rel=1e-12)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_rejects_nonfinite_weight_and_hessian_values(bad):
    weight = torch.ones((2, 2), dtype=torch.float64)
    hessian = torch.eye(2, dtype=torch.float64)
    weight[0, 1] = bad
    with pytest.raises(ValueError, match="non-finite"):
        osaq_preprocess(weight, hessian)

    weight = torch.ones((2, 2), dtype=torch.float64)
    hessian[1, 0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        osaq_preprocess(weight, hessian)


def test_rejects_negative_spectrum_and_nonfinite_scaled_energy():
    weight = torch.ones((1, 2), dtype=torch.float64)

    negative = torch.diag(torch.tensor([1.0, -1e-3], dtype=torch.float64))
    with pytest.raises(ValueError, match="negative eigenvalue"):
        osaq_preprocess(weight, negative)

    # Finite Hessian and finite hessian_scale can still overflow the scaled
    # spectrum; the solver must reject it rather than propagate inf.
    positive = torch.diag(torch.tensor([2.0, 2.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="non-finite"):
        osaq_preprocess(weight, positive, hessian_scale=1e308)


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"gamma": float("nan")}, "gamma"),
        ({"gamma": 1.0}, "gamma"),
        ({"temperature": float("inf")}, "temperature"),
        ({"mu1": float("nan")}, "mu1"),
        ({"mu2": float("inf")}, "mu2"),
        ({"hessian_scale": float("nan")}, "hessian_scale"),
        ({"hessian_scale": 0.0}, "hessian_scale"),
        ({"work_dtype": torch.int32}, "work_dtype"),
    ],
)
def test_rejects_invalid_parameters(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        osaq_preprocess(
            torch.ones((1, 2), dtype=torch.float64),
            torch.eye(2, dtype=torch.float64),
            **kwargs,
        )


def test_boundary_degenerate_cluster_includes_whole_tied_group():
    weight_np = np.array([[1.0, -1.0, 0.5, 2.0]], dtype=np.float64)
    hessian_np = np.diag([0.2, 0.5, 0.5, 10.0])
    weight = torch.from_numpy(weight_np)
    hessian = torch.from_numpy(hessian_np)
    gamma, temperature, mu1, mu2 = 0.06, 0.1, 1e-3, 1e-3

    expected_weight, _, _, expected_k = _oracle_osaq(
        weight_np,
        hessian_np,
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    result = osaq_preprocess(
        weight,
        hessian,
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
        return_aux=True,
    )
    assert result.k == expected_k == 3
    assert result.total_energy == pytest.approx(11.2, rel=1e-12, abs=1e-12)
    assert result.selected_energy == pytest.approx(1.2, rel=1e-12, abs=1e-12)
    assert result.energy_fraction == pytest.approx(1.2 / 11.2, rel=1e-12, abs=1e-12)
    assert _relative_error(_np64(result.weight), expected_weight) <= 1e-10

    # Repeated eigenvalues may rotate the basis inside their eigenspace; the
    # subspace projector, not individual row signs, is the invariant.
    projector = _np64(result.basis).T @ _np64(result.basis)
    expected_projector = np.diag([1.0, 1.0, 1.0, 0.0])
    assert np.max(np.abs(projector - expected_projector)) <= 1e-10

    # A tiny perturbation within the spectrum-scaled tolerance stays in the
    # same boundary cluster; the selected energy records the actual value.
    perturbed_np = np.diag([0.2, 0.5, 0.5 + 5e-13, 10.0])
    perturbed_expected_weight, _, _, perturbed_k = _oracle_osaq(
        weight_np,
        perturbed_np,
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
    )
    perturbed = osaq_preprocess(
        weight,
        torch.from_numpy(perturbed_np),
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
        return_aux=True,
    )
    assert perturbed.k == perturbed_k == 3
    assert perturbed.selected_energy == pytest.approx(1.2 + 5e-13, rel=0, abs=1e-12)
    assert _relative_error(_np64(perturbed.weight), perturbed_expected_weight) <= 1e-10


def test_zero_spectrum_skips_without_modifying_weights():
    weight = torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=torch.float64)
    hessian = torch.zeros((2, 2), dtype=torch.float64)

    result = osaq_preprocess(weight, hessian, return_aux=True)

    assert result.skipped is True
    assert result.k == 0
    assert result.total_energy == 0.0
    assert result.selected_energy == 0.0
    assert result.energy_fraction == 0.0
    assert result.max_residual == 0.0
    assert torch.equal(result.weight, weight)
    assert result.coefficients.shape == (2, 0)
    assert result.basis.shape == (0, 2)


def test_empty_rows_and_empty_columns_are_handled_without_crashing():
    hessian = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))

    empty_rows = torch.empty((0, 3), dtype=torch.float64)

    result = osaq_preprocess(empty_rows, hessian, gamma=0.5, return_aux=True)

    assert result.skipped is False
    assert result.weight.shape == (0, 3)
    assert result.coefficients.shape == (0, result.k)
    assert result.basis.shape == (result.k, 3)
    assert result.k == 2
    assert result.total_energy == pytest.approx(6.0)
    assert result.selected_energy == pytest.approx(3.0)
    assert result.max_residual == 0.0

    empty_columns = torch.empty((2, 0), dtype=torch.float64)

    zero_hessian = torch.empty((0, 0), dtype=torch.float64)

    result = osaq_preprocess(empty_columns, zero_hessian, return_aux=True)

    assert result.skipped is True
    assert result.k == 0
    assert result.weight.shape == (2, 0)
    assert result.coefficients.shape == (2, 0)
    assert result.basis.shape == (0, 0)


def test_strided_weight_and_hessian_match_contiguous_views():
    columns, rows = 4, 3
    rng = torch.Generator().manual_seed(909)
    contiguous_weight = torch.randn((rows, columns), generator=rng, dtype=torch.float64)

    # Transposed storage view: shape [rows, columns], non-contiguous.
    weight_storage = torch.empty((columns, rows), dtype=torch.float64).copy_(contiguous_weight.T)
    strided_weight = weight_storage.T

    assert not strided_weight.is_contiguous()

    factor = torch.randn((columns, columns), generator=rng, dtype=torch.float64)

    contiguous_hessian = factor.T @ factor + torch.eye(columns, dtype=torch.float64)

    hessian_storage = torch.empty((columns, columns * 2), dtype=torch.float64).zero_()
    strided_hessian = hessian_storage[:, ::2]
    strided_hessian.copy_(contiguous_hessian)

    assert not strided_hessian.is_contiguous()

    weight_before = strided_weight.clone()
    hessian_before = strided_hessian.clone()

    strided_result = osaq_preprocess(
        strided_weight,
        strided_hessian,
        gamma=0.2,
        temperature=0.1,
        return_aux=True,
    )
    contiguous_result = osaq_preprocess(
        contiguous_weight,
        contiguous_hessian,
        gamma=0.2,
        temperature=0.1,
        return_aux=True,
    )

    assert strided_result.k == contiguous_result.k
    assert _relative_error(_np64(strided_result.weight), _np64(contiguous_result.weight)) <= 1e-12
    assert torch.equal(strided_weight, weight_before)
    assert torch.equal(strided_hessian, hessian_before)


def test_dead_channels_absorb_dead_outliers_without_changing_live_output():
    temperature, mu1 = 0.1, 1e-3
    live_before = 1.0
    for dead_pair in ((80.0, 0.0), (160.0, 0.0), (80.0, -40.0)):
        hessian = torch.diag(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
        weight = torch.tensor([[live_before, *dead_pair]], dtype=torch.float64)

        result = osaq_preprocess(
            weight,
            hessian,
            gamma=0.1,
            temperature=temperature,
            mu1=mu1,
            mu2=0.0,
            return_aux=True,
        )
        assert result.k == 3
        assert result.total_energy == pytest.approx(1.0, rel=1e-12)
        assert result.selected_energy == pytest.approx(1.0, rel=1e-12)
        # The live channel is untouched while dead channels absorb the outlier.
        assert result.weight[0, 0].item() == pytest.approx(live_before, abs=1e-12)
        assert torch.isfinite(result.weight).all()
        assert abs(result.weight[0, 1].item() - dead_pair[0]) > 1e-6


def test_adding_dead_channels_leaves_live_output_invariant():
    weight_two = torch.tensor([[1.0, 80.0]], dtype=torch.float64)
    weight_three = torch.tensor([[1.0, 80.0, 0.0]], dtype=torch.float64)
    hessian_two = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    hessian_three = torch.diag(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))

    result_two = osaq_preprocess(
        weight_two,
        hessian_two,
        gamma=0.1,
        temperature=0.1,
        mu1=1e-3,
        mu2=0.0,
        return_aux=True,
    )
    result_three = osaq_preprocess(
        weight_three,
        hessian_three,
        gamma=0.1,
        temperature=0.1,
        mu1=1e-3,
        mu2=0.0,
        return_aux=True,
    )
    assert result_two.k == 2
    assert result_three.k == 3
    assert result_two.weight[0, 0].item() == pytest.approx(1.0, abs=1e-12)
    assert result_three.weight[0, 0].item() == pytest.approx(1.0, abs=1e-12)

    # Without a dead channel the single live channel is shrunk by the ridge
    # term: s=1, v=1, A=1+mu1, b=-1/(1+mu1), so w'=mu1/(1+mu1).  This is the
    # control proving the invariant above is specific to dead channels.
    single_live = osaq_preprocess(
        torch.tensor([[1.0]], dtype=torch.float64),
        torch.tensor([[1.0]], dtype=torch.float64),
        gamma=0.1,
        temperature=0.1,
        mu1=1e-3,
        mu2=0.0,
        return_aux=True,
    )
    assert single_live.weight[0, 0].item() == pytest.approx(1e-3 / (1.0 + 1e-3), abs=1e-12)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
@pytest.mark.parametrize("rows,energy", [(1, 1.), (1, 0.), (0, 1.)])
def test_osaq_mps_fp64_auxiliaries_stay_on_cpu(rows, energy):
    weight = torch.tensor([[4., 1., -1.]])[:rows]
    hessian = torch.diag(torch.tensor([1., 4., 9.])) * energy
    expected = osaq_preprocess(weight, hessian, return_aux=True)
    actual = osaq_preprocess(weight.to("mps"), hessian.to("mps"), return_aux=True)
    assert actual.weight.device.type == "mps" and actual.weight.dtype == weight.dtype
    assert torch.equal(actual.weight.cpu(), expected.weight)
    for name in ("coefficients", "basis"):
        aux = getattr(actual, name)
        assert aux.device.type == "cpu" and aux.dtype == torch.float64
        assert torch.equal(aux, getattr(expected, name))
