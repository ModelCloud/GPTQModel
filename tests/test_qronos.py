# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent FP64 oracles and boundary tests for the Qronos solver."""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.qronos import (
    estimate_spectral_norm,
    qronos_first_column,
    qronos_solve,
)


def _round_grid(value: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return torch.round(value).clamp(lo, hi)


def _oracle_solve(weight, x, a, *, damping, lo, hi):
    """Direct X/A-space oracle: enumerate first code, then QR/SVD tails."""
    w = weight.to(torch.float64).clone()
    x = x.to(torch.float64)
    a = a.to(torch.float64)
    rows, cols = w.shape
    q = torch.zeros_like(w)
    candidates = torch.arange(
        math.ceil(lo), math.floor(hi) + 1, dtype=torch.float64
    )
    dead = torch.diagonal(a.T @ a) == 0
    w[:, dead] = 0.0
    zero_code = _round_grid(torch.tensor(0.0, dtype=torch.float64), lo, hi)

    for row in range(rows):
        w_row = w[row]
        xw = x @ w_row
        if dead[0]:
            q[row, 0] = zero_code
        else:
            tail_term = a[:, 1:] @ w_row[1:]
            best_p = None
            best_res = None
            for p in candidates:
                residual = xw - a[:, 0] * p - tail_term
                score = float((residual * residual).sum())
                if best_res is None or score < best_res:
                    best_res = score
                    best_p = float(p)
            q[row, 0] = best_p

        for t in range(1, cols):
            if dead[t]:
                q[row, t] = zero_code
                continue
            prefix = a[:, :t] @ q[row, :t]
            rhs = xw - prefix
            free = cols - t
            if damping > 0.0:
                design = torch.cat(
                    (
                        a[:, t:],
                        math.sqrt(damping)
                        * torch.eye(free, dtype=torch.float64),
                    ),
                    dim=0,
                )
                target = torch.cat(
                    (rhs, math.sqrt(damping) * w_row[t:]), dim=0
                )
            else:
                design = a[:, t:]
                target = rhs
            solution = torch.linalg.lstsq(design, target).solution
            q[row, t] = _round_grid(solution[0], lo, hi)
    return q


def _matrices(a, x, damping):
    h = a.T @ a
    g = a.T @ x
    delta = g - h
    eye = torch.eye(h.shape[0], dtype=h.dtype, device=h.device)
    inverse = torch.linalg.inv(h + damping * eye)
    factor = torch.linalg.cholesky(inverse).T
    return h, delta, factor


def _quantizer(lo, hi):
    return lambda values: _round_grid(values, lo, hi)


def test_first_code_counterexample_matches_spec():
    a = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    x = torch.eye(2, dtype=torch.float64)
    w = torch.tensor([[0.6, 0.4]], dtype=torch.float64)
    h = a.T @ a
    delta = a.T @ x - h
    factor = torch.linalg.cholesky(torch.linalg.inv(h)).T
    quantize = _quantizer(-1.0, 2.0)

    q = qronos_solve(w, h, delta, 0.0, factor, quantize)
    assert q[0, 0].item() == 0.0

    a2 = torch.tensor([[1.0, 1.0], [0.0, 2.0]], dtype=torch.float64)
    h2 = a2.T @ a2
    delta2 = a2.T @ x - h2
    factor2 = torch.linalg.cholesky(torch.linalg.inv(h2)).T
    q2 = qronos_solve(w, h2, delta2, 0.0, factor2, quantize)
    assert q2[0, 0].item() == 0.0

    x3 = torch.tensor([[1.0, 0.0], [0.0, 0.25]], dtype=torch.float64)
    h3 = a.T @ a
    delta3 = a.T @ x3 - h3
    factor3 = torch.linalg.cholesky(torch.linalg.inv(h3)).T
    q3 = qronos_solve(w, h3, delta3, 0.0, factor3, quantize)
    assert q3[0, 0].item() == 0.0


@pytest.mark.parametrize("damping", [0.0, 0.1])
@pytest.mark.parametrize("mismatched", [False, True])
def test_qronos_matches_fp64_oracle_random(damping, mismatched):
    generator = torch.Generator().manual_seed(17)
    m, n, d = 32, 7, 3
    a = torch.randn((m, n), generator=generator, dtype=torch.float64)
    if mismatched:
        x = a + 0.1 * torch.randn(
            (m, n), generator=generator, dtype=torch.float64
        )
    else:
        x = a
    w = torch.randn((d, n), generator=generator, dtype=torch.float64)
    h, delta, factor = _matrices(a, x, damping)
    got = qronos_solve(w, h, delta, damping, factor, _quantizer(-2.0, 2.0))
    expected = _oracle_solve(w, x, a, damping=damping, lo=-2.0, hi=2.0)
    assert torch.equal(got, expected)


def test_qronos_first_column_continuous_matches_oracle_tail():
    generator = torch.Generator().manual_seed(19)
    m, n, d = 16, 5, 2
    a = torch.randn((m, n), generator=generator, dtype=torch.float64)
    x = a + 0.1 * torch.randn(
        (m, n), generator=generator, dtype=torch.float64
    )
    w = torch.randn((d, n), generator=generator, dtype=torch.float64) * 0.5
    damping = 0.1
    h, delta, factor = _matrices(a, x, damping)
    q_col, tail = qronos_first_column(
        w, h, delta, damping, factor, _quantizer(-2.0, 2.0)
    )
    assert q_col.shape == (d,)
    assert tail.shape == (d, n - 1)
    xw = (x @ w.T).T
    prefix = (a[:, :1] @ q_col.to(torch.float64).unsqueeze(0)).T
    for row in range(d):
        rhs = xw[row] - prefix[row]
        design = torch.cat(
            (
                a[:, 1:],
                math.sqrt(damping) * torch.eye(n - 1, dtype=torch.float64),
            ),
            dim=0,
        )
        target = torch.cat((rhs, math.sqrt(damping) * w[row, 1:]), dim=0)
        expected = torch.linalg.lstsq(design, target).solution
        assert torch.allclose(tail[row], expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("mismatched", [False, True])
def test_qronos_tail_preserves_the_source_in_nearly_singular_directions(mismatched):
    hessian = torch.tensor([[1., 0., 0.], [0., 1., 0.99999], [0., 0.99999, 1.]])
    weight = torch.tensor([[0., 0.31, 0.77]])
    damping = 1e-6
    damped = hessian.double() + damping * torch.eye(3, dtype=torch.float64)
    factor = torch.linalg.cholesky(torch.linalg.inv(damped), upper=True).float()
    delta = torch.zeros_like(hessian)
    if mismatched:
        delta[1, 1] = 1e-6
        delta[2, 1] = -1e-6
    _, tail = qronos_first_column(
        weight, hessian, delta if mismatched else None, damping, factor, torch.round
    )

    cross_gram = hessian.double() + delta.double()
    rhs = weight.double() @ cross_gram[1:, :].T + damping * weight[:, 1:].double()
    expected = torch.linalg.solve(damped[1:, 1:], rhs.T).T
    torch.testing.assert_close(tail.double(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("damping", [0.1, 0.5])
def test_qronos_duplicate_columns_and_tail(damping):
    a = torch.tensor(
        [
            [1.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, -0.5],
            [0.5, 0.5, 0.5, 0.0],
        ],
        dtype=torch.float64,
    )
    x = a + 0.2 * torch.tensor(
        [
            [0.0, 0.1, -0.1, 0.0],
            [0.1, 0.0, 0.0, -0.1],
            [0.0, 0.0, 0.1, 0.1],
        ],
        dtype=torch.float64,
    )
    w = torch.tensor(
        [[1.2, -0.7, 0.4, 0.9], [-0.3, 1.1, -0.5, 0.2]],
        dtype=torch.float64,
    )
    h, delta, factor = _matrices(a, x, damping)
    got = qronos_solve(w, h, delta, damping, factor, _quantizer(-2.0, 2.0))
    expected = _oracle_solve(w, x, a, damping=damping, lo=-2.0, hi=2.0)
    assert torch.equal(got, expected)


def test_qronos_dead_column_selects_nearest_zero_code():
    a = torch.tensor(
        [[0.0, 1.0, 0.5], [0.0, 0.0, 0.5], [0.0, 1.0, 0.0]],
        dtype=torch.float64,
    )
    x = a + torch.tensor(
        [[0.2, 0.0, 0.1], [0.1, 0.2, 0.0], [0.0, 0.1, 0.2]],
        dtype=torch.float64,
    )
    w = torch.tensor(
        [[0.8, 0.4, -0.2], [-0.5, 0.3, 0.7]], dtype=torch.float64
    )
    h, delta, factor = _matrices(a, x, 0.2)
    got = qronos_solve(w, h, delta, 0.2, factor, _quantizer(-2.0, 2.0))
    assert got[:, 0].tolist() == [0.0, 0.0]


def test_qronos_single_column_and_constant_rows():
    generator = torch.Generator().manual_seed(23)
    a = torch.randn((9, 1), generator=generator, dtype=torch.float64) + 0.5
    x = a + 0.05 * torch.randn(
        (9, 1), generator=generator, dtype=torch.float64
    )
    w = torch.tensor([[3.0], [3.0], [-2.0]], dtype=torch.float64)
    h, delta, factor = _matrices(a, x, 0.1)
    got = qronos_solve(w, h, delta, 0.1, factor, _quantizer(-4.0, 4.0))
    expected = _oracle_solve(w, x, a, damping=0.1, lo=-4.0, hi=4.0)
    assert torch.equal(got, expected)


@pytest.mark.parametrize("value", [-1.5, -0.5, 0.5, 1.5, 2.5])
def test_qronos_half_grid_boundaries_follow_torch_round(value):
    a = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64) * 4.0
    x = torch.eye(2, dtype=torch.float64) * 4.0
    w = torch.tensor([[value, 0.0]], dtype=torch.float64) / 4.0
    h, delta, factor = _matrices(a, x, 0.0)
    got = qronos_solve(w.clone(), h, delta, 0.0, factor, _quantizer(-4.0, 4.0))
    expected = _oracle_solve(w, x, a, damping=0.0, lo=-4.0, hi=4.0)
    assert torch.equal(got, expected)


def test_qronos_large_values_stay_finite():
    a = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64) * 1e6
    x = a + torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    w = torch.tensor([[1e6, -1e6]], dtype=torch.float64) / 1e6
    h, delta, factor = _matrices(a, x, 0.1)
    got = qronos_solve(w.clone(), h, delta, 0.1, factor, _quantizer(-4.0, 4.0))
    expected = _oracle_solve(w, x, a, damping=0.1, lo=-4.0, hi=4.0)
    assert torch.isfinite(got).all()
    assert torch.equal(got, expected)


def test_qronos_solve_does_not_mutate_inputs():
    a = torch.eye(2, dtype=torch.float64) * 2.0
    x = torch.eye(2, dtype=torch.float64) * 2.0 + 0.1
    w = torch.randn(
        (3, 2), dtype=torch.float64, generator=torch.Generator().manual_seed(7)
    )
    h, delta, factor = _matrices(a, x, 0.0)
    w0, h0, d0, f0 = w.clone(), h.clone(), delta.clone(), factor.clone()
    qronos_solve(w, h, delta, 0.0, factor, _quantizer(-4.0, 4.0))
    assert torch.equal(w, w0)
    assert torch.equal(h, h0)
    assert torch.equal(delta, d0)
    assert torch.equal(factor, f0)


def test_estimate_spectral_norm_matches_eigvals_and_is_deterministic():
    generator = torch.Generator().manual_seed(31)
    factor = torch.randn((12, 12), generator=generator, dtype=torch.float64)
    matrix = factor.T @ factor + 0.5 * torch.eye(12, dtype=torch.float64)
    expected = torch.linalg.eigvalsh(matrix).max().item()
    got = estimate_spectral_norm(matrix, iterations=30)
    assert math.isclose(got, expected, rel_tol=1e-2, abs_tol=1e-2)
    assert got == estimate_spectral_norm(matrix, iterations=30)


@pytest.mark.parametrize("scale", [2.0**-80, 1.0, 2.0**80])
def test_spectral_norm_preserves_hessian_scale(scale):
    hessian = torch.tensor([[4., 2.], [2., 3.]]) * scale
    expected = torch.linalg.eigvalsh(hessian.double())[-1].item()
    assert estimate_spectral_norm(hessian) / expected == pytest.approx(1.0, rel=1e-6)


def test_spectral_norm_restarts_for_null_initial_direction():
    # A single calibration row orthogonal to the deterministic initial vector.
    seed = torch.sin(torch.arange(1, 3, dtype=torch.float64) * 12.9898 + 78.233)
    seed /= seed.norm()
    row = torch.stack((seed[1], -seed[0]))
    hessian = torch.outer(row, row)
    assert estimate_spectral_norm(hessian) == pytest.approx(row.square().sum().item())
    assert estimate_spectral_norm(torch.zeros_like(hessian)) == 0.0


_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="accelerator unavailable"
        ),
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("scale", [2.0**-30, 1.0, 2.0**20])
def test_spectral_norm_preserves_fp32_under_autocast(device, scale):
    hessian = torch.tensor([[4., 2.], [2., 3.]], device=device) * scale
    expected = torch.linalg.eigvalsh(hessian.cpu().double())[-1].item()
    with torch.autocast(device, dtype=torch.float16):
        assert torch.is_autocast_enabled(device)
        got = estimate_spectral_norm(hessian)
        assert torch.is_autocast_enabled(device)
    assert got / expected == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
def test_spectral_norm_second_start_recovers_nonzero_lower_eigenspace(device):
    # The fixed seed is an eigenvector of the lower eigenvalue. Its product is
    # nonzero, so the first start stays in that invariant subspace. The second
    # deterministic start from the strongest channel must find the leading
    # eigenvalue.
    s = torch.sin(
        torch.arange(1, 3, dtype=torch.float64, device=device) * 12.9898 + 78.233
    )
    u = torch.stack((s[1], -s[0]))
    u = u / u.norm()
    hessian = torch.eye(2, dtype=torch.float64, device=device) + 0.5 * torch.outer(
        u, u
    )
    expected = torch.linalg.eigvalsh(hessian.cpu()).max().item()
    assert expected == pytest.approx(1.5, rel=1e-12)
    for iterations, tolerance in ((10, 1e-4), (30, 1e-6), (60, 1e-6)):
        got = estimate_spectral_norm(hessian, iterations=iterations)
        assert got == pytest.approx(expected, rel=tolerance)


class _ScalarReadRecorder(TorchDispatchMode):
    def __init__(self):
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) == "aten._local_scalar_dense.default":
            self.reads += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("device", _DEVICES)
def test_spectral_norm_does_not_read_scalar_per_power_iteration(device):
    hessian = torch.eye(128, dtype=torch.float32, device=device) * 2.0
    recorder = _ScalarReadRecorder()
    with recorder:
        got = estimate_spectral_norm(hessian, iterations=20)
    assert got == pytest.approx(2.0, rel=1e-5)
    # Only the final scalar result may be read on the host.
    assert recorder.reads <= 2


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "value"),
    [(torch.float32, 3e38), (torch.float64, 1.5e308)],
)
def test_spectral_norm_returns_zero_when_iteration_overflows(
    device, dtype, value
):
    matrix = torch.full((2, 2), value, dtype=dtype, device=device)
    assert estimate_spectral_norm(matrix, iterations=4) == 0.0


def test_qronos_solver_rejects_invalid_inputs():
    w = torch.zeros((2, 3), dtype=torch.float64)
    h = torch.eye(3, dtype=torch.float64)
    factor = torch.eye(3, dtype=torch.float64) * 2.0
    with pytest.raises(ValueError):
        qronos_solve(
            w, torch.eye(2, dtype=torch.float64), None, 0.0, factor,
            _quantizer(-1.0, 1.0),
        )
    with pytest.raises(ValueError):
        qronos_solve(
            w, h, torch.zeros((3, 3), dtype=torch.float64), -1.0, factor,
            _quantizer(-1.0, 1.0),
        )
    with pytest.raises(ValueError):
        qronos_solve(
            w, torch.full((3, 3), float("nan"), dtype=torch.float64), None, 0.0,
            factor, _quantizer(-1.0, 1.0),
        )
    with pytest.raises(ValueError):
        qronos_solve(
            w, h, None, 0.0, torch.zeros((3, 3), dtype=torch.float64),
            _quantizer(-1.0, 1.0),
        )
    with pytest.raises(ValueError):
        qronos_solve(
            w, h, None, 0.0, torch.tensor(
                [[1.0, 0.0, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 1.0]],
                dtype=torch.float64,
            ),
            _quantizer(-1.0, 1.0),
        )
