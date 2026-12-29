# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from gptqmodel.quantization.tesseraq import (
    TesseraQGrid,
    TesseraQState,
    build_grid,
    finalize,
    fold_scale,
    hardening_scores,
    initialize_state,
    rounding_activation,
    rounding_inverse,
    select_hardening,
    soft_dequant,
)


# ---------------------------------------------------------------------------
# Independent FP64 oracle helpers. Expected values are never produced by the
# module under test.
# ---------------------------------------------------------------------------


def _oracle_h(x, name="rectified"):
    x64 = x.to(torch.float64)
    if name == "rectified":
        return torch.clamp(1.2 * torch.sigmoid(x64) - 0.1, 0.0, 1.0)
    return torch.sigmoid(x64)


def _oracle_h_inv(r, name="rectified"):
    r64 = r.to(torch.float64)
    if name == "rectified":
        return torch.log((r64 + 0.1) / (1.1 - r64))
    zero = r64 <= 0
    one = r64 >= 1
    safe = torch.where(zero | one, torch.full_like(r64, 0.5), r64)
    result = torch.log(safe) - torch.log1p(-safe)
    result = torch.where(zero, torch.full_like(result, -float("inf")), result)
    return torch.where(one, torch.full_like(result, float("inf")), result)


def _oracle_grid(weight, bits, group_size, scale_floor=1e-5):
    w = weight.to(torch.float64)
    rows, cols = w.shape
    groups = (cols + group_size - 1) // group_size
    maxq = (1 << bits) - 1
    scale = torch.empty((rows, groups), dtype=torch.float32)
    zero = torch.empty((rows, groups), dtype=torch.float32)
    for g in range(groups):
        start = g * group_size
        stop = min(start + group_size, cols)
        block = w[:, start:stop]
        lo = block.amin(dim=1)
        hi = block.amax(dim=1)
        span = hi - lo
        constant = span == 0
        all_zero = constant & (lo == 0)
        positive = constant & (lo > 0)
        negative = constant & (lo < 0)

        zeros = torch.zeros_like(lo)
        lo_eff = torch.minimum(lo, zeros)
        hi_eff = torch.maximum(hi, zeros)
        span_eff = hi_eff - lo_eff

        s64 = torch.clamp(span_eff, min=scale_floor) / maxq
        s64 = torch.where(positive, lo / maxq, s64)
        s64 = torch.where(negative, (-lo) / maxq, s64)
        s64 = torch.where(all_zero, torch.ones_like(s64), s64)
        s32 = s64.to(torch.float32)

        z = torch.round(-lo_eff / s32.to(torch.float64))
        z = torch.clamp(z, min=0.0, max=float(maxq))
        z = torch.where(all_zero, torch.zeros_like(z), z)
        z = torch.where(positive, torch.zeros_like(z), z)
        z = torch.where(negative, torch.full_like(z, float(maxq)), z)
        scale[:, g] = s32
        zero[:, g] = z.to(torch.float32)
    g_idx = torch.arange(cols, dtype=torch.int32) // group_size
    return scale, zero, maxq, g_idx


def _oracle_expand(grid, dtype=torch.float64):
    idx = grid.g_idx.to(torch.int64)
    return (
        grid.scale.index_select(1, idx).to(dtype=dtype),
        grid.zero.index_select(1, idx).to(dtype=dtype),
    )


def _oracle_state(weight, grid, activation="rectified"):
    w = weight.to(torch.float64)
    scale, _ = _oracle_expand(grid)
    quotient = w / scale
    fraction = (quotient - torch.floor(quotient)).clamp(0.0, 1.0)
    if activation == "sigmoid":
        eps = torch.finfo(torch.float64).eps
        fraction = fraction.clamp(min=eps, max=1.0 - eps)
    nu = _oracle_h_inv(fraction, activation).to(torch.float32)
    v = torch.zeros_like(grid.scale, dtype=torch.float32)
    hard_mask = torch.zeros_like(weight, dtype=torch.bool)
    hard_code = torch.zeros_like(weight, dtype=torch.int32)
    return TesseraQState(nu=nu, v=v, hard_mask=hard_mask, hard_code=hard_code)


def _oracle_fold(scale, v, activation="rectified", use_scale_factor=True, dtype=torch.float16):
    scale64 = scale.to(torch.float64)
    if use_scale_factor:
        factor = 2.0 * _oracle_h(v.to(torch.float64), activation)
    else:
        factor = torch.ones_like(scale64)
    return (scale64 * factor).to(dtype=dtype)


def _oracle_codes(weight, grid, state, activation="rectified"):
    w = weight.to(torch.float64)
    scale, zero = _oracle_expand(grid)
    alpha = torch.where(
        state.hard_mask,
        state.hard_code.to(torch.float64),
        (state.nu > 0).to(torch.float64),
    )
    code = torch.clamp(torch.floor(w / scale) + alpha + zero, min=0.0, max=float(grid.maxq))
    return torch.round(code).to(torch.int32)


def _state_from_alphas(alphas, activation="rectified"):
    a = torch.tensor(alphas, dtype=torch.float64)
    nu = _oracle_h_inv(a, activation).to(torch.float32)
    v = torch.zeros((nu.shape[0], 1), dtype=torch.float32)
    hard_mask = torch.zeros_like(nu, dtype=torch.bool)
    hard_code = torch.zeros_like(nu, dtype=torch.int32)
    return TesseraQState(nu=nu, v=v, hard_mask=hard_mask, hard_code=hard_code)


# ---------------------------------------------------------------------------
# Activation helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["rectified", "sigmoid"])
def test_activation_round_trip_and_endpoints(name):
    eps = 1e-6
    residual = torch.tensor(
        [0.0, 0.5 - eps, 0.5, 0.5 + eps, 1.0 - eps, 0.25, 0.75, 1.0],
        dtype=torch.float64,
    )
    expected_inv = _oracle_h_inv(residual, name)
    actual_inv = rounding_inverse(residual, name)
    torch.testing.assert_close(actual_inv, expected_inv, rtol=1e-12, atol=1e-12)

    actual_h = rounding_activation(actual_inv, name)
    torch.testing.assert_close(actual_h, residual, rtol=1e-12, atol=1e-12)

    if name == "rectified":
        assert torch.isfinite(actual_inv).all()
        assert actual_inv[0].item() == pytest.approx(math.log(0.1 / 1.1), abs=1e-12)
        assert actual_inv[-1].item() == pytest.approx(math.log(1.1 / 0.1), abs=1e-12)
    else:
        assert actual_inv[0].item() == -float("inf")
        assert actual_inv[-1].item() == float("inf")
        assert actual_h[0].item() == 0.0
        assert actual_h[-1].item() == 1.0


def test_activation_forward_known_points_and_fp64():
    x = torch.tensor([-100.0, -1.0, 0.0, 1.0, 100.0], dtype=torch.float64)
    rectified = rounding_activation(x, "rectified")
    plain = rounding_activation(x, "sigmoid")
    assert rectified.dtype == torch.float64
    assert plain.dtype == torch.float64
    torch.testing.assert_close(rectified, _oracle_h(x, "rectified"), rtol=0, atol=0)
    torch.testing.assert_close(plain, _oracle_h(x, "sigmoid"), rtol=0, atol=0)
    assert rectified[0].item() == 0.0
    assert rectified[-1].item() == 1.0
    assert rectified[2].item() == 0.5
    assert plain[2].item() == 0.5
    assert torch.isfinite(rectified).all()
    assert torch.isfinite(plain).all()


def test_activation_and_inverse_validation():
    with pytest.raises(TypeError):
        rounding_activation([0.0], "rectified")
    with pytest.raises(ValueError):
        rounding_activation(torch.ones(2, dtype=torch.int64), "rectified")
    with pytest.raises(ValueError):
        rounding_activation(torch.zeros(2), "unknown")
    with pytest.raises(ValueError):
        rounding_inverse(torch.tensor([-0.1]), "rectified")
    with pytest.raises(ValueError):
        rounding_inverse(torch.tensor([1.1]), "sigmoid")
    with pytest.raises(ValueError):
        rounding_inverse(torch.tensor([float("nan")]), "rectified")
    with pytest.raises(TypeError):
        rounding_inverse(0.5, "rectified")


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------


def test_build_grid_mixed_tail_and_g_idx():
    weight = torch.tensor(
        [
            [-1.5, 1.5, 0.0, 3.0, 0.0, -3.0, 10.0, 20.0],
            [0.0, 0.0, 0.0, -3.0, -3.0, -3.0, 0.25, 0.25],
        ],
        dtype=torch.float32,
    )
    grid = build_grid(weight, bits=2, group_size=3)
    exp_scale, exp_zero, exp_maxq, exp_g_idx = _oracle_grid(weight, 2, 3)

    assert grid.maxq == exp_maxq == 3
    assert grid.scale.dtype is torch.float32
    assert grid.zero.dtype is torch.float32
    assert grid.g_idx.dtype is torch.int32
    torch.testing.assert_close(grid.scale, exp_scale, rtol=0, atol=0)
    torch.testing.assert_close(grid.zero, exp_zero, rtol=0, atol=0)
    assert torch.equal(grid.g_idx, exp_g_idx)
    assert grid.g_idx.tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    # Tail group uses only the real two elements [10, 20], anchored at 0.
    assert grid.scale[0, 2].item() == pytest.approx(20.0 / 3.0)
    assert grid.zero[0, 2].item() == 0.0
    assert grid.scale[1, 2].item() == pytest.approx(0.25 / 3.0)
    assert grid.zero[1, 2].item() == 0.0


def test_build_grid_round_even_zero_points():
    # scale == 1 for each span-3 group; the unclamped ratio is 1.5, 2.5, 0.5.
    weight = torch.tensor([[-1.5, 1.5, -2.5, 0.5, -0.5, 2.5]], dtype=torch.float32)
    grid = build_grid(weight, bits=2, group_size=2)
    torch.testing.assert_close(grid.scale, torch.ones_like(grid.scale), rtol=0, atol=0)
    assert grid.zero.tolist() == [[2.0, 2.0, 0.0]]


def test_build_grid_constant_groups_reconstruct():
    weight = torch.tensor([[0.0, 0.0, 2.5, 2.5, -4.0, -4.0]], dtype=torch.float32)
    grid = build_grid(weight, bits=4, group_size=2)
    exp_scale, exp_zero, _, _ = _oracle_grid(weight, 4, 2)
    torch.testing.assert_close(grid.scale, exp_scale, rtol=0, atol=0)
    torch.testing.assert_close(grid.zero, exp_zero, rtol=0, atol=0)
    assert grid.zero.tolist() == [[0.0, 0.0, 15.0]]

    scale_exp, zero_exp = _oracle_expand(grid, dtype=torch.float64)
    # Zero-span groups use exact endpoint codes: 0 for all-zero and negative
    # constants, maxq for positive constants.
    codes = torch.tensor([[0.0, 0.0, 15.0, 15.0, 0.0, 0.0]], dtype=torch.float64)
    recon = (scale_exp * (codes - zero_exp)).to(torch.float32)
    torch.testing.assert_close(recon, weight, rtol=0, atol=1e-6)
    assert torch.equal(recon, weight)

    state = initialize_state(weight, grid)
    result = finalize(weight, grid, state, scale_dtype=torch.float32)
    assert torch.equal(result.dequantized, weight)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_build_grid_one_sided_repro_does_not_collapse(sign):
    w = torch.tensor([[10.0, 20.0]], dtype=torch.float32) * sign
    grid = build_grid(w, bits=2, group_size=2)
    assert grid.scale.item() == pytest.approx(20.0 / 3.0)
    assert grid.zero.item() == (0.0 if sign > 0 else 3.0)

    state = initialize_state(w, grid)
    result = finalize(w, grid, state, use_scale_factor=False, scale_dtype=torch.float32)
    assert result.codes[0, 0].item() != result.codes[0, 1].item()
    mse = (result.dequantized - w).pow(2).mean().item()
    assert mse < 6.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("group_size", [2, 3, 4])
def test_build_grid_one_sided_non_constant_groups(sign, bits, group_size):
    w = torch.tensor([[10.0, 13.0, 17.0, 20.0, 25.0]], dtype=torch.float32) * sign
    grid = build_grid(w, bits=bits, group_size=group_size)
    exp_scale, exp_zero, _, _ = _oracle_grid(w, bits, group_size)
    torch.testing.assert_close(grid.scale, exp_scale, rtol=0, atol=0)
    torch.testing.assert_close(grid.zero, exp_zero, rtol=0, atol=0)

    scale_exp, zero_exp = _oracle_expand(grid, dtype=torch.float64)
    lo_rep = -zero_exp * scale_exp
    hi_rep = (float(grid.maxq) - zero_exp) * scale_exp
    w64 = w.to(torch.float64)
    assert bool(((w64 >= lo_rep - 1e-4) & (w64 <= hi_rep + 1e-4)).all())

    state = initialize_state(w, grid)
    result = finalize(w, grid, state, use_scale_factor=False, scale_dtype=torch.float32)
    max_err = (result.dequantized.to(torch.float64) - w64).abs()
    assert bool((max_err <= 0.5 * scale_exp + 1e-4).all())


def test_build_grid_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        build_grid(torch.ones(2, 4), bits=1, group_size=2)
    with pytest.raises(ValueError):
        build_grid(torch.ones(2, 4), bits=9, group_size=2)
    with pytest.raises(ValueError):
        build_grid(torch.ones(2, 4), bits=4, group_size=0)
    with pytest.raises(ValueError):
        build_grid(torch.ones(2, 4), bits=4, group_size=2, scale_floor=0.0)
    with pytest.raises(ValueError):
        build_grid(torch.ones(2, 4), bits=4, group_size=2, scale_floor=float("nan"))
    with pytest.raises(ValueError):
        build_grid(torch.full((2, 4), float("inf")), bits=4, group_size=2)
    with pytest.raises(ValueError):
        build_grid(torch.ones(2, 4, dtype=torch.int64), bits=4, group_size=2)
    with pytest.raises(TypeError):
        build_grid([0.0], bits=4, group_size=2)


# ---------------------------------------------------------------------------
# Initialization, soft dequantization and gradients
# ---------------------------------------------------------------------------


def _manual_grid(scale, zero, maxq, g_idx):
    return TesseraQGrid(
        scale=torch.tensor(scale, dtype=torch.float32),
        zero=torch.tensor(zero, dtype=torch.float32),
        maxq=maxq,
        g_idx=torch.tensor(g_idx, dtype=torch.int32),
    )


def test_initialize_state_matches_fp64_fractional_oracle():
    weight = torch.tensor([[1.25, -2.5, 0.0, 3.0]], dtype=torch.float64)
    grid = _manual_grid(
        scale=[[1.0, 1.0]],
        zero=[[0.0, 0.0]],
        maxq=7,
        g_idx=[0, 0, 1, 1],
    )
    state = initialize_state(weight, grid)
    expected = _oracle_state(weight, grid)
    torch.testing.assert_close(state.nu, expected.nu, rtol=1e-6, atol=1e-6)
    assert torch.equal(state.v, torch.zeros_like(grid.scale))
    assert not bool(state.hard_mask.any())
    assert not bool(state.hard_code.any())
    assert state.nu.dtype is torch.float32
    assert state.v.dtype is torch.float32
    assert state.hard_mask.dtype is torch.bool
    assert state.hard_code.dtype is torch.int32


def test_soft_dequant_reconstructs_weight_including_tail():
    weight = torch.tensor(
        [
            [1.2, 2.3, 2.4, 1.7, 4.1],
            [1.1, 2.2, 2.4, 2.8, 5.9],
        ],
        dtype=torch.float32,
    )
    # Groups are [0, 1], [2, 3] and the one-column tail [4].  Codes stay
    # inside [0, 7] so no clamp changes the reconstruction.
    grid = _manual_grid(
        scale=[[1.0, 1.5, 2.0], [1.0, 1.2, 2.0]],
        zero=[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        maxq=7,
        g_idx=[0, 0, 1, 1, 2],
    )
    state = initialize_state(weight, grid)
    actual = soft_dequant(weight, grid, state)
    torch.testing.assert_close(actual, weight, rtol=1e-5, atol=1e-6)
    disabled = soft_dequant(weight, grid, state, use_scale_factor=False)
    torch.testing.assert_close(disabled, weight, rtol=1e-5, atol=1e-6)


def test_soft_dequant_gradient_masking_and_v_gradient():
    grid = _manual_grid(
        scale=[[1.0, 1.5], [1.0, 1.25]],
        zero=[[1.0, 0.0], [0.0, 1.0]],
        maxq=5,
        g_idx=[0, 0, 1, 1],
    )
    weight = torch.tensor(
        [[0.2, 1.3, 2.4, 0.7], [1.1, 2.2, 0.4, 1.8]],
        dtype=torch.float32,
    )
    base = _oracle_state(weight, grid)
    hard_mask = torch.zeros_like(base.hard_mask)
    hard_mask[0, 0] = True
    hard_code = torch.zeros_like(base.hard_code)
    hard_code[0, 0] = 1

    nu = base.nu.clone().requires_grad_(True)
    v = base.v.clone().requires_grad_(True)
    state = TesseraQState(nu=nu, v=v, hard_mask=hard_mask, hard_code=hard_code)
    actual = soft_dequant(weight, grid, state)
    actual.sum().backward()

    # Independent FP64 autograd oracle on the same state.
    scale64, zero64 = _oracle_expand(grid)
    w64 = weight.to(torch.float64)
    nu64 = base.nu.to(torch.float64).clone().requires_grad_(True)
    v64 = base.v.to(torch.float64).clone().requires_grad_(True)
    soft_alpha = _oracle_h(nu64, "rectified")
    alpha = torch.where(hard_mask, hard_code.to(torch.float64), soft_alpha)
    factor = 2.0 * _oracle_h(v64, "rectified")
    factor_exp = factor.index_select(1, grid.g_idx.to(torch.int64))
    code = torch.clamp(torch.floor(w64 / scale64) + alpha + zero64, min=0.0, max=float(grid.maxq))
    expected = scale64 * factor_exp * (code - zero64)
    torch.testing.assert_close(actual, expected.to(torch.float32), rtol=1e-5, atol=1e-6)
    expected.sum().backward()

    assert nu.grad is not None and v.grad is not None
    assert nu.grad[0, 0].item() == 0.0
    assert (nu.grad.abs() > 0).sum().item() == nu.numel() - 1
    torch.testing.assert_close(nu.grad, nu64.grad.to(torch.float32), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(v.grad, v64.grad.to(torch.float32), rtol=1e-4, atol=1e-5)
    assert bool((v.grad.abs() > 0).all())

    # Disabling the scale factor removes the dependence on v entirely.
    nu2 = base.nu.clone().requires_grad_(True)
    v2 = base.v.clone().requires_grad_(True)
    state2 = TesseraQState(nu=nu2, v=v2, hard_mask=hard_mask, hard_code=hard_code)
    actual2 = soft_dequant(weight, grid, state2, use_scale_factor=False)
    actual2.sum().backward()
    assert v2.grad is None
    assert nu2.grad is not None
    assert nu2.grad[0, 0].item() == 0.0
    assert (nu2.grad.abs() > 0).sum().item() == nu2.numel() - 1


# ---------------------------------------------------------------------------
# Hardening scores and selection
# ---------------------------------------------------------------------------


def _state_from_nu(nu, hard_mask=None, hard_code=None):
    nu_t = torch.tensor(nu, dtype=torch.float32)
    v = torch.zeros((nu_t.shape[0], 1), dtype=torch.float32)
    if hard_mask is None:
        hard_mask = torch.zeros_like(nu_t, dtype=torch.bool)
    if hard_code is None:
        hard_code = torch.zeros_like(nu_t, dtype=torch.int32)
    return TesseraQState(nu=nu_t, v=v, hard_mask=hard_mask, hard_code=hard_code)


def test_hardening_scores_oracle_and_hard_constant():
    state = _state_from_alphas([[0.49, 0.30, 0.81, 0.02]])
    state.hard_mask[0, 1] = True
    actual = hardening_scores(state)
    alpha = _oracle_h(state.nu.to(torch.float64), "rectified")
    expected = torch.abs(alpha - 0.5)
    expected = torch.where(
        state.hard_mask,
        torch.full_like(expected, 0.5),
        expected,
    )
    torch.testing.assert_close(actual, expected.to(torch.float32), rtol=1e-6, atol=1e-6)
    assert actual[0, 1].item() == 0.5


def test_select_hardening_high_and_low_directions():
    state = _state_from_alphas([[0.49, 0.30, 0.81, 0.02]])
    high = select_hardening(state, 0.5, direction="high_score")
    low = select_hardening(state, 0.5, direction="low_score")

    assert high.hard_mask.tolist() == [[False, False, True, True]]
    assert high.hard_code.tolist() == [[0, 0, 1, 0]]
    assert low.hard_mask.tolist() == [[True, True, False, False]]
    assert low.hard_code.tolist() == [[0, 0, 0, 0]]
    # Input state is never mutated.
    assert not bool(state.hard_mask.any())
    assert torch.equal(high.nu, state.nu)
    assert torch.equal(high.v, state.v)


def test_select_hardening_ties_and_all_equal():
    # Scores are [0.5, 0.25, 0.25, 0.0]; the median threshold is 0.25.
    nu = math.log(0.1 / 1.1)
    quarter = math.log(0.35 / 0.85)
    state = _state_from_nu([[nu, quarter, quarter, 0.0]])
    scores = hardening_scores(state).tolist()
    assert scores[0][0] == pytest.approx(0.5)
    assert scores[0][1] == pytest.approx(0.25)
    assert scores[0][2] == pytest.approx(0.25)
    assert scores[0][3] == pytest.approx(0.0)

    high = select_hardening(state, 0.5, direction="high_score")
    assert high.hard_mask.tolist() == [[True, False, False, False]]
    assert high.hard_code.tolist() == [[0, 0, 0, 0]]
    low = select_hardening(state, 0.5, direction="low_score")
    assert low.hard_mask.tolist() == [[False, False, False, True]]
    assert low.hard_code.tolist() == [[0, 0, 0, 0]]

    zeros = _state_from_nu([[0.0, 0.0, 0.0]])
    for direction in ("high_score", "low_score"):
        result = select_hardening(zeros, 0.5, direction=direction)
        assert not bool(result.hard_mask.any())

    equal = _state_from_nu([[quarter, quarter, quarter]])
    for direction in ("high_score", "low_score"):
        result = select_hardening(equal, 0.5, direction=direction)
        assert not bool(result.hard_mask.any())


def test_select_hardening_preserves_existing_hard_codes():
    state = _state_from_alphas([[0.49, 0.30, 0.81, 0.02]])
    state.hard_mask[0, 0] = True
    state.hard_code[0, 0] = 1
    result = select_hardening(state, 0.2, direction="high_score")
    assert result.hard_mask.tolist() == [[True, False, True, True]]
    # Index 0 would be code 0 from its negative nu, but the stored code wins.
    assert result.hard_code.tolist() == [[1, 0, 1, 0]]


def test_select_hardening_exact_zero_nu_uses_code_zero():
    state = _state_from_nu([[-1.0, 0.0, 1.0]])
    result = select_hardening(state, 0.5, direction="low_score")
    assert result.hard_mask.tolist() == [[False, True, False]]
    assert result.hard_code.tolist() == [[0, 0, 0]]


def test_select_hardening_is_deterministic_and_validated():
    state = _state_from_alphas([[0.49, 0.30, 0.81, 0.02]])
    first = select_hardening(state, 0.5, direction="high_score")
    second = select_hardening(state, 0.5, direction="high_score")
    assert torch.equal(first.hard_mask, second.hard_mask)
    assert torch.equal(first.hard_code, second.hard_code)

    with pytest.raises(ValueError):
        select_hardening(state, 1.1)
    with pytest.raises(ValueError):
        select_hardening(state, -0.1)
    with pytest.raises(ValueError):
        select_hardening(state, 1.0, direction="sideways")
    with pytest.raises(TypeError):
        select_hardening(state, True)


# ---------------------------------------------------------------------------
# Scale folding
# ---------------------------------------------------------------------------


def test_fold_scale_matches_fp64_oracle_and_disables_factor():
    scale = torch.tensor([[1.0, 0.5, 3.0], [2.0, 0.25, 6.0]], dtype=torch.float32)
    v = torch.tensor([[0.0, 0.0, 0.0], [100.0, 100.0, 100.0]], dtype=torch.float32)
    expected = _oracle_fold(scale, v, "rectified", True, torch.float16)
    actual = fold_scale(scale, v, activation="rectified", use_scale_factor=True)
    assert actual.dtype is torch.float16
    assert torch.equal(actual, expected)

    expected_disabled = _oracle_fold(scale, v, "rectified", False, torch.float16)
    actual_disabled = fold_scale(
        scale,
        torch.full_like(scale, 100.0),
        activation="rectified",
        use_scale_factor=False,
    )
    assert torch.equal(actual_disabled, expected_disabled)
    assert torch.equal(actual_disabled, scale.to(torch.float16))


def test_fold_scale_accepts_fp16_subnormal_and_other_dtypes():
    subnormal = torch.tensor([[2.0**-24]], dtype=torch.float32)
    stored = fold_scale(subnormal, torch.zeros_like(subnormal))
    assert stored.dtype is torch.float16
    assert stored.item() == 2.0**-24
    assert stored.item() > 0.0

    scale = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    v = torch.zeros_like(scale)
    f32 = fold_scale(scale, v, dtype=torch.float32)
    assert f32.dtype is torch.float32
    torch.testing.assert_close(f32, scale, rtol=0, atol=0)


def test_fold_scale_rejects_overflow_underflow_and_invalid_values():
    zero_v = torch.zeros((1, 1), dtype=torch.float32)
    with pytest.raises(ValueError):
        fold_scale(torch.tensor([[65536.0]]), zero_v)
    with pytest.raises(ValueError):
        fold_scale(torch.tensor([[40000.0]]), torch.full_like(zero_v, 100.0))
    with pytest.raises(ValueError):
        fold_scale(torch.tensor([[2.0**-25]]), zero_v)
    with pytest.raises(ValueError):
        fold_scale(torch.tensor([[1.0]]), torch.full_like(zero_v, -100.0))
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            fold_scale(torch.tensor([[bad]]), zero_v)
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            fold_scale(torch.ones((1, 1)), torch.tensor([[bad]]))
    with pytest.raises(ValueError):
        fold_scale(torch.ones((1, 2)), zero_v)
    with pytest.raises(TypeError):
        fold_scale(torch.ones((1, 1)), zero_v, use_scale_factor=1)
    with pytest.raises(ValueError):
        fold_scale(torch.ones((1, 1), dtype=torch.int64), zero_v)
    with pytest.raises(ValueError):
        fold_scale(torch.ones(1, 1), zero_v, dtype=torch.int32)
    with pytest.raises(TypeError):
        fold_scale([1.0], zero_v)


# ---------------------------------------------------------------------------
# Final integer code export
# ---------------------------------------------------------------------------


def test_finalize_exact_codes_no_reencode_and_folded_scale():
    grid = _manual_grid(
        scale=[[1.0, 1.0]],
        zero=[[0.0, 0.0]],
        maxq=5,
        g_idx=[0, 0, 1, 1],
    )
    weight = torch.tensor([[1.5, 2.0, -0.5, 5.5]], dtype=torch.float64)
    state = _oracle_state(weight, grid)
    # v=100 makes 2*h(v) exactly 2 so the folded scale differs from grid scale.
    state.v.fill_(100.0)

    result = finalize(
        weight,
        grid,
        state,
        activation="rectified",
        use_scale_factor=True,
        loss_before=1.25,
        loss_after=0.75,
    )
    expected_codes = _oracle_codes(weight, grid, state)
    assert expected_codes.tolist() == [[1, 2, 0, 5]]
    assert result.codes.tolist() == [[1, 2, 0, 5]]
    assert torch.equal(result.codes, expected_codes)
    assert result.codes.dtype is torch.int32

    assert result.scales.dtype is torch.float16
    assert torch.equal(result.scales, torch.tensor([[2.0, 2.0]], dtype=torch.float16))
    assert result.zeros.tolist() == [[0, 0]]
    assert result.zeros.dtype is torch.int32
    assert result.g_idx.tolist() == [0, 0, 1, 1]
    assert result.g_idx.dtype is torch.int32
    expected_dequant = torch.tensor([[2.0, 4.0, 0.0, 10.0]], dtype=torch.float32)
    assert torch.equal(result.dequantized, expected_dequant)
    assert result.dequantized.dtype is torch.float32
    assert result.loss_before == 1.25
    assert result.loss_after == 0.75

    # Recomputing codes from the folded scale would give 0 and 2 here.
    folded_codes = torch.floor(weight / 2.0).to(torch.int32)
    assert folded_codes[0, 0].item() != result.codes[0, 0].item()
    assert folded_codes[0, 3].item() != result.codes[0, 3].item()


def test_finalize_respects_existing_hard_mask_and_code():
    grid = _manual_grid(
        scale=[[1.0, 1.0]],
        zero=[[0.0, 0.0]],
        maxq=5,
        g_idx=[0, 0, 1, 1],
    )
    weight = torch.tensor([[1.2, 2.7, 0.4, 3.1]], dtype=torch.float64)
    state = _oracle_state(weight, grid)
    state.hard_mask[0, 0] = True
    state.hard_code[0, 0] = 0  # sign(nu) would be 1
    state.hard_mask[0, 2] = True
    state.hard_code[0, 2] = 1  # sign(nu) would be 0

    result = finalize(weight, grid, state)
    assert result.codes.tolist() == [[1, 3, 1, 3]]
    assert torch.equal(result.codes, _oracle_codes(weight, grid, state))
    assert result.dequantized.tolist() == [[1.0, 3.0, 1.0, 3.0]]
    # finalize must not mutate the state passed in.
    assert state.hard_mask[0, 0].item() is True
    assert state.hard_code[0, 0].item() == 0


def test_finalize_tail_groups_and_dequantized_match_oracle():
    weight = torch.tensor(
        [
            [-3.2, 1.7, -0.4, 2.8, 4.5],
            [0.0, 0.0, 1.25, -2.75, 0.5],
        ],
        dtype=torch.float64,
    )
    grid = build_grid(weight, bits=4, group_size=2)
    exp_scale, exp_zero, exp_maxq, exp_g_idx = _oracle_grid(weight, 4, 2)
    assert grid.maxq == exp_maxq
    torch.testing.assert_close(grid.scale, exp_scale, rtol=0, atol=0)
    torch.testing.assert_close(grid.zero, exp_zero, rtol=0, atol=0)
    assert torch.equal(grid.g_idx, exp_g_idx)

    state = initialize_state(weight, grid)
    expected_state = _oracle_state(weight, grid)
    torch.testing.assert_close(state.nu, expected_state.nu, rtol=1e-6, atol=1e-6)

    result = finalize(weight, grid, state)
    exp_codes = _oracle_codes(weight, grid, expected_state)
    assert torch.equal(result.codes, exp_codes)
    exp_scales = _oracle_fold(grid.scale, expected_state.v, "rectified", True, torch.float16)
    assert torch.equal(result.scales, exp_scales)
    exp_zeros = torch.round(grid.zero).to(torch.int32)
    assert torch.equal(result.zeros, exp_zeros)
    idx = exp_g_idx.to(torch.int64)
    exp_folded = exp_scales.index_select(1, idx).to(torch.float32)
    exp_zero_exp = exp_zeros.index_select(1, idx).to(torch.float32)
    exp_dequant = exp_folded * (exp_codes.to(torch.float32) - exp_zero_exp)
    assert torch.equal(result.dequantized, exp_dequant)


def test_finalize_rejects_folded_scale_overflow_and_underflow():
    weight = torch.ones((1, 2), dtype=torch.float32)
    state = _state_from_nu([[0.0, 0.0]])
    tiny_grid = _manual_grid(
        scale=[[2.0**-25]],
        zero=[[0.0]],
        maxq=5,
        g_idx=[0, 0],
    )
    with pytest.raises(ValueError):
        finalize(weight, tiny_grid, state)
    # Same grid is representable in FP32, proving the rejection is dtype-specific.
    result = finalize(weight, tiny_grid, state, scale_dtype=torch.float32)
    assert result.scales.dtype is torch.float32

    huge_grid = _manual_grid(
        scale=[[65536.0]],
        zero=[[0.0]],
        maxq=5,
        g_idx=[0, 0],
    )
    with pytest.raises(ValueError):
        finalize(weight, huge_grid, state)


def test_finalize_and_state_validation():
    grid = _manual_grid(
        scale=[[1.0]],
        zero=[[0.0]],
        maxq=3,
        g_idx=[0],
    )
    weight = torch.tensor([[0.5]], dtype=torch.float32)
    state = _oracle_state(weight, grid)

    with pytest.raises(ValueError):
        finalize(weight, grid, state, scale_dtype=torch.int32)
    with pytest.raises(ValueError):
        finalize(weight, grid, state, loss_before=float("nan"))
    with pytest.raises(TypeError):
        finalize(weight, grid, state, use_scale_factor=1)
    with pytest.raises(ValueError):
        finalize(weight, _manual_grid([[1.0]], [[4.0]], 3, [0]), state)
    bad_state = _state_from_nu([[0.0]])
    bad_state.hard_code[0, 0] = 2
    with pytest.raises(ValueError):
        finalize(weight, grid, bad_state)
    bad_grid = _manual_grid(scale=[[1.0]], zero=[[0.5]], maxq=3, g_idx=[0])
    with pytest.raises(ValueError):
        finalize(weight, bad_grid, state)

    # Manual grids may carry integer g_idx of another width; results are int32.
    loose_grid = TesseraQGrid(
        scale=torch.tensor([[1.0]], dtype=torch.float64),
        zero=torch.tensor([[0.0]], dtype=torch.float64),
        maxq=3,
        g_idx=torch.tensor([0], dtype=torch.int64),
    )
    result = finalize(weight, loose_grid, state)
    assert result.g_idx.dtype is torch.int32
    assert result.g_idx.tolist() == [0]

    with pytest.raises(TypeError):
        soft_dequant(weight, grid, state, use_scale_factor=1)
    bad_shape = _state_from_nu([[0.0, 0.0]])
    with pytest.raises(ValueError):
        soft_dequant(weight, grid, bad_shape)
