# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


import itertools

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import cdquant as cdquant_mod
from gptqmodel.quantization.cdquant import (
    CDQUANT_GAMMA_GRID,
    CDQuant,
    _owc_cd_score,
    cdquant_gradient,
    optimize_cdquant_codes,
    solve_cdquant_weight,
)
from gptqmodel.quantization.cdquant_codec import (
    cdquant_group_count,
    pack_cdquant_codes,
)
from gptqmodel.quantization.config import CDQuantConfig, Fallback


class _CudaScalarReadRecorder(TorchDispatchMode):
    def __init__(self):
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (
            func == torch.ops.aten._local_scalar_dense.default
            and args[0].is_cuda
        ):
            self.reads += 1
        return func(*args, **(kwargs or {}))


def _independent_bcd_oracle(
    weight,
    hessian,
    scales,
    offsets,
    codes,
    *,
    bits,
    group_size,
    damping,
    damping_space,
    block_size,
    partitions,
):
    """Scalar FP64 BCD reference with the documented first-win tie order."""

    rows, columns = weight.shape
    effective_group = columns if group_size <= 0 else min(group_size, columns)
    group_of_column = torch.arange(columns) // effective_group
    w = weight.double()
    h = hessian.double()
    a = scales.double()[:, group_of_column]
    b = offsets.double()[:, group_of_column]
    q = codes.double().clone()
    lam = (
        float(damping) * float(torch.diagonal(h).mean())
        if damping
        else 0.0
    )
    if damping_space == "weight":
        objective_matrix = h + lam * torch.eye(columns, dtype=torch.float64)
    else:
        objective_matrix = h

    def row_loss(row, row_codes):
        residual = a[row] * row_codes + b[row] - w[row]
        loss = (residual * (residual @ objective_matrix)).sum()
        if damping_space == "code":
            loss = loss + lam * row_codes.square().sum()
        return loss

    for permutation in partitions:
        blocks = sorted(
            tuple(sorted(permutation[start : start + block_size]))
            for start in range(0, columns, block_size)
        )
        next_q = q.clone()
        for row in range(rows):
            old_loss = float(row_loss(row, q[row]).item())
            best_delta = None
            best_block = None
            for block in blocks:
                for values in itertools.product(
                    range(1 << bits), repeat=len(block)
                ):
                    trial = q[row].clone()
                    trial[list(block)] = torch.tensor(values, dtype=torch.float64)
                    delta = float(row_loss(row, trial).item()) - old_loss
                    if best_delta is None or delta < best_delta:
                        best_delta = delta
                        best_block = trial
            if best_delta is not None and best_delta < 0:
                next_q[row] = best_block
        q = next_q
    return q.long()


def _independent_decode(result):
    """Decode packed codes from raw bytes in FP64, without production helpers."""

    packed = result.codes
    rows, nbytes = packed.shape
    columns = result.in_features
    bits = result.bits
    effective_group = result.group_size if result.group_size > 0 else columns
    scales = result.scales.double()
    offsets = result.offsets.double()
    out = torch.empty((rows, columns), dtype=torch.float64)
    byte_view = packed.to(torch.int64)
    for row in range(rows):
        for col in range(columns):
            bit_start = col * bits
            byte_index = bit_start // 8
            shift = bit_start % 8
            value = int(byte_view[row, byte_index]) >> shift
            bits_left = bits - (8 - shift)
            if bits_left > 0:
                value |= int(byte_view[row, byte_index + 1]) << (8 - shift)
            code = value & ((1 << bits) - 1)
            group = col // effective_group
            out[row, col] = scales[row, group] * code + offsets[row, group]
    return out


def _reference_cd_solve_row(weight, hessian, scales, offsets, codes, bits, group_size, damping, steps):
    """Scalar FP64 reference for one output row (independent of solver)."""

    columns = weight.shape[0]
    group_size = columns if group_size <= 0 else group_size
    groups = cdquant_group_count(columns, group_size)
    scale = torch.empty(columns, dtype=torch.float64)
    offset = torch.empty(columns, dtype=torch.float64)
    for group in range(groups):
        start = group * group_size
        stop = min(columns, start + group_size)
        scale[start:stop] = scales[group]
        offset[start:stop] = offsets[group]
    lam = damping * torch.diagonal(hessian).mean()
    a_mat = hessian.double() + lam * torch.eye(columns, dtype=torch.float64)
    q = codes.double().clone()
    for _ in range(columns if steps is None else steps):
        e = scale * q + offset - weight.double()
        g = 2 * scale * (a_mat @ e)
        diag = scale.square() * torch.diagonal(a_mat)
        best_change = None
        best_col = None
        best_r = None
        for col in range(columns):
            if diag[col] <= 0:
                continue
            for r in range(1 << bits):
                delta = float(r - q[col])
                change = delta * delta * float(diag[col]) + delta * float(g[col])
                if best_change is None or change < best_change:
                    best_change, best_col, best_r = change, col, r
        if best_change is None or best_change >= 0:
            break
        q[best_col] = best_r
    return q


def test_gamma_grid_definition():
    assert len(CDQUANT_GAMMA_GRID) == 50
    assert CDQUANT_GAMMA_GRID[0] == pytest.approx(0.02)
    assert CDQUANT_GAMMA_GRID[-1] == pytest.approx(1.0)
    assert CDQUANT_GAMMA_GRID[24] == pytest.approx(0.5)


def test_sign_and_offset_fixture_gradient_is_zero():
    weight = torch.tensor([[2.0]], dtype=torch.float64)
    hessian = torch.tensor([[1.0]], dtype=torch.float64)
    codes = torch.tensor([[0]], dtype=torch.int64)
    scales = torch.tensor([[2.0]], dtype=torch.float64)
    offsets = torch.tensor([[2.0]], dtype=torch.float64)

    loss, gradient, curvature = cdquant_gradient(
        weight,
        hessian,
        codes,
        scales,
        offsets,
        group_size=-1,
        damping=0.0,
    )
    assert loss.item() == pytest.approx(0.0, abs=1e-12)
    assert torch.equal(gradient, torch.zeros_like(gradient))
    assert curvature.item() == pytest.approx(4.0)


def test_algorithm3_owc_cd_update_sign_fixture():
    hessian = torch.tensor([[1.0]], dtype=torch.float64)

    e_old = torch.tensor([1.0], dtype=torch.float64)

    e_new = torch.tensor([0.0], dtype=torch.float64)

    # u = 2 H e_old = 2; h = e_new - e_old = -1.
    score = _owc_cd_score(hessian, 2.0 * (hessian @ e_old), e_new - e_old)
    assert score.item() == pytest.approx(-1.0)
    # The paper's printed minus sign would give +3; reject that variant.
    wrong = _owc_cd_score(hessian, -2.0 * (hessian @ e_old), e_new - e_old)
    assert wrong.item() == pytest.approx(3.0)


def test_joint_block_update_fixture():
    x = torch.tensor([[1.0, -1.0], [0.0, 0.1]], dtype=torch.float64)

    weight = torch.tensor([[0.6, 0.6]], dtype=torch.float64)

    hessian = x.T @ x
    scales = torch.tensor([[1.0]], dtype=torch.float64)  # one group of size 2
    offsets = torch.tensor([[0.0]], dtype=torch.float64)  # one group of size 2
    codes = torch.tensor([[0, 0]], dtype=torch.int64)

    # Control: [0, 0] is optimal for coordinate descent (no single move helps).
    cd_codes, cd_loss, _ = optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=2,
        damping=0.0,
        cd_steps=2,
        bcd_steps=0,
        work_dtype=torch.float64,
    )
    assert cd_codes.tolist() == [[0, 0]]
    assert cd_loss.item() == pytest.approx(0.0036, abs=1e-12)

    # One block covers both columns; the joint move to [1, 1] wins.
    bcd_codes, bcd_loss, stats = optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=2,
        damping=0.0,
        cd_steps=0,
        bcd_steps=1,
        block_size=2,
        seed=7,
        work_dtype=torch.float64,
    )
    assert bcd_codes.tolist() == [[1, 1]]
    assert bcd_loss.item() == pytest.approx(0.0016, abs=1e-12)
    assert stats["bcd_updates"] == 1


def test_owc_minmax_matches_gamma_one():
    weight = torch.tensor([[1.0, -2.0, 0.5, 3.0]], dtype=torch.double)
    hessian = torch.eye(4, dtype=torch.double)
    result = solve_cdquant_weight(
        weight,
        hessian,
        bits=2,
        group_size=4,
        gamma_grid=(1.0,),
        damping=0.0,
        owc_cd=False,
        cd_steps=0,
        bcd_steps=0,
        scale_dtype=torch.float64,
        work_dtype=torch.float64,
    )
    decoded = _independent_decode(result)
    # MinMax affine RTN at gamma=1.
    scale = (weight.max() - weight.min()) / 3.0
    offset = weight.min()
    expected_codes = torch.clamp(torch.round((weight - offset) / scale), 0, 3)
    expected = scale * expected_codes + offset
    assert torch.allclose(decoded, expected.double(), atol=1e-12, rtol=0)
    assert torch.equal(result.codes, pack_cdquant_codes(expected_codes.long(), 2))


def test_constant_group_is_frozen():
    weight = torch.full((2, 6), 5.0, dtype=torch.double)
    hessian = torch.eye(6, dtype=torch.double)
    result = solve_cdquant_weight(
        weight,
        hessian,
        bits=2,
        group_size=3,
        damping=0.0,
        owc_cd=True,
        cd_steps=6,
        bcd_steps=6,
        scale_dtype=torch.float32,
        work_dtype=torch.float64,
    )
    assert result.scales.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert result.offsets.tolist() == [[5.0, 5.0], [5.0, 5.0]]
    assert result.codes.eq(0).all()
    assert result.quantized_weight is None or torch.allclose(
        result.quantized_weight.double(), weight, atol=1e-12, rtol=0
    )


def test_scale_underflow_and_overflow_raise():
    weight = torch.tensor([[0.0, 1e-9]], dtype=torch.double)
    hessian = torch.eye(2, dtype=torch.double)
    with pytest.raises(ValueError, match="scale"):
        solve_cdquant_weight(
            weight,
            hessian,
            bits=2,
            group_size=2,
            scale_dtype=torch.float16,
            work_dtype=torch.float64,
        )
    huge = torch.tensor([[1e5, 1e6]], dtype=torch.double)
    with pytest.raises(ValueError, match="offset|scale|finite"):
        solve_cdquant_weight(
            huge,
            hessian,
            bits=2,
            group_size=2,
            scale_dtype=torch.float16,
            work_dtype=torch.float64,
        )


@pytest.mark.parametrize("scale_rounding", ["stored", "exact"])
@pytest.mark.parametrize("init_mode", ["local", "shared"])
@pytest.mark.parametrize(
    ("span", "gammas", "selected"),
    [
        (1e-6, (0.02, 1.0), 1.0),
        (300_000.0, (0.5, 1.0), 0.5),
    ],
)
def test_cdquant_filters_unstorable_candidates(scale_rounding, init_mode, span, gammas, selected):
    weight = torch.tensor([[0.0, span, 0.0, span]], dtype=torch.float64)
    x = torch.tensor([[1.0, 1.0, -1.0, 2.0], [-1.0, 0.0, 2.0, 0.0]], dtype=torch.float64)
    kwargs = {
        "bits": 2, "group_size": 2, "scale_rounding": scale_rounding, "init_mode": init_mode,
        "work_dtype": torch.float64, "cd_steps": 0, "bcd_steps": 0,
    }
    control = solve_cdquant_weight(weight, x.T @ x, gamma_grid=(selected,), **kwargs)
    for grid in (gammas, gammas[::-1]):
        result = solve_cdquant_weight(weight, x.T @ x, gamma_grid=grid, **kwargs)
        assert torch.equal(result.scales, control.scales)
        assert torch.equal(result.codes, control.codes)


def test_scale_invariance_codes_stay_identical():
    torch.manual_seed(0)
    x = torch.randn(16, 8, dtype=torch.float64)

    weight = torch.randn(3, 8, dtype=torch.float64)

    h = x.T @ x
    base = solve_cdquant_weight(
        weight,
        h,
        bits=2,
        group_size=4,
        damping=0.01,
        cd_steps=8,
        bcd_steps=8,
        seed=7,
        scale_dtype=torch.float32,
        work_dtype=torch.float64,
    )
    scaled = solve_cdquant_weight(
        weight,
        h * 4.0,
        bits=2,
        group_size=4,
        damping=0.01,
        cd_steps=8,
        bcd_steps=8,
        seed=7,
        scale_dtype=torch.float32,
        work_dtype=torch.float64,
    )
    assert torch.equal(base.codes, scaled.codes)
    assert torch.allclose(base.scales, scaled.scales)
    assert torch.allclose(base.offsets, scaled.offsets)

    tiny = solve_cdquant_weight(
        weight, h * 2.0**-60, bits=2, group_size=4, damping=0.01,
        cd_steps=8, bcd_steps=8, seed=7, scale_dtype=torch.float32, work_dtype=torch.float64,
    )
    assert tiny.stats["no_signal"] is False
    assert torch.equal(tiny.codes, base.codes)
    assert torch.equal(tiny.scales, base.scales)


def test_fixed_grid_cd_and_bcd_do_not_increase_objective():
    torch.manual_seed(3)
    x = torch.randn(24, 12, dtype=torch.float64)

    weight = torch.randn(4, 12, dtype=torch.float64)

    h = x.T @ x
    result = solve_cdquant_weight(
        weight,
        h,
        bits=2,
        group_size=4,
        damping=0.0,
        owc_cd=False,
        cd_steps=12,
        bcd_steps=12,
        block_size=2,
        seed=7,
        scale_dtype=torch.float32,
        work_dtype=torch.float64,
    )
    assert result.stats["loss_final"] <= result.stats["loss_after_cd"] + 1e-9
    assert result.stats["loss_after_cd"] <= result.stats["loss_after_owc_cd"] + 1e-9
    assert result.stats["loss_after_owc_cd"] <= result.stats["loss_initial"] + 1e-9
    assert result.stats["cd_updates"] > 0
    assert result.stats["bcd_updates"] >= 0


def test_bcd_k1_matches_cd():
    torch.manual_seed(4)
    x = torch.randn(12, 7, dtype=torch.float64)
    weight = torch.randn(3, 7, dtype=torch.float64)
    h = x.T @ x
    scales = torch.full((3, 2), 0.5, dtype=torch.float32)
    offsets = torch.zeros((3, 2), dtype=torch.float32)
    codes = torch.randint(0, 4, (3, 7), dtype=torch.int64)

    cd_codes, cd_loss, cd_stats = optimize_cdquant_codes(
        weight,
        h,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=4,
        damping=0.0,
        cd_steps=7,
        bcd_steps=0,
        work_dtype=torch.float64,
    )
    bcd_codes, bcd_loss, bcd_stats = optimize_cdquant_codes(
        weight,
        h,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=4,
        damping=0.0,
        cd_steps=0,
        bcd_steps=7,
        block_size=1,
        seed=7,
        work_dtype=torch.float64,
    )
    assert torch.equal(cd_codes, bcd_codes)
    assert cd_loss.item() == pytest.approx(bcd_loss.item(), abs=1e-12)
    assert cd_stats["cd_updates"] == bcd_stats["bcd_updates"]


def test_tie_breaks_are_deterministic():
    # Two identical coordinates have the same negative gain; the smaller
    # coordinate must move first.
    hessian = torch.eye(2, dtype=torch.float64)
    weight = torch.tensor([[0.6, 0.6]], dtype=torch.float64)
    scales = torch.tensor([[1.0]], dtype=torch.float64)
    offsets = torch.tensor([[0.0]], dtype=torch.float64)
    codes = torch.tensor([[0, 0]], dtype=torch.int64)

    cd_codes, _, _ = optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=2,
        damping=0.0,
        cd_steps=1,
        bcd_steps=0,
        work_dtype=torch.float64,
    )
    assert cd_codes.tolist() == [[1, 0]]

    # BCD with a single-coordinate block applies the same smallest-coordinate tie rule.
    bcd_codes, _, _ = optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=2,
        damping=0.0,
        cd_steps=0,
        bcd_steps=1,
        block_size=1,
        seed=7,
        work_dtype=torch.float64,
    )
    assert bcd_codes.tolist() == [[1, 0]]

    # For a two-coordinate block, four tuples tie for the best decrease; the
    # lexicographically smallest tuple (1, 1) must win.
    weight2 = torch.tensor([[1.5, 1.5]], dtype=torch.float64)
    bcd_codes2, bcd_loss2, _ = optimize_cdquant_codes(
        weight2,
        hessian,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=2,
        damping=0.0,
        cd_steps=0,
        bcd_steps=1,
        block_size=2,
        seed=7,
        work_dtype=torch.float64,
    )
    assert bcd_codes2.tolist() == [[1, 1]]
    assert bcd_loss2.item() == pytest.approx(0.5, abs=1e-12)


def test_dead_column_and_zero_curvature_keep_code():
    hessian = torch.diag(torch.tensor([0.0, 1.0], dtype=torch.float64))
    weight = torch.tensor([[0.6, 0.6]], dtype=torch.float64)
    scales = torch.tensor([[1.0]], dtype=torch.float64)

    offsets = torch.tensor([[0.0]], dtype=torch.float64)

    codes = torch.tensor([[2, 0]], dtype=torch.int64)
    new_codes, _, stats = optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=2,
        damping=0.0,
        cd_steps=2,
        bcd_steps=0,
        work_dtype=torch.float64,
    )
    assert new_codes[0, 0].item() == 2  # zero-curvature column is frozen
    assert new_codes[0, 1].item() == 1  # live column moves 0 -> 1


def test_odd_width_partial_group_and_scale_invariance():
    torch.manual_seed(5)
    x = torch.randn(10, 7, dtype=torch.float64)
    weight = torch.randn(2, 7, dtype=torch.float64)
    h = x.T @ x
    result = solve_cdquant_weight(
        weight,
        h,
        bits=2,
        group_size=3,  # groups of lengths 3, 3, 1
        damping=0.0,
        cd_steps=7,
        bcd_steps=7,
        block_size=2,
        seed=7,
        scale_dtype=torch.float32,
        work_dtype=torch.float64,
    )
    assert result.scales.shape == (2, 3)
    decoded = _independent_decode(result)
    assert decoded.shape == (2, 7)
    assert torch.isfinite(decoded).all()


def test_analytic_and_explicit_cd_agree():
    torch.manual_seed(6)
    x = torch.randn(8, 5, dtype=torch.float64)
    weight = torch.randn(2, 5, dtype=torch.float64)
    h = x.T @ x
    scales = torch.full((2, 2), 0.7, dtype=torch.float32)
    offsets = torch.zeros((2, 2), dtype=torch.float32)
    codes = torch.randint(0, 4, (2, 5), dtype=torch.int64)
    analytic, analytic_loss, _ = optimize_cdquant_codes(
        weight, h, scales, offsets, codes,
        bits=2, group_size=3, damping=0.0, cd_steps=5, bcd_steps=0,
        analytical=True, work_dtype=torch.float64,
    )
    explicit, explicit_loss, _ = optimize_cdquant_codes(
        weight, h, scales, offsets, codes,
        bits=2, group_size=3, damping=0.0, cd_steps=5, bcd_steps=0,
        analytical=False, work_dtype=torch.float64,
    )
    assert torch.equal(analytic, explicit)
    assert analytic_loss.item() == pytest.approx(explicit_loss.item(), abs=1e-12)


def test_owc_cd_and_cd_reduce_projection_error_on_calibration_data():
    torch.manual_seed(7)
    x = torch.randn(20, 8, dtype=torch.float64)
    weight = torch.randn(3, 8, dtype=torch.float64)
    h = x.T @ x
    result = solve_cdquant_weight(
        weight,
        h,
        bits=2,
        group_size=4,
        damping=0.0,
        owc_cd=True,
        cd_steps=8,
        bcd_steps=8,
        scale_dtype=torch.float32,
        work_dtype=torch.float64,
    )
    decoded = _independent_decode(result)
    final = ((decoded - weight) @ h @ (decoded - weight).T).diagonal().sum().item()
    initial = result.stats["projection_initial"]
    after_owc_cd = result.stats["projection_after_owc_cd"]
    assert final <= after_owc_cd + 1e-9
    assert after_owc_cd <= initial + 1e-9
    assert final < initial


def test_near_zero_signal_is_handled():
    weight = torch.tensor([[0.25, -0.5, 0.1, 0.3]], dtype=torch.float64)
    hessian = torch.eye(4, dtype=torch.float64) * 1e-24
    result = solve_cdquant_weight(
        weight,
        hessian,
        bits=2,
        group_size=4,
        damping=0.0,
        cd_steps=4,
        bcd_steps=4,
        scale_dtype=torch.float32,
        work_dtype=torch.float64,
    )
    assert result.stats["no_signal"] is False
    assert torch.isfinite(result.scales).all()
    assert result.scales.gt(0).all()


def test_empty_or_nonfinite_inputs_raise():
    weight = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    hessian = torch.eye(2, dtype=torch.float32)
    with pytest.raises(ValueError, match="non-finite|finite"):
        solve_cdquant_weight(
            torch.tensor([[float("nan"), 2.0]]),
            hessian,
            bits=2,
            group_size=2,
        )
    with pytest.raises(ValueError, match="non-finite|finite"):
        solve_cdquant_weight(
            weight,
            torch.tensor([[float("inf"), 0.0], [0.0, 1.0]]),
            bits=2,
            group_size=2,
        )


def test_solver_matches_scalar_reference():
    torch.manual_seed(8)
    x = torch.randn(10, 4, dtype=torch.float64)

    weight = torch.randn(1, 4, dtype=torch.float64) * 0.5

    h = x.T @ x
    scales = torch.tensor([[0.25]], dtype=torch.float64)

    offsets = torch.tensor([[-0.1]], dtype=torch.float64)

    codes = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    reference = _reference_cd_solve_row(
        weight[0], h, scales[0], offsets[0], codes[0], 2, 4, 0.0, 4
    )
    solved, loss, _ = optimize_cdquant_codes(
        weight,
        h,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=4,
        damping=0.0,
        cd_steps=4,
        bcd_steps=0,
        work_dtype=torch.float64,
    )
    assert torch.equal(solved[0], reference.long())
    residual = scales[0, 0] * reference + offsets[0, 0] - weight[0]
    oracle = (residual @ h @ residual).item()
    assert loss.item() == pytest.approx(oracle, abs=1e-10)


def test_bcd_weight_damping_regularizes_block_quadratic():
    hessian = torch.diag(torch.tensor([4.0, 0.0], dtype=torch.float64))
    weight = torch.tensor([[0.6, 0.2]], dtype=torch.float64)
    scales = torch.tensor([[1.0]], dtype=torch.float64)
    offsets = torch.tensor([[0.0]], dtype=torch.float64)
    codes = torch.tensor([[0, 0]], dtype=torch.int64)
    # mean(diag(H)) = 2, so damping=0.5 adds lambda=1 to both coordinates.
    # With the regularizer the best tuple is (1, 0); ignoring lambda in the
    # block quadratic would wrongly prefer (1, 1).
    solved, loss, stats = optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=2,
        damping=0.5,
        damping_space="weight",
        cd_steps=0,
        bcd_steps=1,
        block_size=2,
        seed=7,
        work_dtype=torch.float64,
    )
    assert solved.tolist() == [[1, 0]]
    assert stats["bcd_updates"] == 1
    decoded = scales[0, 0] * solved.double() + offsets[0, 0]
    residual = decoded - weight
    expected = (
        (residual @ hessian @ residual.T).item()
        + 1.0 * residual.square().sum().item()
    )
    assert loss.item() == pytest.approx(expected, abs=1e-12)


def test_bcd_partitions_replay_across_seeds():
    torch.manual_seed(4)
    x = torch.randn(12, 7, dtype=torch.float64)
    weight = torch.randn(3, 7, dtype=torch.float64)
    h = x.T @ x
    scales = torch.full((3, 2), 0.5, dtype=torch.float32)
    offsets = torch.zeros((3, 2), dtype=torch.float32)
    codes = torch.randint(0, 4, (3, 7), dtype=torch.int64)
    first_codes, first_loss, first_stats = optimize_cdquant_codes(
        weight, h, scales, offsets, codes,
        bits=2, group_size=4, damping=0.0, cd_steps=7, bcd_steps=5,
        block_size=2, seed=7, record_partitions=True, work_dtype=torch.float64,
    )
    saved = first_stats["partitions"]
    assert len(saved) == 5
    assert all(sorted(part) == list(range(7)) for part in saved)
    replayed_codes, replayed_loss, replayed_stats = optimize_cdquant_codes(
        weight, h, scales, offsets, codes,
        bits=2, group_size=4, damping=0.0, cd_steps=7, bcd_steps=5,
        block_size=2, seed=999, partitions=saved, work_dtype=torch.float64,
    )
    assert torch.equal(first_codes, replayed_codes)
    assert first_loss.item() == pytest.approx(replayed_loss.item(), abs=1e-12)
    assert first_stats["bcd_updates"] == replayed_stats["bcd_updates"]


def test_generalization_fixture_improves_held_out_error():
    rng = np.random.Generator(np.random.PCG64(20261228))
    weight_np = rng.standard_normal((8, 256))
    z_np = rng.standard_normal((640, 256))
    x_np = z_np.copy()
    x_np[:, 0::2] = z_np[:, 0::2]
    x_np[:, 1::2] = 0.9 * z_np[:, 0::2] + 0.1 * z_np[:, 1::2]

    x_cal = torch.tensor(x_np[:512], dtype=torch.float64)
    x_held = torch.tensor(x_np[512:], dtype=torch.float64)
    weight = torch.tensor(weight_np, dtype=torch.float64)
    hessian = x_cal.T @ x_cal

    def held_out_error(result):
        error = (result.quantized_weight.double() - weight) @ x_held.T
        return float((error * error).sum().item())

    def solve(**kwargs):
        return solve_cdquant_weight(
            weight,
            hessian,
            bits=3,
            group_size=128,
            damping=0.0,
            scale_dtype=torch.float32,
            work_dtype=torch.float64,
            seed=7,
            block_size=2,
            **kwargs,
        )

    rtn = solve(gamma_grid=(1.0,), owc_cd=False, cd_steps=0, bcd_steps=0)
    owc = solve(owc_cd=False, cd_steps=0, bcd_steps=0)
    owc_cd = solve(owc_cd=True, cd_steps=0, bcd_steps=0)
    full = solve(owc_cd=True, cd_steps=256, bcd_steps=256)

    assert owc.stats["loss_final"] < rtn.stats["loss_final"]
    assert held_out_error(owc) < held_out_error(rtn)
    assert held_out_error(full) < min(
        held_out_error(rtn), held_out_error(owc), held_out_error(owc_cd)
    )
    assert full.stats["loss_final"] <= owc_cd.stats["loss_final"]
    assert full.stats["cd_updates"] > 0
    assert full.stats["bcd_updates"] > 0


def test_exact_and_stored_scale_rounding_choose_different_codes():
    # With gamma=1 and two bits, the exact grid is a=0.3333666..., while the
    # FP16-stored grid rounds the scale to 0.333251953125. The second weight
    # sits at 0.1666667, so the rounded scale crosses the round-half boundary.
    weight = torch.tensor(
        [[0.0, 0.1666667, 0.2500000, 1.0001]], dtype=torch.float64
    )
    hessian = torch.eye(4, dtype=torch.float64)
    kwargs = {
        "bits": 2,
        "group_size": 4,
        "gamma_grid": (1.0,),
        "damping": 0.0,
        "owc_cd": False,
        "cd_steps": 0,
        "bcd_steps": 0,
        "scale_dtype": torch.float16,
        "work_dtype": torch.float64,
    }
    stored = solve_cdquant_weight(weight, hessian, scale_rounding="stored", **kwargs)
    exact = solve_cdquant_weight(weight, hessian, scale_rounding="exact", **kwargs)

    assert stored.scales.dtype == torch.float16
    assert exact.scales.dtype == torch.float16
    assert torch.equal(stored.scales, exact.scales)
    assert stored.codes.cpu().tolist() == [[212]]
    assert exact.codes.cpu().tolist() == [[208]]
    assert torch.isfinite(stored.quantized_weight).all()
    assert torch.isfinite(exact.quantized_weight).all()
    for result in (stored, exact):
        delta = _independent_decode(result) - weight
        expected = delta.square().sum().item()
        assert result.stats["projection_final"] == pytest.approx(expected, rel=1e-12)


def test_damping_space_code_differs_from_weight():
    # w=2, a=1, H=[1], damping=1 -> lambda=1.
    # Weight-space damping A=H+I still picks code 2 (residual 0).
    # Code-space damping penalizes q^2 and picks code 1 (loss 2).
    weight = torch.tensor([[2.0]], dtype=torch.float64)
    hessian = torch.tensor([[1.0]], dtype=torch.float64)
    scales = torch.tensor([[1.0]], dtype=torch.float64)
    offsets = torch.tensor([[0.0]], dtype=torch.float64)
    codes = torch.tensor([[0]], dtype=torch.int64)

    weight_space, weight_loss, _ = optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=1,
        damping=1.0,
        damping_space="weight",
        cd_steps=1,
        bcd_steps=0,
        work_dtype=torch.float64,
    )
    assert weight_space.tolist() == [[2]]
    assert weight_loss.item() == pytest.approx(0.0, abs=1e-12)

    code_space, code_loss, _ = optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=2,
        group_size=1,
        damping=1.0,
        damping_space="code",
        cd_steps=1,
        bcd_steps=0,
        work_dtype=torch.float64,
    )
    assert code_space.tolist() == [[1]]
    assert code_loss.item() == pytest.approx(2.0, abs=1e-12)


def test_task_quantize_weight_rejects_nonfinite_and_keeps_zero_hessian():
    layer = torch.nn.Linear(8, 4, bias=False)
    task = CDQuant(layer, CDQuantConfig(bits=2, group_size=4))
    task.fallback = None
    task.nsamples = 16
    weight = layer.weight.detach().double()
    hessian = torch.eye(8, dtype=torch.float64)

    bad = hessian.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        task.quantize_weight(weight, bad)

    zero = torch.zeros(8, 8, dtype=torch.float64)
    result, loss = task.quantize_weight(weight, zero)
    assert result.stats["no_signal"] is True
    assert result.stats["fallback"] is False
    assert task.fallback_used is False
    assert loss == pytest.approx(0.0)
    assert torch.isfinite(result.quantized_weight).all()

    # The explicit fallback threshold replaces the Hessian with identity.
    task.fallback = Fallback(threshold=100)
    task.nsamples = 1
    fallback_result, _ = task.quantize_weight(weight, zero)
    assert fallback_result.stats["fallback"] is True
    assert fallback_result.stats["no_signal"] is False
    assert task.fallback_used is True


def test_precision_overflow_and_nonfinite_damping_are_rejected():
    huge_weight = torch.tensor([[1e300, -1e300]], dtype=torch.float64)
    hessian = torch.eye(2, dtype=torch.float64)
    with pytest.raises(ValueError, match="overflow|finite"):
        solve_cdquant_weight(
            huge_weight,
            hessian,
            bits=2,
            group_size=2,
            work_dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="overflow|finite"):
        optimize_cdquant_codes(
            huge_weight,
            hessian,
            torch.ones((1, 1), dtype=torch.float64),
            torch.zeros((1, 1), dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.int64),
            bits=2,
            group_size=2,
            work_dtype=torch.float32,
        )
    weight = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    for bad_damping in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="damping"):
            solve_cdquant_weight(
                weight,
                hessian,
                bits=2,
                group_size=2,
                damping=bad_damping,
            )
        with pytest.raises(ValueError, match="damping"):
            optimize_cdquant_codes(
                weight,
                hessian,
                torch.ones((1, 1), dtype=torch.float64),
                torch.zeros((1, 1), dtype=torch.float64),
                torch.zeros((1, 2), dtype=torch.int64),
                bits=2,
                group_size=2,
                damping=bad_damping,
            )


def test_row_chunking_is_exact(monkeypatch):
    torch.manual_seed(11)
    x = torch.randn(24, 12, dtype=torch.float64)
    weight = torch.randn(7, 12, dtype=torch.float64)
    hessian = x.T @ x
    kwargs = {
        "bits": 2,
        "group_size": 4,
        "damping": 0.01,
        "cd_steps": 6,
        "bcd_steps": 6,
        "block_size": 2,
        "seed": 7,
        "scale_dtype": torch.float16,
        "work_dtype": torch.float64,
    }
    single = solve_cdquant_weight(weight, hessian, **kwargs)
    monkeypatch.setattr(
        "gptqmodel.quantization.cdquant._ROW_CHUNK_ELEMENT_BUDGET", 1000
    )
    chunked = solve_cdquant_weight(weight, hessian, **kwargs)
    assert torch.equal(single.codes, chunked.codes)
    assert torch.equal(single.scales, chunked.scales)
    assert torch.equal(single.offsets, chunked.offsets)
    assert torch.allclose(single.quantized_weight, chunked.quantized_weight)
    for key in (
        "loss_initial",
        "loss_after_owc_cd",
        "loss_after_cd",
        "loss_final",
        "projection_initial",
        "projection_after_owc_cd",
        "projection_final",
    ):
        assert chunked.stats[key] == pytest.approx(single.stats[key], abs=1e-9)
    for key in ("owc_cd_updates", "cd_updates", "bcd_updates"):
        assert chunked.stats[key] == single.stats[key]


def test_shared_init_mode_uses_one_gamma_per_row():
    weight = torch.tensor([[0.0, 1.0, 0.0, 10.0]], dtype=torch.float64)
    hessian = torch.eye(4, dtype=torch.float64)
    result = solve_cdquant_weight(
        weight,
        hessian,
        bits=2,
        group_size=2,
        gamma_grid=(0.2, 0.5, 1.0),
        damping=0.0,
        owc_cd=False,
        init_mode="shared",
        cd_steps=0,
        bcd_steps=0,
        scale_dtype=torch.float64,
        work_dtype=torch.float64,
    )
    # Both groups share the same clipping gamma, so their scales scale with
    # the group spans (1 and 10).
    assert result.scales[0, 1].item() == pytest.approx(
        10.0 * result.scales[0, 0].item(), abs=1e-12
    )
    with pytest.raises(ValueError, match="init_mode"):
        solve_cdquant_weight(
            weight,
            hessian,
            bits=2,
            group_size=2,
            init_mode="bogus",
            cd_steps=0,
            bcd_steps=0,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_bcd_scalar_reads_do_not_scale_with_width_or_blocks():
    torch.manual_seed(42)
    rows = 16
    reads = {}
    for columns in (32, 64):
        weight = torch.rand(rows, columns, device="cuda") * 15
        hessian = torch.eye(columns, device="cuda")
        scales = torch.ones(rows, 1, device="cuda")
        offsets = torch.zeros(rows, 1, device="cuda")
        codes = weight.round().long()
        for bcd_steps in (0, 1, 2):
            with _CudaScalarReadRecorder() as recorder:
                optimize_cdquant_codes(
                    weight,
                    hessian,
                    scales,
                    offsets,
                    codes,
                    bits=4,
                    group_size=columns,
                    bcd_steps=bcd_steps,
                )
            reads[columns, bcd_steps] = recorder.reads

    for bcd_steps in (0, 1, 2):
        assert reads[32, bcd_steps] == reads[64, bcd_steps]
    baseline = reads[32, 0]
    assert reads[32, 1] <= baseline + 2
    assert reads[32, 2] <= baseline + 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_bcd_accepted_updates_do_not_scale_scalar_reads_with_width():
    torch.manual_seed(42)
    rows = 16
    reads = {}
    for columns in (32, 64):
        weight = torch.full((rows, columns), 0.6, device="cuda")
        hessian = torch.eye(columns, device="cuda")
        scales = torch.ones(rows, 1, device="cuda")
        offsets = torch.zeros(rows, 1, device="cuda")
        codes = torch.zeros((rows, columns), dtype=torch.int64, device="cuda")
        for bcd_steps in (0, 1):
            with _CudaScalarReadRecorder() as recorder:
                _, _, stats = optimize_cdquant_codes(
                    weight,
                    hessian,
                    scales,
                    offsets,
                    codes,
                    bits=2,
                    group_size=columns,
                    bcd_steps=bcd_steps,
                )
            reads[columns, bcd_steps] = recorder.reads
            if bcd_steps:
                assert stats["bcd_updates"] == rows
    assert reads[32, 0] == reads[64, 0]
    assert reads[32, 1] == reads[64, 1]
    assert reads[32, 1] <= reads[32, 0] + 2


@pytest.mark.parametrize("damping_space", ["weight", "code"])
@pytest.mark.parametrize("fixture", ["ties", "zero_curvature"])
def test_bcd_selection_matches_independent_scalar_oracle(damping_space, fixture):
    columns = 5
    bits = 2
    block_size = 2
    if fixture == "ties":
        hessian = torch.eye(columns, dtype=torch.float64)
        weight = torch.tensor(
            [
                [0.6, 0.6, 0.6, 0.6, 0.6],
                [1.5, 1.5, 0.2, 0.2, 0.2],
                [0.4, 0.9, 0.7, 1.1, 0.3],
            ],
            dtype=torch.float64,
        )
    else:
        hessian = torch.diag(
            torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
        )
        weight = torch.tensor(
            [
                [0.9, 0.6, 0.6, 0.6, 0.6],
                [0.8, 0.9, 0.1, 0.7, 0.2],
                [1.2, 0.2, 0.8, 0.3, 0.6],
            ],
            dtype=torch.float64,
        )
    scales = torch.ones((3, 1), dtype=torch.float64)
    offsets = torch.zeros((3, 1), dtype=torch.float64)
    codes = torch.zeros((3, columns), dtype=torch.int64)
    partitions = [
        [0, 1, 2, 3, 4],
        [4, 3, 2, 1, 0],
        [2, 0, 4, 1, 3],
    ]
    damping = 0.4
    solved, _, _ = optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=bits,
        group_size=columns,
        damping=damping,
        damping_space=damping_space,
        cd_steps=0,
        bcd_steps=len(partitions),
        block_size=block_size,
        partitions=partitions,
        work_dtype=torch.float64,
    )
    expected = _independent_bcd_oracle(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=bits,
        group_size=columns,
        damping=damping,
        damping_space=damping_space,
        block_size=block_size,
        partitions=partitions,
    )
    assert torch.equal(solved, expected)


@pytest.mark.parametrize("damping_space", ["weight", "code"])
@pytest.mark.parametrize("work_dtype", [torch.float64, torch.float32])
def test_bcd_batching_chunks_preserve_codes_and_updates(
    monkeypatch, damping_space, work_dtype
):
    torch.manual_seed(101)
    columns = 5
    rows = 7
    weight = torch.randn(rows, columns, dtype=work_dtype)
    x = torch.randn(9, columns, dtype=work_dtype)
    hessian = x.T @ x
    scales = torch.ones((rows, 1), dtype=work_dtype)
    offsets = torch.zeros((rows, 1), dtype=work_dtype)
    codes = torch.randint(0, 4, (rows, columns), dtype=torch.int64)
    partitions = [
        [0, 1, 2, 3, 4],
        [4, 3, 2, 1, 0],
        [2, 0, 4, 1, 3],
    ]
    kwargs = {
        "bits": 2,
        "group_size": columns,
        "damping": 0.35,
        "damping_space": damping_space,
        "cd_steps": 0,
        "bcd_steps": len(partitions),
        "block_size": 2,
        "partitions": partitions,
        "work_dtype": work_dtype,
    }
    baseline_codes, baseline_loss, baseline_stats = optimize_cdquant_codes(
        weight, hessian, scales, offsets, codes, **kwargs
    )
    monkeypatch.setattr(cdquant_mod, "_BCD_CANDIDATE_ELEMENT_BUDGET", 12)
    chunked_codes, chunked_loss, chunked_stats = optimize_cdquant_codes(
        weight, hessian, scales, offsets, codes, **kwargs
    )
    assert torch.equal(chunked_codes, baseline_codes)
    assert torch.equal(chunked_loss, baseline_loss)
    assert chunked_stats == baseline_stats
