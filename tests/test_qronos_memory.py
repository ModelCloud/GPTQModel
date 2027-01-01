# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak-scratch bounds and tiled parity for the Qronos solver."""

from __future__ import annotations

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.quantization import qronos as qronos_mod
from gptqmodel.quantization.qronos import (
    estimate_spectral_norm,
    qronos_first_column,
    qronos_solve,
)
from tests.memory_measurement import measure_peak_memory


_MIB = 1 << 20

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
    ),
]


def _round_grid(values: torch.Tensor) -> torch.Tensor:
    return torch.round(values).clamp(-2, 2)


def _cpu_peak(fn):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        result = fn()
    events = [e for e in prof.events() if e.self_cpu_memory_usage != 0]
    events.sort(key=lambda e: (e.time_range.start, e.time_range.end))
    live = 0
    peak = 0
    for event in events:
        live += event.self_cpu_memory_usage
        peak = max(peak, live)
    return peak, result


def _cuda_peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before, result


def _peak(device, fn):
    if str(device).startswith("cuda"):
        return _cuda_peak(fn)
    return _cpu_peak(fn)


def _make_inputs(rows, cols, device, dtype=torch.float32):
    generator = torch.Generator().manual_seed(11)
    a = torch.randn((cols, cols), generator=generator, dtype=torch.float32)
    hessian = (a.T @ a) / cols + torch.eye(cols, dtype=torch.float32)
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian)).T
    delta = 0.05 * torch.randn((cols, cols), generator=generator, dtype=torch.float32)
    weight = torch.randn((rows, cols), generator=generator, dtype=torch.float32)
    return tuple(tensor.to(device=device, dtype=dtype) for tensor in (weight, hessian, delta, factor))


def _reference_solve(weight, hessian, delta, factor, quantize):
    """Literal full-plane reference for the Qronos solver."""
    tensors = (weight, hessian, factor) + ((delta,) if delta is not None else ())
    dtype = torch.float64 if any(tensor.dtype == torch.float64 for tensor in tensors) else torch.float32
    w = weight.to(dtype=dtype).clone()
    hessian = hessian.to(dtype=dtype)
    factor = factor.to(dtype=dtype)
    delta = None if delta is None else delta.to(dtype=dtype)
    q = torch.zeros_like(w)
    dead = torch.diagonal(hessian) == 0
    if bool(dead.any().item()):
        w = w.masked_fill(dead.unsqueeze(0), 0.0)
    rows, columns = w.shape
    q_arg = w[:, 0]
    if delta is not None and float(hessian[0, 0]) != 0.0:
        q_arg = q_arg + (w @ delta[0, :]) / hessian[0, 0]
    q_col = quantize(q_arg).reshape(rows)
    q[:, 0] = q_col
    if columns > 1:
        error = (w[:, 0] - q_col) / factor[0, 0]
        tail = w[:, 1:] - error.unsqueeze(1) * factor[0, 1:]
        if delta is not None:
            tail_factor = factor[1:, 1:]
            tail = tail + (w @ delta[1:, :].T).matmul(tail_factor.T).matmul(tail_factor)
        w[:, 1:] = tail
    for column in range(1, columns):
        q_col = quantize(w[:, column]).reshape(rows)
        q[:, column] = q_col
        if column + 1 < columns:
            error = w[:, column] - q_col
            w[:, column + 1 :] -= (error / factor[column, column]).unsqueeze(1) * factor[
                column, column + 1 :
            ].unsqueeze(0)
    return q


@pytest.mark.parametrize("device", _DEVICES)
def test_prepare_inputs_validation_scratch_is_bounded(device):
    weight, hessian, delta, factory = _make_inputs(2048, 2048, device)
    peak, _ = _peak(
        device,
        lambda: qronos_mod._prepare_inputs(weight, hessian, delta, 0.0, factory),
    )
    # One 16 MiB working copy plus at most ~5 MiB of validation tiles.
    assert peak <= 28 * _MIB, f"prepare_inputs scratch {peak / _MIB:.1f} MiB exceeded 28 MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_qronos_first_column_scratch_is_bounded(device):
    weight, hessian, delta, factory = _make_inputs(4096, 1024, device)

    def run():
        return qronos_first_column(weight, hessian, delta, 0.0, factory, _round_grid)

    def validate(result):
        q_col, tail = result
        assert q_col.shape == (4096,)
        assert tail.shape == (4096, 1023)

    if device == "cuda":
        report = measure_peak_memory(
            run,
            validate=validate,
            baseline_matmul_shapes=[
                ((4096, 1024), (1024, 1023), torch.float32),
                ((4096, 1023), (1023, 1023), torch.float32),
            ],
            device=device,
        )
        # The required 16 MiB tail plus one 16 MiB GEMM scratch plane; the
        # backend matmul workspace is measured separately.
        report.assert_within(20 * _MIB, label="Qronos first column")
    else:
        peak, result = _peak(device, run)
        validate(result)
        assert peak <= 44 * _MIB, f"first-column scratch {peak / _MIB:.1f} MiB exceeded 44 MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_qronos_solve_scratch_is_bounded(device):
    weight, hessian, delta_factor, factory = _make_inputs(16384, 128, device)

    def run():
        return qronos_solve(weight, hessian, delta_factor, 0.0, factory, _round_grid)

    def validate(quantized):
        assert quantized.shape == weight.shape

    if device == "cuda":
        report = measure_peak_memory(
            run,
            validate=validate,
            baseline_matmul_shapes=[
                ((16384, 128), (128, 127), torch.float32),
                ((16384, 127), (127, 127), torch.float32),
            ],
            device=device,
        )
        # Private weight (8 MiB) plus the 16 MiB full-M tail solve; the output
        # is allocated only after the tail scratch is released.
        report.assert_within(30 * _MIB, label="Qronos solve", include_returned=False)
    else:
        peak, quantized = _peak(device, run)
        validate(quantized)
        assert peak <= 38 * _MIB, f"solve scratch {peak / _MIB:.1f} MiB exceeded 38 MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_qronos_solve_without_delta_tiles_tail_and_reuses_working_plane(device):
    weight, hessian, _delta, factory = _make_inputs(16384, 128, device)

    def run():
        return qronos_solve(weight, hessian, None, 0.0, factory, _round_grid)

    def validate(quantized):
        assert quantized.shape == weight.shape

    if device == "cuda":
        report = measure_peak_memory(
            run,
            validate=validate,
            baseline_matmul_shapes=[],
            device=device,
        )
        # One private 8 MiB working plane plus a 4 MiB row tile. The old path
        # kept a second 8 MiB tail plane live during the first column.
        report.assert_within(8 * _MIB, label="Qronos no-delta solve")
    else:
        peak, quantized = _peak(device, run)
        validate(quantized)
        assert peak <= 16 * _MIB, (
            f"no-delta solve scratch {peak / _MIB:.1f} MiB exceeded 16 MiB"
        )


def test_qronos_tiled_results_match_full_reference(monkeypatch):
    generator = torch.Generator().manual_seed(17)
    rows, cols = 23, 9
    a = torch.randn((cols, cols), generator=generator, dtype=torch.float64)
    hessian = (a.T @ a) / cols + torch.eye(cols, dtype=torch.float64)
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian)).T
    delta = 0.05 * torch.randn((cols, cols), generator=generator)
    weight = torch.randn((rows, cols), generator=generator)

    expected = _reference_solve(weight, hessian, delta.clone(), factor, _round_grid)
    assert torch.equal(
        qronos_solve(weight, hessian, delta.clone(), 0.0, factor, _round_grid),
        expected,
    )

    default_col, default_tail = qronos_first_column(weight, hessian, delta.clone(), 0.0, factor, _round_grid)
    monkeypatch.setattr(qronos_mod, "_TAIL_TILE_ELEMENTS", 7)
    tiled_col, tiled_tail = qronos_first_column(weight, hessian, delta.clone(), 0.0, factor, _round_grid)
    tiled_q = qronos_solve(weight, hessian, delta.clone(), 0.0, factor, _round_grid)
    assert torch.equal(default_col, tiled_col)
    assert torch.equal(default_tail, tiled_tail)
    assert torch.equal(tiled_q, expected)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_delta", [False, True])
def test_qronos_solve_reuses_working_plane_and_matches_reference(
    monkeypatch, device, dtype, with_delta
):
    generator = torch.Generator().manual_seed(53)
    rows, cols = 37, 9
    a = torch.randn((cols, cols), generator=generator, dtype=torch.float64)
    hessian = (a.T @ a) / cols + torch.eye(cols, dtype=torch.float64)
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian)).T
    delta = 0.05 * torch.randn((cols, cols), generator=generator, dtype=torch.float64)
    weight = torch.randn((rows, cols), generator=generator, dtype=torch.float64)
    tensors = [tensor.to(device=device, dtype=dtype) for tensor in (weight, hessian, factor)]
    weight, hessian, factor = tensors
    cross_delta = (
        delta.to(device=device, dtype=dtype) if with_delta else None
    )
    original_weight = weight.clone()
    expected = _reference_solve(
        weight,
        hessian,
        None if cross_delta is None else cross_delta.clone(),
        factor,
        _round_grid,
    )
    # Force multiple row tiles so the no-delta tail path crosses tile bounds.
    monkeypatch.setattr(qronos_mod, "_TAIL_TILE_ELEMENTS", 7)
    actual = qronos_solve(
        weight,
        hessian,
        None if cross_delta is None else cross_delta.clone(),
        0.0,
        factor,
        _round_grid,
    )
    assert torch.equal(actual, expected)
    assert torch.equal(weight, original_weight)
    assert actual.data_ptr() != weight.data_ptr()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "rows,cols",
    [(0, 5), (1, 1), (4, 1), (5, 2), (17, 9)],
)
def test_qronos_solve_boundary_shapes_match_reference(device, rows, cols):
    generator = torch.Generator().manual_seed(59)
    a = torch.randn((cols, cols), generator=generator, dtype=torch.float32)
    hessian = (a.T @ a) / cols + torch.eye(cols, dtype=torch.float32)
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian)).T
    delta = 0.05 * torch.randn((cols, cols), generator=generator, dtype=torch.float32)
    weight = torch.randn((rows, cols), generator=generator, dtype=torch.float32)
    tensors = [tensor.to(device=device) for tensor in (weight, hessian, delta, factor)]
    weight, hessian, delta, factor = tensors
    for cross_delta in (None, delta):
        expected = _reference_solve(
            weight,
            hessian,
            None if cross_delta is None else cross_delta.clone(),
            factor,
            _round_grid,
        )
        actual = qronos_solve(
            weight,
            hessian,
            None if cross_delta is None else cross_delta.clone(),
            0.0,
            factor,
            _round_grid,
        )
        assert actual.shape == (rows, cols)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", _DEVICES)
def test_qronos_solve_noncontiguous_weight_matches_reference(device):
    generator = torch.Generator().manual_seed(61)
    rows, cols = 19, 7
    a = torch.randn((cols, cols), generator=generator, dtype=torch.float64)
    hessian = (a.T @ a) / cols + torch.eye(cols, dtype=torch.float64)
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian)).T
    delta = 0.05 * torch.randn((cols, cols), generator=generator)
    weight = torch.randn((cols, rows), generator=generator).T
    assert not weight.is_contiguous()
    tensors = [
        tensor.to(device=device, dtype=torch.float64)
        for tensor in (weight, hessian, delta, factor)
    ]
    weight, hessian, delta, factor = tensors
    assert not weight.is_contiguous()
    for cross_delta in (None, delta):
        expected = _reference_solve(
            weight,
            hessian,
            None if cross_delta is None else cross_delta.clone(),
            factor,
            _round_grid,
        )
        actual = qronos_solve(
            weight,
            hessian,
            None if cross_delta is None else cross_delta.clone(),
            0.0,
            factor,
            _round_grid,
        )
        assert torch.equal(actual, expected)


def test_qronos_first_column_tail_matches_direct_formula(monkeypatch):
    generator = torch.Generator().manual_seed(29)
    rows, cols = 31, 11
    a = torch.randn((cols, cols), generator=generator)
    hessian = (a.T @ a) / cols + torch.eye(cols)
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian)).T
    delta = 0.1 * torch.randn((cols, cols), generator=generator)
    weight = torch.randn((rows, cols), generator=generator)

    q_col, tail = qronos_first_column(weight, hessian, delta.clone(), 0.0, factor, _round_grid)
    error = (weight[:, 0] - q_col) / factor[0, 0]
    tail_factor = factor[1:, 1:]
    expected = (
        weight[:, 1:]
        - error.unsqueeze(1) * factor[0, 1:]
        + (weight @ delta[1:, :].T).matmul(tail_factor.T).matmul(tail_factor)
    )
    assert torch.equal(tail, expected)

    monkeypatch.setattr(qronos_mod, "_TAIL_TILE_ELEMENTS", 5)
    tiled_col, tiled_tail = qronos_first_column(weight, hessian, delta.clone(), 0.0, factor, _round_grid)
    assert torch.equal(tiled_tail, expected)
    assert torch.equal(tiled_col, q_col)


def test_prepare_inputs_mixed_dtype_matches_cast_oracle():
    generator = torch.Generator().manual_seed(41)
    cols, rows = 17, 9
    hessian = torch.randn((cols, cols))
    hessian = (hessian.T @ hessian + torch.eye(cols)).float()
    hessian[3, 3] = 0.0
    factor = torch.triu(torch.randn((cols, cols))) + torch.eye(cols) * 2.0
    delta = torch.randn((cols, cols)) * 0.1
    weight = torch.randn((rows, cols), generator=generator)

    weight_work, h00, delta_work, factor_work = qronos_mod._prepare_inputs(
        weight, hessian, delta.float(), 0.0, factor.float()
    )
    hessian64 = hessian.double()
    dead = torch.diagonal(hessian64) == 0
    expected_weight = weight.double().masked_fill(dead.unsqueeze(0), 0.0)
    assert torch.equal(weight_work, expected_weight)
    assert torch.equal(h00, hessian64[0, 0])
    assert torch.equal(delta_work, delta.double())
    assert torch.equal(factor_work, factor.double())


@pytest.mark.parametrize("device", _DEVICES)
def test_correct_tail_matches_direct_formula_bitwise(device):
    weight = torch.tensor([[0.0, -0.0, 0.0], [0.0, 0.0, -0.0]], dtype=torch.float32, device=device)
    error = torch.tensor([-0.0, 0.0], dtype=torch.float32, device=device)
    factor = torch.tensor(
        [[1.0, -0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    delta = torch.tensor(
        [[0.0, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.0]],
        dtype=torch.float32,
        device=device,
    )
    for cross_delta in (delta, None):
        got = qronos_mod._correct_tail(weight, error, cross_delta, factor)
        expected = weight[:, 1:] - error.unsqueeze(1) * factor[0, 1:]
        if cross_delta is not None:
            tail_factor = factor[1:, 1:]
            expected.add_((weight @ cross_delta[1:, :].T).matmul(tail_factor.T).matmul(tail_factor))
        assert torch.equal(got.view(torch.int32), expected.view(torch.int32)), "signed-zero bit pattern changed"


def test_qronos_first_column_does_not_mutate_inputs():
    generator = torch.Generator().manual_seed(43)
    rows, cols = 7, 5
    a = torch.randn((cols, cols), generator=generator)
    hessian = (a.T @ a) / cols + torch.eye(cols)
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian)).T
    hessian[2, 2] = 0.0
    delta = 0.1 * torch.randn((cols, cols), generator=generator)
    weight = torch.randn((rows, cols), generator=generator)
    copies = [tensor.clone() for tensor in (weight, hessian, delta, factor)]
    qronos_first_column(weight, hessian, delta, 0.0, factor, _round_grid)
    for original, copy in zip((weight, hessian, delta, factor), copies):
        assert torch.equal(original, copy)


def test_correct_tail_keeps_differentiable_path():
    generator = torch.Generator().manual_seed(47)
    cols = 5
    a = torch.randn((cols, cols), generator=generator)
    hessian = (a.T @ a) / cols + torch.eye(cols)
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian)).T
    delta = 0.1 * torch.randn((cols, cols), generator=generator)
    weight = torch.randn((4, cols), generator=generator).requires_grad_(True)
    error = torch.randn(4, generator=generator).requires_grad_(True)
    for cross_delta in (delta, None):
        got = qronos_mod._correct_tail(weight, error, cross_delta, factor)
        expected = weight[:, 1:] - error.unsqueeze(1) * factor[0, 1:]
        if cross_delta is not None:
            tail_factor = factor[1:, 1:]
            expected.add_((weight @ cross_delta[1:, :].T).matmul(tail_factor.T).matmul(tail_factor))
        assert got.requires_grad
        assert torch.equal(got.detach(), expected.detach())


def test_prepare_inputs_validation_reports_invalid_inputs():
    weight = torch.zeros((2, 4))
    hessian = torch.eye(4)
    factor = torch.eye(4) * 2.0
    delta = torch.zeros((4, 4))

    lower = factor.clone()
    lower[3, 1] = 0.5
    with pytest.raises(ValueError, match="upper triangular"):
        qronos_mod._prepare_inputs(weight, hessian, delta.float(), 0.0, lower.float())

    zero_diagonal = factor.clone()
    zero_diagonal[2, 2] = 0.0
    with pytest.raises(ValueError, match="zero diagonal"):
        qronos_mod._prepare_inputs(weight, hessian, None, 0.0, zero_diagonal)

    nonfinite_weight = weight.clone()
    nonfinite_weight[1, 3] = float("nan")
    with pytest.raises(ValueError, match="`weight` contains non-finite"):
        qronos_mod._prepare_inputs(nonfinite_weight, hessian, None, 0.0, factor)

    nonfinite_hessian = hessian.clone()
    nonfinite_hessian[3, 3] = float("inf")
    with pytest.raises(ValueError, match="`hessian` contains non-finite"):
        qronos_mod._prepare_inputs(weight, nonfinite_hessian, None, 0.0, factor)

    nonfinite_delta = delta.clone()
    nonfinite_delta[3, 3] = float("nan")
    with pytest.raises(ValueError, match="`cross_delta` contains non-finite"):
        qronos_mod._prepare_inputs(weight, hessian, nonfinite_delta, 0.0, factor)


def test_tiled_validation_catches_late_entries():
    n = 2048
    weight = torch.zeros((n, n))
    hessian = torch.eye(n)
    factor = torch.eye(n)

    lower = factor.clone()
    lower[1500, 1499] = 1e-3
    with pytest.raises(ValueError, match="upper triangular"):
        qronos_mod._prepare_inputs(weight, hessian, None, 0.0, lower)

    nonfinite_weight = weight.clone()
    nonfinite_weight[-1, -1] = float("nan")
    with pytest.raises(ValueError, match="`weight` contains non-finite"):
        qronos_mod._prepare_inputs(nonfinite_weight, hessian, None, 0.0, factor)


def test_estimate_spectral_norm_rejects_nonfinite_in_last_row():
    hessian = torch.eye(512, dtype=torch.float32) * 2.0
    hessian[-1, -1] = float("nan")
    with pytest.raises(ValueError, match="`hessian` must be finite"):
        estimate_spectral_norm(hessian)
