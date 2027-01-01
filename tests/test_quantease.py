# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""QuantEase config surface, independent coordinate-descent oracle and integration.

The solver tests build their own fixed grids and recompute every coordinate
minimizer from scratch in FP64, without using the incremental solver state.
"""

import math

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.quantization import quantease
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    METHOD_SUPPORTED_BITS,
    QUANT_METHOD_FORMAT_MAPPING,
    MSEConfig,
    QuantEaseConfig,
    QuantizeConfig,
    resolve_quant_format,
)
from gptqmodel.quantization.quantease import (
    QuantEase,
    QuantEaseGrid,
    quantease_objective,
    quantease_skips_projection,
    quantease_solve,
)
from gptqmodel.quantization.quantizer import FitLimits, Quantizer


def _grid(start, end, *, scale, zero, maxq, code_lo=None, code_hi=None):
    return QuantEaseGrid(
        start=start,
        end=end,
        scale=scale,
        zero=zero,
        maxq=maxq,
        code_lo=code_lo,
        code_hi=code_hi,
    )


def _make_layer(weight):
    layer = nn.Linear(
        weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype, device=weight.device
    )
    layer.weight.data.copy_(weight)
    return layer.eval()


def _brute_force_project(values, scale, zero, maxq, lo=0, hi=None):
    """Project each row onto the grid by enumerating every integer code."""

    hi = maxq if hi is None else hi
    codes = torch.arange(lo, hi + 1, dtype=values.dtype, device=values.device)
    decoded = scale * (codes.unsqueeze(0) - zero)
    distances = (decoded - values.unsqueeze(1)).abs()
    winner = distances.argmin(dim=1)
    return decoded[torch.arange(values.numel(), device=values.device), winner]


def _oracle_solve(weight, hessian, grids, *, rounds, relax_projection):
    """Independent FP64 oracle: direct Gram product and exhaustive projection."""

    work = torch.float64
    w = weight.to(work)
    sigma = hessian.to(work)
    b = w.clone()
    rows, columns = w.shape
    by_column = {}
    for grid in grids:
        scale = grid.scale.to(work)
        zero = grid.zero.to(work)
        lo = 0 if grid.code_lo is None else int(grid.code_lo.min().item())
        hi = grid.maxq if grid.code_hi is None else int(grid.code_hi.max().item())
        for column in range(grid.start, grid.end):
            by_column[column] = (scale, zero, hi, lo)

    for round_index in range(rounds):
        skip = (
            relax_projection
            and round_index % 3 == 1
            and round_index <= 25
            and round_index != rounds - 1
        )
        for column in range(columns):
            scale, zero, hi, lo = by_column[column]
            diag = sigma[column, column]
            if diag == 0:
                target = w[:, column]
                projected = _brute_force_project(target, scale, zero, hi, lo=lo, hi=hi)
            else:
                error = b - w
                gradient = error @ sigma[:, column]
                target = b[:, column] - gradient / diag
                projected = (
                    target
                    if skip
                    else _brute_force_project(target, scale, zero, hi, lo=lo, hi=hi)
                )
            b[:, column] = projected
    return b


def _fixed_grid(rows, columns, scale_value=1.0, zero_value=0.0, maxq=1, lo=0, hi=None):
    hi = maxq if hi is None else hi
    scale = torch.full((rows, 1), scale_value, dtype=torch.float64)
    zero = torch.full((rows, 1), zero_value, dtype=torch.float64)
    code_lo = torch.full((rows, 1), lo, dtype=torch.float64)
    code_hi = torch.full((rows, 1), hi, dtype=torch.float64)
    return _grid(
        0,
        columns,
        scale=scale,
        zero=zero,
        maxq=maxq,
        code_lo=code_lo,
        code_hi=code_hi,
    )


def _rtn_projection(layer, qcfg):
    weight = layer.weight.data
    quantizer = Quantizer(qcfg=qcfg)
    quantizer.configure(perchannel=True)
    group_size = qcfg.group_size if qcfg.group_size != -1 else weight.shape[1]
    projected = torch.empty_like(weight)
    for start in range(0, weight.shape[1], group_size):
        end = min(start + group_size, weight.shape[1])
        quantizer.fit_weight(
            weight[:, start:end],
            FitLimits.for_module(layer),
        )
        projected[:, start:end] = quantizer.quantize(weight[:, start:end])
    return projected


# ---------------------------------------------------------------------------
# Config and dispatch
# ---------------------------------------------------------------------------


def test_quantease_method_metadata_and_format_mapping():
    assert METHOD.QUANTEASE.value == "quantease"
    assert METHOD_SUPPORTED_BITS[METHOD.QUANTEASE] == (2, 3, 4, 5, 6, 7, 8)
    assert QUANT_METHOD_FORMAT_MAPPING[METHOD.QUANTEASE] == {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GPTQ_P,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
    }
    assert resolve_quant_format(FORMAT.GPTQ, METHOD.QUANTEASE) == FORMAT.GPTQ
    assert resolve_quant_format(FORMAT.GPTQ_P, METHOD.QUANTEASE) == FORMAT.GPTQ_P


def test_quantease_config_defaults():
    cfg = QuantEaseConfig()
    assert cfg.method is METHOD.QUANTEASE
    assert cfg.format is FORMAT.GPTQ
    assert cfg.rounds == 25
    assert cfg.relax_projection is True
    assert cfg.fixed_point_stop is False
    assert cfg.damp_percent == pytest.approx(0.0)
    assert cfg.damp_auto_increment == pytest.approx(0.0)
    assert cfg.export_quant_method() is METHOD.GPTQ
    assert isinstance(cfg.mse, MSEConfig)
    assert cfg.mse.norm == pytest.approx(0.0)


def test_quantease_config_roundtrip_keeps_method_and_export_split():
    cfg = QuantEaseConfig(
        bits=3,
        group_size=-1,
        sym=False,
        rounds=17,
        relax_projection=False,
        fixed_point_stop=True,
        desc_act=True,
        mse=MSEConfig(norm=2.0),
        offload=OffloadConfig(enabled=False),
    )
    payload = cfg.to_dict()
    assert payload["method"] == "quantease"
    assert payload["quant_method"] == "gptq"
    assert payload["format"] == "gptq"
    assert payload["meta"]["rounds"] == 17
    assert payload["meta"]["relax_projection"] is False
    assert payload["meta"]["fixed_point_stop"] is True

    rebuilt = QuantizeConfig.from_quant_config(payload)
    assert isinstance(rebuilt, QuantEaseConfig)
    assert rebuilt.method is METHOD.QUANTEASE
    assert rebuilt.rounds == 17
    assert rebuilt.relax_projection is False
    assert rebuilt.fixed_point_stop is True
    assert rebuilt.desc_act is True
    assert rebuilt.export_quant_method() is METHOD.GPTQ


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rounds": 0},
        {"rounds": -1},
        {"relax_projection": "no"},
        {"fixed_point_stop": "yes"},
    ],
)
def test_quantease_config_rejects_invalid_solver_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        QuantEaseConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"activation": "w4afp8"},
        {"mock_quantization": True},
        {"gptaq": {}},
        {"foem": {}},
        {"g2ptq": {}},
        {"gsq": {"enabled": True}},
        {"gsq_training": {"enabled": True}},
        {"static_groups": True},
        {"act_group_aware": True},
    ],
)
def test_quantease_config_rejects_incompatible_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        QuantEaseConfig(**kwargs)


def test_quantease_config_rejects_damp_recovery_grid():
    assert QuantEaseConfig().damp_auto_increment == pytest.approx(0.0)
    with pytest.raises(ValueError, match="damp_auto_increment"):
        QuantEaseConfig(bits=4, group_size=128, damp_auto_increment=0.01)


def test_quantease_dynamic_options_are_validated_and_cloned():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = QuantEaseConfig(
        dynamic={
            "down_proj": {
                "rounds": 7,
                "relax_projection": False,
                "fixed_point_stop": True,
                "desc_act": True,
                "mse": 1.5,
                "damp_percent": 0.0,
            }
        }
    )
    resolved = clone_gptq_config_for_module(config, "down_proj")
    assert resolved.method is METHOD.QUANTEASE
    assert resolved.rounds == 7
    assert resolved.relax_projection is False
    assert resolved.fixed_point_stop is True
    assert resolved.desc_act is True
    assert resolved.mse.norm == pytest.approx(1.5)
    assert resolved.damp_percent == pytest.approx(0.0)

    with pytest.raises(ValueError, match=r"dynamic\['down_proj'\]\.rounds"):
        QuantEaseConfig(dynamic={"down_proj": {"rounds": 0}})
    with pytest.raises(TypeError, match=r"dynamic\['down_proj'\]\.relax_projection"):
        QuantEaseConfig(dynamic={"down_proj": {"relax_projection": "no"}})
    with pytest.raises(TypeError, match=r"dynamic\['down_proj'\]\.fixed_point_stop"):
        QuantEaseConfig(dynamic={"down_proj": {"fixed_point_stop": "yes"}})


def test_quantease_packing_and_run_plan_reuse_gptq_contract():
    from gptqmodel._quant_methods import EXPORTED_QUANT_METHOD_NAMES
    from gptqmodel.models.quantization_run_plan import _CALIBRATED_PRIMARY, ProcessorStep
    from gptqmodel.utils.packing import _normalize_method

    assert _normalize_method("quantease") is METHOD.GPTQ
    assert _normalize_method(METHOD.QUANTEASE) is METHOD.GPTQ
    assert _CALIBRATED_PRIMARY[METHOD.QUANTEASE] is ProcessorStep.GPTQ
    assert EXPORTED_QUANT_METHOD_NAMES["quantease"] == "gptq"


# ---------------------------------------------------------------------------
# Pure solver and independent FP64 oracle
# ---------------------------------------------------------------------------


def test_quantease_two_column_fixed_grid_sweep_beats_rtn():
    x = torch.tensor([[1.0, 0.0], [0.8, 0.6]], dtype=torch.float64)
    hessian = x.t() @ x
    weight = torch.tensor([[0.49, 0.49]], dtype=torch.float64)
    grid = _fixed_grid(1, 2)

    actual = quantease_solve(weight, hessian, [grid], rounds=1, relax_projection=False)
    expected = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    rtn = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    assert quantease_objective(weight, actual, hessian) < quantease_objective(weight, rtn, hessian)


@pytest.mark.parametrize("relax_projection", [False, True])
def test_quantease_solver_matches_independent_fp64_oracle(relax_projection):
    torch.manual_seed(31)
    rows, columns = 3, 5
    x = torch.randn(9, columns, dtype=torch.float64)

    hessian = x.t() @ x + 0.5 * torch.eye(columns, dtype=torch.float64)

    weight = torch.randn(rows, columns, dtype=torch.float64) * 0.8
    grid = _fixed_grid(
        rows,
        columns,
        scale_value=0.25,
        zero_value=0.0,
        maxq=15,
        lo=0,
        hi=15,
    )

    actual = quantease_solve(
        weight,
        hessian,
        [grid],
        rounds=3,
        relax_projection=relax_projection,
    )
    expected = _oracle_solve(
        weight,
        hessian,
        [grid],
        rounds=3,
        relax_projection=relax_projection,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)


def test_quantease_strict_rounds_are_feasible_and_non_increasing():
    torch.manual_seed(43)
    rows, columns = 4, 6
    x = torch.randn(12, columns, dtype=torch.float64)

    hessian = x.t() @ x + 0.25 * torch.eye(columns, dtype=torch.float64)

    weight = torch.randn(rows, columns, dtype=torch.float64) * 0.6
    grid = _fixed_grid(
        rows,
        columns,
        scale_value=0.25,
        zero_value=0.0,
        maxq=15,
        lo=0,
        hi=15,
    )

    previous = None
    for rounds in range(1, 5):
        result = quantease_solve(
            weight,
            hessian,
            [grid],
            rounds=rounds,
            relax_projection=False,
        )
        codes = torch.round(result / grid.scale) + grid.zero
        assert float(codes.min()) >= 0.0
        assert float(codes.max()) <= 15.0
        torch.testing.assert_close(
            result,
            grid.scale * (codes - grid.zero),
            rtol=0,
            atol=1e-12,
        )
        objective = float(quantease_objective(weight, result, hessian))
        if previous is not None:
            assert objective <= previous + 1e-12
        previous = objective

    rtn = torch.empty_like(weight)
    for column in range(columns):
        rtn[:, column] = _brute_force_project(
            weight[:, column],
            grid.scale,
            grid.zero,
            grid.maxq,
            lo=0,
            hi=15,
        )
    assert previous <= float(quantease_objective(weight, rtn, hessian)) + 1e-12


def _counted_solve(
    monkeypatch,
    weight,
    hessian,
    grids,
    *,
    rounds,
    relax_projection,
    fixed_point_stop=False,
):
    calls = []
    project = quantease._project_column

    def counted_project(*args, **kwargs):
        calls.append(1)
        return project(*args, **kwargs)

    monkeypatch.setattr(quantease, "_project_column", counted_project)
    result = quantease_solve(
        weight,
        hessian,
        grids,
        rounds=rounds,
        relax_projection=relax_projection,
        fixed_point_stop=fixed_point_stop,
    )
    return result, len(calls)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_quantease_strict_fixed_point_stop_is_opt_in(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    weight = torch.tensor([[1.2]], dtype=torch.float64, device=device)
    hessian = torch.tensor([[1.0]], dtype=torch.float64, device=device)
    grid = _fixed_grid(1, 1)

    default_result, default_projections = _counted_solve(
        monkeypatch,
        weight,
        hessian,
        [grid],
        rounds=5,
        relax_projection=False,
    )
    stopped_result, stopped_projections = _counted_solve(
        monkeypatch,
        weight,
        hessian,
        [grid],
        rounds=5,
        relax_projection=False,
        fixed_point_stop=True,
    )

    assert default_projections == 5
    assert stopped_projections == 2
    torch.testing.assert_close(default_result, stopped_result, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_quantease_strict_fixed_point_requires_finite_residual(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    weight = torch.tensor([[0.0, 1.0]], dtype=torch.float64, device=device)
    hessian = torch.tensor([[1.0, math.inf], [math.inf, math.inf]], dtype=torch.float64, device=device)
    grid = _fixed_grid(1, 2)

    # Both coordinates already lie on the grid. The last column is dead, but
    # its zero delta times the infinite Hessian entry contaminates the first
    # column's residual after the first column has already been projected.
    expected = weight.clone()
    expected[0, 0] = math.nan
    for fixed_point_stop in (False, True):
        result = quantease_solve(
            weight,
            hessian,
            [grid],
            rounds=2,
            relax_projection=False,
            fixed_point_stop=fixed_point_stop,
        )
        torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)


def test_quantease_strict_stops_after_full_unchanged_sweep(monkeypatch):
    weight = torch.tensor([[1.2]], dtype=torch.float64)
    hessian = torch.tensor([[1.0]], dtype=torch.float64)
    grid = _fixed_grid(1, 1)

    result, projections = _counted_solve(
        monkeypatch,
        weight,
        hessian,
        [grid],
        rounds=5,
        relax_projection=False,
        fixed_point_stop=True,
    )

    assert projections == 2
    torch.testing.assert_close(
        result, torch.tensor([[1.0]], dtype=torch.float64), rtol=0, atol=0
    )


def test_quantease_strict_checks_the_complete_sweep(monkeypatch):
    weight = torch.tensor([[1.0, 1.2]], dtype=torch.float64)
    hessian = torch.eye(2, dtype=torch.float64)
    grid = _fixed_grid(1, 2)

    result, projections = _counted_solve(
        monkeypatch,
        weight,
        hessian,
        [grid],
        rounds=5,
        relax_projection=False,
        fixed_point_stop=True,
    )

    assert projections == 4
    torch.testing.assert_close(
        result, torch.tensor([[1.0, 1.0]], dtype=torch.float64), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("weight", "hessian", "rounds", "expected_projections"),
    [
        (
            torch.tensor([[1.2, 7.3, -0.5, 0.4]], dtype=torch.float64),
            torch.diag(torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float64)),
            6,
            8,
        ),
        (
            torch.tensor([[0.25, 0.75], [1.25, 1.75]], dtype=torch.float64),
            torch.tensor([[1.0, 0.5], [0.5, 1.0]], dtype=torch.float64),
            5,
            4,
        ),
    ],
)
def test_quantease_strict_fixed_point_covers_ties_dead_columns_and_tails(
    monkeypatch, weight, hessian, rounds, expected_projections
):
    rows, columns = weight.shape
    grid = _fixed_grid(
        rows,
        columns,
        scale_value=0.5,
        zero_value=0.0,
        maxq=4,
        lo=0,
        hi=4,
    )
    expected = _oracle_solve(
        weight, hessian, [grid], rounds=rounds, relax_projection=False
    )

    result, projections = _counted_solve(
        monkeypatch,
        weight,
        hessian,
        [grid],
        rounds=rounds,
        relax_projection=False,
        fixed_point_stop=True,
    )

    assert projections == expected_projections
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-12)


def test_quantease_strict_fixed_point_stops_each_row_chunk(monkeypatch):
    monkeypatch.setattr(quantease, "_SOLVER_CHUNK_ELEMENTS", 4)
    weight = torch.tensor(
        [[1.0, 1.2], [1.0, 1.2], [0.2, 0.2], [0.0, 0.0], [0.4, 0.4]],
        dtype=torch.float64,
    )
    hessian = torch.eye(2, dtype=torch.float64)
    grid = _fixed_grid(5, 2)
    expected = _oracle_solve(
        weight, hessian, [grid], rounds=5, relax_projection=False
    )

    result, projections = _counted_solve(
        monkeypatch,
        weight,
        hessian,
        [grid],
        rounds=5,
        relax_projection=False,
        fixed_point_stop=True,
    )

    # Three row chunks (2, 2, 1 rows), each stopping after two sweeps.
    assert projections == 3 * 2 * 2
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-12)


def test_quantease_relaxed_schedule_is_not_early_stopped(monkeypatch):
    weight = torch.tensor([[0.2]], dtype=torch.float64)
    hessian = torch.tensor([[1.0]], dtype=torch.float64)
    grid = _fixed_grid(1, 1)
    expected = _oracle_solve(
        weight, hessian, [grid], rounds=7, relax_projection=True
    )

    result, projections = _counted_solve(
        monkeypatch,
        weight,
        hessian,
        [grid],
        rounds=7,
        relax_projection=True,
        fixed_point_stop=True,
    )

    # Strict sweeps 3 and 6 are unchanged, but relaxed rules still follow.
    assert projections == 5
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-12)


def test_quantease_strict_slow_case_keeps_full_rounds(monkeypatch):
    torch.manual_seed(43)
    rows, columns = 8, 12
    x = torch.randn(256, columns, dtype=torch.float64)
    hessian = x.t() @ x + 0.5 * torch.eye(columns, dtype=torch.float64)

    weight = torch.randn(rows, columns, dtype=torch.float64)
    grid = _fixed_grid(
        rows,
        columns,
        scale_value=0.25,
        zero_value=8.0,
        maxq=15,
        lo=0,
        hi=15,
    )
    rounds = 4
    expected = _oracle_solve(
        weight, hessian, [grid], rounds=rounds, relax_projection=False
    )

    result, projections = _counted_solve(
        monkeypatch,
        weight,
        hessian,
        [grid],
        rounds=rounds,
        relax_projection=False,
        fixed_point_stop=True,
    )

    assert projections == rounds * columns
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("round_index", "rounds", "relaxed", "expected"),
    [
        (0, 4, True, False),
        (1, 4, True, True),
        (2, 4, True, False),
        (4, 6, True, True),
        (1, 2, True, False),
        (1, 4, False, False),
        (25, 30, True, True),
        (26, 30, True, False),
        (28, 30, True, False),
        (1, 0, True, False),
    ],
)
def test_quantease_relaxation_schedule(round_index, rounds, relaxed, expected):
    assert quantease_skips_projection(round_index, rounds, relaxed) is expected


def test_quantease_relaxed_projection_changes_result_and_final_is_feasible():
    weight = torch.tensor(
        [[0.8653099277716401, 0.2604923103919594, 0.8050278270130223]],
        dtype=torch.float64,
    )
    hessian = torch.tensor(
        [
            [0.9747923818186173, -0.6978239243100077, 1.0048525631235379],
            [-0.6978239243100077, 0.9042751734604504, -0.7927198866603855],
            [1.0048525631235379, -0.7927198866603855, 1.7553127316602184],
        ],
        dtype=torch.float64,
    )
    grid = _fixed_grid(1, 3)
    strict = quantease_solve(
        weight, hessian, [grid], rounds=4, relax_projection=False
    )
    relaxed = quantease_solve(
        weight, hessian, [grid], rounds=4, relax_projection=True
    )
    assert not torch.equal(strict, relaxed)
    codes = torch.round(relaxed / grid.scale) + grid.zero
    assert float(codes.min()) >= 0.0 and float(codes.max()) <= 1.0
    torch.testing.assert_close(
        relaxed, grid.scale * (codes - grid.zero), rtol=0, atol=1e-12
    )


def test_quantease_dead_and_near_zero_columns_stay_finite():
    hessian = torch.diag(torch.tensor([1.0, 0.0, 1e-30], dtype=torch.float64))
    weight = torch.tensor([[0.2, 7.3, -0.4]], dtype=torch.float64)

    grid = _fixed_grid(1, 3)
    result = quantease_solve(
        weight, hessian, [grid], rounds=2, relax_projection=False
    )
    assert torch.isfinite(result).all()
    # Dead columns take their own RTN projection instead of zeroing the weight.
    assert float(result[0, 1]) == pytest.approx(1.0)
    assert float(result[0, 0]) in (0.0, 1.0)
    assert float(result[0, 2]) in (0.0, 1.0)


def test_quantease_fixed_grid_scalar_rtn_control():
    weight = torch.tensor([[1.2]], dtype=torch.float64)
    hessian = torch.tensor([[1.0]], dtype=torch.float64)
    grid = _fixed_grid(1, 1)
    result = quantease_solve(
        weight, hessian, [grid], rounds=1, relax_projection=False
    )
    assert float(result.item()) == pytest.approx(1.0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_quantease_retains_small_residual_next_to_large_exact_weight(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    # The first column is exactly representable, but its large Gram product
    # can hide the correction from rounding column 1 down in the same sweep.
    x = torch.ones(1, 3)
    weight = torch.tensor([[2.0**26, 0.3, 0.4]])
    sigma = x.T @ x
    grids = [
        _grid(0, 1, scale=torch.tensor([[2.0**26]]), zero=torch.zeros(1, 1), maxq=1),
        _grid(1, 3, scale=torch.ones(1, 1), zero=torch.zeros(1, 1), maxq=1),
    ]
    expected = _oracle_solve(weight, sigma, grids, rounds=1, relax_projection=False)
    assert expected[0, 2] == 1
    actual = quantease_solve(
        weight.to(device), sigma.to(device), grids, rounds=1, relax_projection=False
    )
    torch.testing.assert_close(actual.cpu().double(), expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Quantizer integration
# ---------------------------------------------------------------------------


def _run_quantease(weight, x, qcfg):
    layer = _make_layer(weight)
    solver = QuantEase(layer, qcfg=qcfg)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    return solver, solver.quantize()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fixed_point_stop", [False, True])
def test_quantease_quantizer_output_and_rtn_bound(device, fixed_point_stop):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    torch.manual_seed(47)
    weight = (torch.randn(8, 16) * 0.5).to(device)
    x = torch.randn(32, 16, device=device)
    qcfg = QuantEaseConfig(
        bits=4,
        group_size=-1,
        sym=False,
        rounds=4,
        relax_projection=False,
        fixed_point_stop=fixed_point_stop,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )

    _, result = _run_quantease(weight, x, qcfg)
    quantized, scale, zero, g_idx, duration, avg_loss, damp, nsamples = result
    assert quantized.shape == weight.shape
    assert scale.shape == (8, 1)
    assert zero.shape == (8, 1)
    assert g_idx.shape == (16,)
    assert torch.equal(g_idx, torch.zeros_like(g_idx))
    assert math.isfinite(float(avg_loss))
    assert nsamples == 32
    assert damp == pytest.approx(0.0)

    codes = torch.round(quantized / scale) + zero
    assert float(codes.min()) >= 0.0
    assert float(codes.max()) <= 15.0
    torch.testing.assert_close(
        quantized, scale * (codes - zero), rtol=1e-5, atol=1e-5
    )

    hessian = 2.0 * (x.t() @ x) / x.shape[0]
    rtn = _rtn_projection(_make_layer(weight), qcfg)
    assert float(quantease_objective(weight, quantized, hessian)) <= float(
        quantease_objective(weight, rtn, hessian)
    ) + 1e-5
    token_error = x.double() @ (weight.double() - quantized.double()).T
    assert avg_loss == pytest.approx(token_error.square().sum().item() / nsamples, rel=1e-6)


def test_quantease_quantizer_passes_fixed_point_stop(monkeypatch):
    torch.manual_seed(51)
    weight = torch.randn(4, 8) * 0.5
    x = torch.randn(16, 8)
    qcfg = QuantEaseConfig(
        bits=4,
        group_size=-1,
        sym=False,
        rounds=3,
        relax_projection=False,
        fixed_point_stop=True,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )
    seen = []
    solve = quantease.quantease_solve

    def wrapped(*args, **kwargs):
        seen.append(kwargs["fixed_point_stop"])
        return solve(*args, **kwargs)

    monkeypatch.setattr(quantease, "quantease_solve", wrapped)
    _run_quantease(weight, x, qcfg)
    assert seen == [True]


@pytest.mark.parametrize("oom", [False, True])
def test_quantease_retries_only_allocation_failures(monkeypatch, oom):
    if oom and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    torch.manual_seed(79)
    weight = torch.randn(3, 8)
    x = torch.randn(16, 8)
    weight[:, 0] = 1000.0
    x[:, 0] = 0.0
    qcfg = QuantEaseConfig(
        group_size=4, rounds=3, desc_act=True, damp_percent=0.1, offload=OffloadConfig(enabled=False),
    )
    _, expected = _run_quantease(weight, x, qcfg)
    device = "cuda" if oom else "cpu"
    layer = _make_layer(weight.to(device))
    solver = QuantEase(layer, qcfg=qcfg)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x.to(device), None)

    calls = []
    solve = quantease.quantease_solve

    def fail_once(weight, *args, **kwargs):
        calls.append(weight.device.type)
        if len(calls) == 1:
            if oom:
                raise torch.OutOfMemoryError("injected allocation failure")
            raise RuntimeError("injected solver error")
        return solve(weight, *args, **kwargs)

    monkeypatch.setattr(quantease, "quantease_solve", fail_once)
    if oom:
        actual = solver.quantize()
        assert calls == ["cuda", "cpu"]
        assert actual[0].device == layer.weight.device
        for actual_tensor, expected_tensor in zip(actual[:4], expected[:4]):
            torch.testing.assert_close(actual_tensor.cpu(), expected_tensor, rtol=1e-6, atol=1e-6)
        assert actual[5] == pytest.approx(expected[5], rel=1e-6)
    else:
        with pytest.raises(RuntimeError, match="injected solver error"):
            solver.quantize()
        assert calls == ["cpu"]
    assert solver.H is None


def test_quantease_grouped_columns_map_to_group_grids():
    torch.manual_seed(49)
    weight = torch.randn(6, 8) * 0.5
    x = torch.randn(24, 8)
    qcfg = QuantEaseConfig(
        bits=4,
        group_size=4,
        sym=False,
        rounds=3,
        relax_projection=False,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )
    _, result = _run_quantease(weight, x, qcfg)
    quantized, scale, zero, g_idx = result[:4]
    assert scale.shape == (6, 2)
    assert zero.shape == (6, 2)
    assert g_idx.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]

    for column in range(8):
        group = int(g_idx[column].item())
        col_scale = scale[:, group : group + 1]
        col_zero = zero[:, group : group + 1]
        col_weight = quantized[:, column : column + 1]
        codes = torch.round(col_weight / col_scale) + col_zero
        assert float(codes.min()) >= 0.0
        assert float(codes.max()) <= 15.0
        torch.testing.assert_close(
            col_weight, col_scale * (codes - col_zero), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize(("device", "tied"), [("cpu", False), ("cpu", True), ("cuda", True)])
def test_quantease_desc_act_restores_g_idx_and_columns(device, tied):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    torch.manual_seed(53)
    weight = torch.randn(4, 8) * 0.5
    if tied:
        x = torch.diag(torch.tensor([1.0, 2.0] * 4))
        expected_g_idx = torch.tensor([1, 0] * 4, dtype=torch.int32)
    else:
        x = torch.randn(24, 8)
        x[:, 0] *= 8.0
        x[:, 5] *= 4.0
        column_order = sorted(range(x.shape[1]), key=lambda col: -x[:, col].square().sum().item())
        expected_g_idx = torch.empty(8, dtype=torch.int32)
        expected_g_idx[column_order] = torch.arange(8, dtype=torch.int32) // 4
    qcfg = QuantEaseConfig(
        bits=4,
        group_size=4,
        sym=False,
        desc_act=True,
        rounds=2,
        relax_projection=False,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )
    _, result = _run_quantease(weight.to(device), x.to(device), qcfg)
    quantized, scale, zero, g_idx = result[:4]

    assert torch.equal(g_idx.cpu(), expected_g_idx)

    for column, group in enumerate(expected_g_idx.tolist()):
        col_scale = scale[:, group : group + 1]
        col_zero = zero[:, group : group + 1]
        col_weight = quantized[:, column : column + 1]
        codes = torch.round(col_weight / col_scale) + col_zero
        torch.testing.assert_close(
            col_weight, col_scale * (codes - col_zero), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("rounds", [2.0, "2"])
def test_quantease_dynamic_rounds_reach_solver_as_integers(rounds):
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = QuantEaseConfig(group_size=-1, dynamic={"down_proj": {"rounds": rounds}})
    resolved = clone_gptq_config_for_module(config, "down_proj")
    weight = torch.tensor([[0.3, -0.7]])
    x = torch.eye(2).repeat(16, 1)
    _, result = _run_quantease(weight, x, resolved)
    _, control = _run_quantease(weight, x, QuantEaseConfig(group_size=-1, rounds=2))
    assert type(resolved.rounds) is int and resolved.rounds == 2
    torch.testing.assert_close(result[0], control[0], rtol=0, atol=0)
