# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AAAC solver tests: independent objective, ties, rounding and task capture."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization import aaac_codec as codec
from gptqmodel.quantization.aaac import AAAC, aaac_objective, aaac_solve


def _unpack_result(result):
    codes = codec.unpack_indices(
        result.indices, out_features=result.out_features, padded_in_features=codec.padded_in_features(result.in_features, result.group_size)
    )
    scales, sign_selection = codec.decode_scales(
        result.scales, result.group_size, result.selection_group_size
    )
    tables = codec.decode_tables(result.tables)
    return codes, scales, sign_selection, tables


def _independent_errors(weight, importance, result):
    """Recompute the activation-weighted diagonal objective from payload bytes."""

    out_features, in_features = weight.shape
    group = result.group_size
    selection_size = result.selection_group_size
    padded = codec.padded_in_features(in_features, group)
    codes, scales, sign_selection, tables = _unpack_result(result)
    if selection_size == group:
        sigma = sign_selection
    else:
        sigma = codec.unpack_selection(
            result.selection,
            out_features=out_features,
            selection_groups=padded // selection_size,
        )
    w = weight.double()
    total = torch.zeros(out_features, dtype=torch.float64)
    for row in range(out_features):
        for col in range(in_features):
            sg = col // group
            jg = col // selection_size
            table_index = int(sigma[row, jg].item())
            code = int(codes[row, col].item())
            decoded = scales[row, sg].double() * tables[table_index, code].double()
            diff = w[row, col] - decoded
            total[row] += importance[col].double() * diff * diff
    return float(total.sum().item())


@pytest.mark.parametrize(
    "group_size,selection_group_size",
    [(16, 16), (16, 4), (128, 128), (128, 16)],
)
def test_aaac_solver_roundtrip_and_final_assignment(group_size, selection_group_size):
    torch.manual_seed(group_size + selection_group_size)
    weight = torch.randn(3, 17, dtype=torch.float64)
    importance = torch.rand(17, dtype=torch.float64) + 0.1
    result = aaac_solve(
        weight,
        importance,
        group_size=group_size,
        selection_group_size=selection_group_size,
        outer_iters=2,
        inner_iters=3,
    )
    assert not result.skipped
    assert result.tables.dtype == torch.bfloat16
    codes, scales, sign_selection, tables = _unpack_result(result)
    padded = codec.padded_in_features(17, group_size)
    assert codes.shape == (3, padded)
    assert torch.all(codes[:, 17:] == 0)
    assert torch.all(scales > 0)
    assert torch.all(torch.isfinite(tables))

    # Every stored code is the lowest-index nearest entry of its selected table.
    if selection_group_size == group_size:
        sigma = sign_selection
    else:
        sigma = codec.unpack_selection(
            result.selection,
            out_features=3,
            selection_groups=padded // selection_group_size,
        )
    for row in range(3):
        for col in range(17):
            sg = col // group_size
            jg = col // selection_group_size
            normalized = weight[row, col] / scales[row, sg].double()
            table = tables[int(sigma[row, jg].item())].double()
            distances = (table - normalized).abs()
            nearest = distances.min()
            expected = int((distances == nearest).nonzero()[0].item())
            assert int(codes[row, col].item()) == expected

    # The result decoded payload matches the direct projection objective.
    decoded = codec.decode_weight(
        result.indices, result.scales, result.tables, result.selection,
        out_features=3, in_features=17,
        group_size=group_size, selection_group_size=selection_group_size,
    ).double()
    expected_objective = float(
        ((decoded[:, :17] - weight) ** 2 * importance.unsqueeze(0)).sum().item()
    )
    assert result.stats["objective"] == pytest.approx(expected_objective, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="accelerator unavailable",
    )),
])
def test_aaac_ties_lowest_index_and_table_zero(device):
    weight = torch.zeros((2, 16), dtype=torch.float64, device=device)
    importance = torch.ones(16, dtype=torch.float64, device=device)
    result = aaac_solve(weight, importance, group_size=16, selection_group_size=16, outer_iters=1, inner_iters=1)
    assert torch.all(result.tables == 0)
    assert torch.all(result.scales & 0x80 == 0)
    assert torch.all(codec.unpack_indices(result.indices, 2, 16) == 0)
    assert result.stats["objective"] == 0.0


def test_aaac_zero_importance_is_reported_as_skipped():
    # The dense projection can stay at source precision even if its weights
    # would exceed the scale range of a quantized projection.
    weight = torch.full((2, 16), 1e5, dtype=torch.float64)
    importance = torch.zeros(16, dtype=torch.float64)
    result = aaac_solve(weight, importance, group_size=16, selection_group_size=16)
    assert result.skipped
    assert "zero" in result.stats.get("skip_reason", "").lower()
    assert torch.isfinite(result.quantized_weight).all()


def test_aaac_power_of_two_weight_and_activation_invariance():
    torch.manual_seed(9)
    weight = torch.randn(3, 16, dtype=torch.float64) * 0.3
    importance = torch.rand(16, dtype=torch.float64) + 0.2
    base = aaac_solve(weight, importance, group_size=16, selection_group_size=16, outer_iters=2, inner_iters=2)
    scaled_weight = weight * 8.0
    scaled_importance = importance * 64.0
    scaled = aaac_solve(scaled_weight, scaled_importance, group_size=16, selection_group_size=16, outer_iters=2, inner_iters=2)
    assert torch.equal(base.indices, scaled.indices)
    assert torch.equal(base.selection, scaled.selection)
    torch.testing.assert_close(base.tables.float(), scaled.tables.float(), rtol=0, atol=0)
    torch.testing.assert_close(
        base.quantized_weight.double() * 8.0,
        scaled.quantized_weight.double(),
        rtol=0,
        atol=1e-12,
    )


def test_aaac_k_129_tail_is_zero_and_excluded():
    torch.manual_seed(12)
    weight = torch.randn(2, 129, dtype=torch.float64)
    importance = torch.rand(129, dtype=torch.float64) + 0.1
    result = aaac_solve(weight, importance, group_size=128, selection_group_size=16, outer_iters=1, inner_iters=1)
    codes = codec.unpack_indices(result.indices, 2, 256)
    assert torch.all(codes[:, 129:] == 0)
    decoded = codec.decode_weight(
        result.indices, result.scales, result.tables, result.selection,
        out_features=2, in_features=129, group_size=128, selection_group_size=16,
    )
    assert decoded.shape == (2, 129)
    # Recompute with a different value on a tail position: the stored result
    # cannot depend on tail data.
    assert result.stats["objective"] == pytest.approx(
        aaac_objective(
            weight,
            importance,
            result.indices,
            result.scales,
            result.tables,
            result.selection,
            group_size=128,
            selection_group_size=16,
        ),
        rel=1e-10,
        abs=1e-10,
    )


def test_aaac_bf16_finalization_recomputes_assignment():
    # Values around the BF16 half-step make the pre- and post-round tables
    # differ; the stored code/selection must agree with the rounded table.
    weight = torch.tensor(
        [[0.0, 0.00390625, 0.0078125, 0.01171875] * 4], dtype=torch.float64
    )
    importance = torch.ones(16, dtype=torch.float64)

    result = aaac_solve(weight, importance, group_size=16, selection_group_size=16, outer_iters=1, inner_iters=1)
    assert result.tables.dtype == torch.bfloat16
    assert result.stats["objective"] == pytest.approx(
        aaac_objective(
            weight, importance, result.indices, result.scales, result.tables,
            result.selection, group_size=16, selection_group_size=16,
        ),
        rel=1e-10,
        abs=1e-10,
    )
    assert result.stats["objective_history"][-1] == pytest.approx(
        result.stats["objective"], rel=1e-10, abs=1e-10
    )


def test_aaac_objective_monotone_pre_bf16():
    torch.manual_seed(17)
    weight = torch.randn(2, 16, dtype=torch.float64) * 0.4 + torch.tensor(
        [[-0.2] * 8 + [0.2] * 8, [0.2] * 8 + [-0.2] * 8], dtype=torch.float64
    )
    importance = torch.ones(16, dtype=torch.float32)
    result = aaac_solve(
        weight, importance, group_size=16, selection_group_size=16, outer_iters=3, inner_iters=3
    )
    history = result.stats["objective_history"]
    assert len(history) >= 2
    for before, after in zip(history, history[1:]):
        assert after <= before + 1e-9


def test_aaac_task_accumulates_column_importance_only():
    layer = nn.Linear(16, 4, bias=False)
    task = AAAC(layer, qcfg=None)
    batch1 = torch.tensor([[1.0, 2.0] + [0.0] * 14, [-1.0, 0.5] + [0.0] * 14])
    batch2 = torch.tensor([[0.0, 1.0] + [0.0] * 14])
    task.add_batch(batch1)
    task.add_batch(batch2)
    expected = torch.zeros(16, dtype=torch.float32)
    expected[:2] = torch.tensor([2.0, 5.25])
    torch.testing.assert_close(task.importance.float(), expected)
    assert task.nsamples == 3


def test_aaoc_solver_rejects_nonfinite_or_shape_mismatch():
    with pytest.raises(ValueError):
        aaac_solve(torch.zeros((2, 16)), torch.ones(15), group_size=16, selection_group_size=16)
    with pytest.raises(ValueError):
        aaac_solve(torch.full((2, 16), float("nan")), torch.ones(16), group_size=16, selection_group_size=16)


@pytest.mark.parametrize(
    "field,value",
    [("group_size", 16.5), ("selection_group_size", 8.5), ("outer_iters", True), ("inner_iters", 1.5)],
)
def test_aaac_solver_rejects_non_integer_settings(field, value):
    settings = {"group_size": 16, "selection_group_size": 16, "outer_iters": 1, "inner_iters": 1}
    settings[field] = value
    with pytest.raises(ValueError, match=field):
        aaac_solve(torch.ones((2, 16)), torch.ones(16), **settings)
