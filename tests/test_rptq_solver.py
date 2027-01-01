# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""RPTQ clustering, solver, and Hessian capture tests against scalar oracles."""

from __future__ import annotations

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import RPTQConfig
from gptqmodel.quantization.rptq import (
    RPTQ,
    cluster_channels,
    decode_result_weight,
    solve_rptq_weight,
    unpack_weight_codes,
)


SCALE_FLOOR = 1e-4
SCALE_CEIL = 1e4
ZERO_BUDGET = 10000.0


def _round_fp16(value: float) -> float:
    return float(
        torch.tensor([float(value)], dtype=torch.float64).to(torch.float16).item()
    )


def _oracle_affine(low: float, high: float, bits: int, *, activation: bool = False):
    if activation and bits == 16:
        return 1.0, 0
    if high == low:
        raw = max(abs(low), SCALE_FLOOR) / float(1 << (bits - 1))
    else:
        span = (high - low) / float(1 << bits)
        offset = abs((low + high) * 0.5) / (ZERO_BUDGET * 0.999)
        raw = max(span, offset)
    raw = min(max(raw, SCALE_FLOOR), SCALE_CEIL)
    scale = _round_fp16(raw)
    zero = -int(round((low + high) / (2.0 * scale)))
    return scale, zero


def _oracle_affine_with_zero(low: float, high: float, bits: int):
    low = min(low, 0.0)
    high = max(high, 0.0)
    steps = (1 << bits) - 1
    if high == low:
        scale = max(abs(low), SCALE_FLOOR) / float(1 << (bits - 1))
    else:
        scale = (high - low) / steps
    scale = min(max(scale, SCALE_FLOOR), SCALE_CEIL)
    scale = _round_fp16(scale)
    zero = -(1 << (bits - 1)) - int(round(low / scale))
    return scale, zero


def _oracle_quantize(value: float, scale: float, zero: int, bits: int) -> int:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    code = int(round(value / scale)) + zero
    return max(lo, min(hi, code))


def _oracle_pack(codes, bits):
    rows, columns = codes.shape
    stride = (columns * bits + 7) // 8
    out = bytearray(rows * stride)
    offset = 1 << (bits - 1)
    for row in range(rows):
        for column in range(columns):
            unsigned = int(codes[row, column]) + offset
            for bit in range(bits):
                position = column * bits + bit
                if (unsigned >> bit) & 1:
                    out[row * stride + position // 8] |= 1 << (position % 8)
    return [
        list(out[row * stride : (row + 1) * stride]) for row in range(rows)
    ]


def _oracle_gptq_row(work_row, factor, bounds, bits, dead_mask, blocksize):
    """Scalar GPTQ row oracle: refit the affine grid at each cluster entry."""

    rows, columns = work_row.shape
    assert rows == 1
    clusters = len(bounds) - 1
    codes = torch.zeros(columns, dtype=torch.int64)
    scales = [0.0] * clusters
    zeros = [0] * clusters
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    for cluster in range(clusters):
        start, stop = bounds[cluster], bounds[cluster + 1]
        segment = work_row[0, start:stop]
        if dead_mask is not None and bool(dead_mask[start:stop].any()):
            scale, zero = _oracle_affine_with_zero(
                float(segment.min()), float(segment.max()), bits
            )
        else:
            scale, zero = _oracle_affine(
                float(segment.min()), float(segment.max()), bits
            )
        scales[cluster] = scale
        zeros[cluster] = zero
        for block_start in range(start, stop, blocksize):
            block_stop = min(block_start + blocksize, stop)
            count = block_stop - block_start
            block_weight = work_row[:, block_start:block_stop].clone()
            block_error = torch.zeros_like(block_weight)
            block_factor = factor[block_start:block_stop, block_start:block_stop]
            for local in range(count):
                column = block_start + local
                w = float(block_weight[0, local])
                code = int(round(w / scale)) + zero
                code = max(lo, min(hi, code))
                codes[column] = code
                value = scale * (code - zero)
                error = w - value
                delta = error / float(block_factor[local, local])
                block_error[0, local] = delta
                if local + 1 < count:
                    block_weight[0, local + 1 :] -= (
                        delta * block_factor[local, local + 1 :]
                    )
            if block_stop < columns:
                work_row[:, block_stop:] -= block_error @ factor[
                    block_start:block_stop, block_stop:
                ]
    return codes, scales, zeros


def _oracle_factor(hessian, damping):
    hessian_work = hessian.clone()
    damp_diag = hessian_work.diagonal().mean()
    hessian_work.diagonal().add_(damping * damp_diag)
    return torch.linalg.cholesky(torch.linalg.inv(hessian_work), upper=True)


def _oracle_solve(
    weight,
    hessian,
    channel_min,
    channel_max,
    *,
    bits,
    activation_bits,
    clusters,
    solver,
    hessian_mode,
    damping,
    blocksize,
):
    plan = cluster_channels(channel_min, channel_max, clusters)
    perm = plan.perm
    bounds = plan.bounds.tolist()
    work = weight.double()[:, perm]
    rows, columns = work.shape
    scales = [[0.0] * clusters for _ in range(rows)]
    zeros = [[0] * clusters for _ in range(rows)]

    hessian_perm = None
    dead_mask = torch.zeros(columns, dtype=torch.bool)
    if solver == "gptq":
        hessian_perm = hessian.double()[perm][:, perm].clone()
        if hessian_mode == "full":
            diag = hessian_perm.diagonal()
            dead = diag == 0
            if bool(dead.any()):
                dead_mask = dead
                diag[dead] = 1.0
                work[:, dead] = 0.0
        else:
            for cluster in range(clusters):
                start, stop = bounds[cluster], bounds[cluster + 1]
                sub = hessian_perm[start:stop, start:stop]
                diag = sub.diagonal()
                dead = diag == 0
                if bool(dead.any()):
                    dead_mask[start:stop] = dead
                    sub.diagonal()[dead] = 1.0
                    work[:, start:stop] = work[:, start:stop].masked_fill(
                        dead.unsqueeze(0), 0.0
                    )

    if solver == "rtn":
        for cluster in range(clusters):
            start, stop = bounds[cluster], bounds[cluster + 1]
            for row in range(rows):
                segment = work[row, start:stop]
                scale, zero = _oracle_affine(
                    float(segment.min()), float(segment.max()), bits
                )
                scales[row][cluster] = scale
                zeros[row][cluster] = zero
        codes_perm = torch.empty((rows, columns), dtype=torch.int64)
        for cluster in range(clusters):
            start, stop = bounds[cluster], bounds[cluster + 1]
            for row in range(rows):
                for col in range(start, stop):
                    codes_perm[row, col] = _oracle_quantize(
                        float(work[row, col]),
                        scales[row][cluster],
                        zeros[row][cluster],
                        bits,
                    )
    elif hessian_mode == "full":
        factor = _oracle_factor(hessian_perm, damping)
        codes_perm = torch.empty((rows, columns), dtype=torch.int64)
        for row in range(rows):
            work_row = work[row : row + 1].clone()
            codes, row_scales, row_zeros = _oracle_gptq_row(
                work_row, factor, bounds, bits, dead_mask, blocksize
            )
            codes_perm[row] = codes
            scales[row] = row_scales
            zeros[row] = row_zeros
    else:
        codes_perm = torch.empty((rows, columns), dtype=torch.int64)
        for cluster in range(clusters):
            start, stop = bounds[cluster], bounds[cluster + 1]
            sub_hessian = hessian_perm[start:stop, start:stop].clone()
            factor = _oracle_factor(sub_hessian, damping)
            width = stop - start
            for row in range(rows):
                work_row = work[row : row + 1, start:stop].clone()
                codes, row_scales, row_zeros = _oracle_gptq_row(
                    work_row,
                    factor,
                    [0, width],
                    bits,
                    dead_mask[start:stop],
                    blocksize,
                )
                codes_perm[row, start:stop] = codes
                scales[row][cluster] = row_scales[0]
                zeros[row][cluster] = row_zeros[0]

    decoded_perm = torch.empty((rows, columns), dtype=torch.float64)
    for cluster in range(clusters):
        start, stop = bounds[cluster], bounds[cluster + 1]
        for row in range(rows):
            scale = scales[row][cluster]
            zero = zeros[row][cluster]
            decoded_perm[row, start:stop] = scale * (
                codes_perm[row, start:stop].double() - zero
            )
    decoded = torch.empty_like(decoded_perm)
    decoded[:, perm] = decoded_perm

    act_scales = []
    act_zeros = []
    for cluster in range(clusters):
        start, stop = bounds[cluster], bounds[cluster + 1]
        if activation_bits == 16:
            act_scales.append(1.0)
            act_zeros.append(0)
        else:
            low = float(channel_min[perm[start:stop]].min())
            high = float(channel_max[perm[start:stop]].max())
            scale, zero = _oracle_affine(low, high, activation_bits, activation=True)
            act_scales.append(scale)
            act_zeros.append(zero)

    return {
        "perm": perm,
        "bounds": plan.bounds,
        "codes_perm": codes_perm,
        "scales": scales,
        "zeros": zeros,
        "quantized_weight": decoded,
        "act_scales": act_scales,
        "act_zeros": act_zeros,
    }


def _cluster_labels(plan, width):
    labels = torch.empty(width, dtype=torch.int64)
    cluster_of_new = []
    for cluster in range(len(plan.bounds) - 1):
        cluster_of_new.extend(
            [cluster] * int(plan.bounds[cluster + 1] - plan.bounds[cluster])
        )
    for new_index, old_index in enumerate(plan.perm.tolist()):
        labels[old_index] = cluster_of_new[new_index]
    return labels


def test_cluster_channels_is_deterministic_bijection_and_canonical():
    channel_min = torch.tensor([-3.0, -3.0, -1.0, 0.0, 2.0, 2.0, 5.0, -1.0])
    channel_max = torch.tensor([1.0, 1.0, 0.0, 0.0, 4.0, 4.0, 8.0, 0.0])
    first = cluster_channels(channel_min, channel_max, 4, iters=25, seed=7)
    second = cluster_channels(channel_min, channel_max, 4, iters=25, seed=7)
    assert torch.equal(first.perm, second.perm)
    assert torch.equal(first.bounds, second.bounds)
    assert first.iterations == second.iterations
    assert int(first.bounds[0]) == 0
    assert int(first.bounds[-1]) == channel_min.numel()
    assert bool((first.bounds[1:] > first.bounds[:-1]).all())
    for cluster in range(len(first.bounds) - 1):
        start = int(first.bounds[cluster])
        stop = int(first.bounds[cluster + 1])
        segment = first.perm[start:stop].tolist()
        assert segment == sorted(segment)
    labels = _cluster_labels(first, channel_min.numel())
    seen = []
    for label in labels.tolist():
        if label not in seen:
            seen.append(label)
    assert seen == list(range(4))


def test_cluster_channels_all_equal_is_balanced_and_stable():
    features = torch.full((9,), 2.5)
    plan = cluster_channels(features, features, 4)
    assert plan.perm.tolist() == list(range(9))
    assert plan.bounds.tolist() == [0, 3, 5, 7, 9]
    assert plan.iterations == 0


def test_cluster_channels_rejects_bad_inputs():
    values = torch.arange(4, dtype=torch.float32)
    with pytest.raises(ValueError, match="cannot exceed"):
        cluster_channels(values, values + 1, 5)
    with pytest.raises(ValueError, match="positive integer"):
        cluster_channels(values, values + 1, 0)
    with pytest.raises(ValueError, match="finite"):
        cluster_channels(values, torch.tensor([1.0, float("nan"), 3.0, 4.0]), 2)
    with pytest.raises(ValueError, match="maximum"):
        cluster_channels(values, values - 1, 2)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_cluster_channels_cpu_cuda_inputs_match(device):
    channel_min = torch.tensor(
        [-3.0, -3.0, -1.0, 0.0, 2.0, 2.0, 5.0, -1.0], device=device
    )
    channel_max = torch.tensor(
        [1.0, 1.0, 0.0, 0.0, 4.0, 4.0, 8.0, 0.0], device=device
    )
    plan = cluster_channels(channel_min, channel_max, 4, seed=11)
    reference = cluster_channels(channel_min.cpu(), channel_max.cpu(), 4, seed=11)
    assert plan.perm.device.type == "cpu"
    assert torch.equal(plan.perm, reference.perm)
    assert torch.equal(plan.bounds, reference.bounds)


def test_cluster_channels_empty_clusters_are_reassigned():
    features = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [2.0, 2.0]]
    )
    plan = cluster_channels(features[:, 0], features[:, 1], 4, iters=10)
    sizes = plan.bounds[1:] - plan.bounds[:-1]
    assert len(sizes) == 4
    assert bool((sizes > 0).all())
    assert int(sizes.sum()) == 6
    assert sorted(plan.perm.tolist()) == list(range(6))


@pytest.mark.parametrize("solver", ["rtn", "gptq"])
@pytest.mark.parametrize("hessian_mode", ["full", "block"])
def test_solve_matches_independent_fp64_oracle(solver, hessian_mode):
    torch.manual_seed(19)
    rows, columns = 3, 12
    weight = torch.randn(rows, columns, dtype=torch.float64)
    rows_x = torch.randn(24, columns, dtype=torch.float64)
    hessian = rows_x.T @ rows_x
    channel_min = rows_x.min(dim=0).values
    channel_max = rows_x.max(dim=0).values
    result = solve_rptq_weight(
        weight,
        hessian,
        channel_min,
        channel_max,
        bits=4,
        activation_bits=4,
        activation_dynamic=False,
        clusters=3,
        solver=solver,
        hessian_mode=hessian_mode,
        damping=0.01,
        damp_auto_increment=0.0,
        blocksize=5,
        cluster_iters=25,
        cluster_seed=0,
    )
    oracle = _oracle_solve(
        weight,
        hessian,
        channel_min,
        channel_max,
        bits=4,
        activation_bits=4,
        clusters=3,
        solver=solver,
        hessian_mode=hessian_mode,
        damping=0.01,
        blocksize=5,
    )
    assert torch.equal(result.perm.long(), oracle["perm"])
    assert torch.equal(result.bounds.long(), oracle["bounds"])
    assert result.scales.tolist() == [
        [torch.tensor(scale, dtype=torch.float16).item() for scale in row]
        for row in oracle["scales"]
    ]
    assert result.zeros.tolist() == oracle["zeros"]
    assert result.act_scales.tolist() == [
        torch.tensor(scale, dtype=torch.float16).item()
        for scale in oracle["act_scales"]
    ]
    assert result.act_zeros.tolist() == oracle["act_zeros"]
    assert result.codes.tolist() == _oracle_pack(oracle["codes_perm"], 4)
    torch.testing.assert_close(
        result.quantized_weight,
        oracle["quantized_weight"],
        rtol=0,
        atol=1e-10,
    )
    assert result.stats["solver"] == solver
    assert result.stats["hessian_mode"] == (
        "none" if solver == "rtn" else hessian_mode
    )


def test_full_and_block_hessians_are_distinct():
    torch.manual_seed(5)
    columns = 12
    x = torch.randn(16, columns, dtype=torch.float64)
    hessian = x.T @ x
    weight = torch.randn(4, columns, dtype=torch.float64)
    channel_min = x.min(dim=0).values
    channel_max = x.max(dim=0).values
    common = {
        "bits": 4,
        "activation_bits": 16,
        "clusters": 4,
        "solver": "gptq",
        "damping": 0.0,
        "damp_auto_increment": 0.0,
        "blocksize": 5,
    }
    full = solve_rptq_weight(
        weight, hessian, channel_min, channel_max, hessian_mode="full", **common
    )
    block = solve_rptq_weight(
        weight, hessian, channel_min, channel_max, hessian_mode="block", **common
    )
    assert full.stats["hessian_mode"] == "full"
    assert block.stats["hessian_mode"] == "block"
    assert not torch.equal(full.quantized_weight, block.quantized_weight)


def test_dead_column_is_neutralized_before_grid_fit():
    weight = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
    hessian = torch.diag(
        torch.tensor([0.0, 1.0, 4.0, 9.0], dtype=torch.float64)
    )
    channel_min = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float64)

    result = solve_rptq_weight(
        weight,
        hessian,
        channel_min,
        -channel_min,
        bits=4,
        activation_bits=16,
        clusters=2,
        solver="gptq",
        hessian_mode="full",
        damping=0.0,
        damp_auto_increment=0.0,
        blocksize=4,
    )
    assert result.stats["dead_columns"] == 1
    oracle = _oracle_solve(
        weight,
        hessian,
        channel_min,
        -channel_min,
        bits=4,
        activation_bits=16,
        clusters=2,
        solver="gptq",
        hessian_mode="full",
        damping=0.0,
        blocksize=4,
    )
    torch.testing.assert_close(
        result.quantized_weight,
        oracle["quantized_weight"],
        rtol=0,
        atol=1e-10,
    )


def test_dead_column_decodes_exact_zero_in_negative_cluster():
    weight = torch.tensor([[-10.0, -8.0, -6.0, -5.0]], dtype=torch.float64)
    hessian = torch.diag(torch.tensor([0.0, 1.0, 4.0, 9.0], dtype=torch.float64))
    channel_min = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float64)

    result = solve_rptq_weight(
        weight,
        hessian,
        channel_min,
        -channel_min,
        bits=4,
        activation_bits=16,
        clusters=1,
        solver="gptq",
        hessian_mode="full",
        damping=0.0,
        damp_auto_increment=0.0,
        blocksize=4,
    )

    assert result.stats["dead_columns"] == 1
    assert float(result.quantized_weight[0, 0]) == 0.0
    decoded = decode_result_weight(result, dtype=torch.float64)
    assert float(decoded[0, 0]) == 0.0
    # Live columns stay close to the source weights.
    torch.testing.assert_close(
        decoded[0, 1:], weight[0, 1:], atol=0.25, rtol=0.05
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_add_batch_channel_stats_merge_across_devices():
    layer = torch.nn.Linear(4, 2, bias=False)
    task = RPTQ(layer, qcfg=RPTQConfig(offload=OffloadConfig(enabled=False)))
    first = torch.tensor([[1.0, -2.0, 3.0, -4.0], [2.0, -1.0, 4.0, -3.0]])
    second = torch.tensor([[-5.0, 6.0, -7.0, 8.0]])
    task.add_batch(first)
    task.add_batch(second.cuda())

    expected_min = torch.minimum(first.amin(dim=0), second.amin(dim=0))
    expected_max = torch.maximum(first.amax(dim=0), second.amax(dim=0))
    torch.testing.assert_close(task._channel_min, expected_min, rtol=0, atol=0)
    torch.testing.assert_close(task._channel_max, expected_max, rtol=0, atol=0)
    assert task.nsamples == 3


def test_cholesky_failure_is_explicit_not_rtn():
    weight = torch.ones((2, 2), dtype=torch.float64)
    hessian = torch.tensor(
        [[1.0, -10.0], [-10.0, 1.0]], dtype=torch.float64
    )
    channel_min = torch.tensor([-1.0, -1.0], dtype=torch.float64)
    channel_max = torch.tensor([1.0, 1.0], dtype=torch.float64)
    with pytest.raises(RuntimeError, match="factorization failed"):
        solve_rptq_weight(
            weight,
            hessian,
            channel_min,
            channel_max,
            bits=4,
            activation_bits=16,
            clusters=1,
            solver="gptq",
            hessian_mode="full",
            damping=0.0,
            damp_auto_increment=0.0,
            blocksize=2,
        )


def test_solve_rejects_invalid_inputs():
    weight = torch.ones((2, 2), dtype=torch.float64)
    hessian = torch.eye(2, dtype=torch.float64)
    channel_min = torch.tensor([-1.0, -1.0], dtype=torch.float64)
    channel_max = torch.tensor([1.0, 1.0], dtype=torch.float64)
    base = {
        "bits": 4,
        "activation_bits": 16,
        "clusters": 2,
        "solver": "gptq",
        "hessian_mode": "full",
        "damping": 0.01,
        "damp_auto_increment": 0.0,
        "blocksize": 2,
    }
    cases = [
        ("weight", torch.full((2, 2), float("nan")), "non-finite"),
        ("hessian", torch.full((2, 2), float("inf")), "non-finite"),
        ("channel_min", torch.tensor([float("nan"), -1.0]), "finite"),
        ("damping", float("nan"), "damping"),
        ("damp_auto_increment", float("inf"), "damp_auto"),
        ("blocksize", 0, "blocksize"),
        ("bits", 5, "bits must be"),
        ("bits", True, "bits must be"),
        ("activation_bits", 2, "activation_bits"),
        ("solver", "awq", "solver"),
        ("hessian_mode", "row", "hessian_mode"),
        ("hessian", torch.eye(3, dtype=torch.float64), "Hessian must have shape"),
    ]
    for key, value, match in cases:
        kwargs = dict(base)
        kwargs[key] = value
        args = {
            "weight": weight,
            "hessian": hessian,
            "channel_min": channel_min,
            "channel_max": channel_max,
        }
        args.update({k: kwargs.pop(k) for k in ("weight", "hessian", "channel_min", "channel_max") if k in kwargs})
        with pytest.raises(ValueError, match=match):
            solve_rptq_weight(
                args["weight"],
                args["hessian"],
                args["channel_min"],
                args["channel_max"],
                **kwargs,
            )
    with pytest.raises(ValueError, match="requires a calibration Hessian"):
        solve_rptq_weight(
            weight,
            None,
            channel_min,
            channel_max,
            **base,
        )


def test_result_decode_helper_matches_solver_output():
    torch.manual_seed(23)
    weight = torch.randn(3, 8, dtype=torch.float64)
    channel_min = torch.tensor(
        [-2.0, -2.0, -2.3, -2.7, 2.0, 2.1, 2.4, 2.5], dtype=torch.float64
    )
    channel_max = torch.tensor(
        [2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.5], dtype=torch.float64
    )
    result = solve_rptq_weight(
        weight,
        None,
        channel_min,
        channel_max,
        bits=4,
        activation_bits=4,
        clusters=2,
        solver="rtn",
    )
    decoded = decode_result_weight(result, dtype=torch.float64)
    torch.testing.assert_close(decoded, result.quantized_weight.double(), rtol=0, atol=0)
    codes = unpack_weight_codes(result)
    assert codes.shape == (3, 8)
    assert codes.dtype == torch.int32


def _task_config(**kwargs):
    options = {
        "bits": 4,
        "activation_bits": 16,
        "clusters": 2,
        "offload": OffloadConfig(enabled=False),
    }
    options.update(kwargs)
    return RPTQConfig(**options)


def test_task_hessian_normalization_row_weights_and_resume():
    linear = torch.nn.Linear(4, 2, bias=False)
    task = RPTQ(linear, _task_config())
    rows = torch.tensor(
        [[1.0, 2.0, -1.0, 0.5], [0.5, -1.0, 2.0, 1.0]], dtype=torch.float32
    )
    weights = torch.tensor([1.0, 4.0], dtype=torch.float32)
    task.add_batch(rows, row_weights=weights)
    scaled = rows.double() * weights.double().sqrt().unsqueeze(1)
    raw = scaled.T @ scaled
    expected = (2.0 / rows.shape[0]) * raw
    first = task.materialize_hessian()
    torch.testing.assert_close(
        first, expected.float(), rtol=1e-5, atol=1e-5
    )
    prior = first.clone()

    next_rows = torch.tensor([[1.0, -1.0, 0.5, 2.0]], dtype=torch.float32)
    task.add_batch(next_rows)
    combined = (2.0 / (rows.shape[0] + next_rows.shape[0])) * (
        raw + next_rows.double().T @ next_rows.double()
    )
    second = task.materialize_hessian()
    torch.testing.assert_close(
        second, combined.float(), rtol=1e-5, atol=1e-5
    )
    assert torch.equal(first, prior)
    assert task.nsamples == 3
    torch.testing.assert_close(
        task.materialize_hessian(), second, rtol=0, atol=0
    )


def test_task_adopts_hessian_and_channel_stats():
    leader = RPTQ(torch.nn.Linear(4, 2, bias=False), _task_config())
    follower = RPTQ(torch.nn.Linear(4, 2, bias=False), _task_config())
    rows_a = torch.tensor(
        [[1.0, 2.0, -1.0, 0.5], [0.5, -1.0, 2.2, 1.0]], dtype=torch.float32
    )
    rows_b = torch.tensor([[3.0, 1.0, 0.0, -2.0]], dtype=torch.float32)
    leader.add_batch(rows_a)
    follower.add_batch(rows_b)
    leader_hessian = leader.materialize_hessian()
    follower.adopt_hessian_from(leader)
    torch.testing.assert_close(
        follower.materialize_hessian(), leader_hessian, rtol=0, atol=0
    )
    assert follower.nsamples == leader.nsamples == 2
    assert torch.equal(follower._channel_min, leader._channel_min)
    assert torch.equal(follower._channel_max, leader._channel_max)

    mismatch = RPTQ(torch.nn.Linear(5, 2, bias=False), _task_config())
    with pytest.raises(ValueError, match="cannot share calibration statistics"):
        mismatch.adopt_hessian_from(leader)


def test_task_fallback_without_samples_is_finite_rtn():
    linear = torch.nn.Linear(8, 4, bias=False)
    task = RPTQ(linear, _task_config(bits=4, activation_bits=4, clusters=4))
    result, duration, loss = task.quantize()
    assert result.stats["fallback"] is True
    assert result.stats["solver"] == "rtn"
    assert result.stats["nsamples"] == 0
    assert duration >= 0
    assert loss >= 0
    assert torch.isfinite(result.quantized_weight).all()
    assert torch.isfinite(result.scales).all()
    assert torch.isfinite(result.act_scales).all()
    assert result.quantized_weight.shape == (4, 8)
    assert result.clusters == 4


def test_task_add_batch_validates_inputs():
    linear = torch.nn.Linear(4, 2, bias=False)
    task = RPTQ(linear, _task_config())
    with pytest.raises(ValueError, match="input features"):
        task.add_batch(torch.ones(2, 3))
    with pytest.raises(ValueError, match="non-finite"):
        task.add_batch(torch.tensor([[float("nan"), 0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="row_weights"):
        task.add_batch(torch.ones(2, 4), row_weights=torch.ones(3))
    with pytest.raises(ValueError, match="row_weights"):
        task.add_batch(torch.ones(2, 4), row_weights=torch.tensor([1.0, -1.0]))
    assert task.nsamples == 0
    assert task.fwd_counter == 0
    task.add_batch(torch.empty(0, 4))
    assert task.nsamples == 0
    assert task.fwd_counter == 0


def test_task_quantize_and_free_release_hessian_state():
    linear = torch.nn.Linear(8, 4, bias=True)
    task = RPTQ(linear, _task_config(bits=4, activation_bits=16, clusters=2))
    inputs = torch.randn(12, 8)
    task.add_batch(inputs)
    result, _, _ = task.quantize()
    assert result.quantized_weight.shape == (4, 8)
    assert result.quantized_weight.dtype == linear.weight.dtype
    assert task.H2 is not None
    task.free()
    assert task.H2 is None
    assert task._channel_min is None
    assert task._channel_max is None


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_dynamic_activations_do_not_require_a_storable_static_grid(device):
    linear = torch.nn.Linear(4, 2, device=device)
    # The runtime derives its grid in FP32. A static grid for this offset
    # would require a zero point outside INT16, even at the largest scale.
    rows = torch.tensor([[4e8, 4e8, 4e8, 4e8]], device=device)
    dynamic = RPTQ(linear, _task_config(solver="rtn", activation_bits=4, clusters=1))
    dynamic.add_batch(rows)
    result, _, _ = dynamic.quantize()
    assert torch.equal(result.act_scales, torch.ones(1, dtype=torch.float16))
    assert torch.equal(result.act_zeros, torch.zeros(1, dtype=torch.int16))

    static = RPTQ(
        linear, _task_config(solver="rtn", activation_bits=4, activation_dynamic=False, clusters=1)
    )
    static.add_batch(rows)
    with pytest.raises(ValueError, match="INT16 range"):
        static.quantize()
