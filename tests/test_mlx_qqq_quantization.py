# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent Torch-oracle checks for native MLX QQQ quantization."""

import sys
from decimal import ROUND_FLOOR, Decimal, localcontext

import numpy as np
import pytest
import torch

from tests.qwen38_27b_shapes import QWEN38_27B_PROJECTIONS


if sys.platform != "darwin":
    pytest.skip("Metal kernels require macOS", allow_module_level=True)

mx = pytest.importorskip("mlx.core")

from gptqmodel.quantization.mlx_qqq import (  # noqa: E402
    qqq_quantize_weight_mlx,
    qqq_quantize_weight_mlx_with_loss,
)


def _params(group, group_size):
    minimum = torch.minimum(group.amin(dim=1), torch.zeros(group.shape[0]))
    maximum = torch.maximum(group.amax(dim=1), torch.zeros(group.shape[0]))
    maximum = torch.maximum(minimum.abs(), maximum)
    minimum = -maximum
    empty = (minimum == 0) & (maximum == 0)
    minimum = torch.where(empty, -1, minimum)
    maximum = torch.where(empty, 1, maximum)
    if group_size == -1:
        return maximum / 7, torch.zeros_like(maximum)
    return (maximum - minimum) / 15, torch.full_like(maximum, 8)


def _torch_oracle(source, factor, group_size, *, return_loss=False):
    weight = torch.from_numpy(source.copy())
    hinv = torch.from_numpy(factor.copy())
    rows, columns = weight.shape
    result = torch.empty_like(weight)
    fixed = _params(weight, -1) if group_size == -1 else None
    scales, zeros = [], []
    loss = torch.zeros((), dtype=torch.float32)
    block = 128 if group_size == -1 else group_size
    for start in range(0, columns, block):
        end = min(start + block, columns)
        scale, zero = fixed if fixed is not None else _params(weight[:, start:end], 128)
        if fixed is None:
            scales.append(scale[:, None])
            zeros.append(zero[:, None])
        errors = torch.empty((rows, end - start), dtype=torch.float32)
        for column in range(start, end):
            value = weight[:, column].clone()
            lower, upper = (-7, 7) if group_size == -1 else (0, 15)
            code = (torch.round(value / scale) + zero).clamp(lower, upper)
            q = scale * (code - zero)
            result[:, column] = q
            error = (value - q) / hinv[column, column]
            loss += torch.sum(error * error) / 2
            errors[:, column - start] = error
            weight[:, column:end] -= error[:, None] * hinv[column, column:end]
        if end < columns:
            weight[:, end:] -= errors @ hinv[start:end, end:]
    if fixed is not None:
        scale, zero = fixed
        quantized_out = result.numpy()
        scales_out = scale[:, None].numpy()
        zeros_out = zero[:, None].numpy()
        scale_extra_out = None
    else:
        quantized_out = result.numpy()
        scales_out = torch.cat(scales, axis=1).numpy()
        zeros_out = torch.cat(zeros, axis=1).numpy()
        # The INT8 export range is fitted to the reconstructed weights.
        bound = result.abs().amax(dim=1, keepdim=True)
        scale_extra_out = (torch.where(bound == 0, 1, bound) / 127).numpy()
    loss_out = loss.numpy() if return_loss else None
    return quantized_out, scales_out, zeros_out, scale_extra_out, loss_out


def _observe(weight, factor, group_size, *, return_loss=False):
    function = (
        qqq_quantize_weight_mlx_with_loss
        if return_loss
        else qqq_quantize_weight_mlx
    )
    result = function(
        weight,
        mx.array(factor),
        group_size=group_size,
    )
    if not return_loss:
        quantized, scales, zeros, scale_extra = result
        result = quantized, scales, zeros, scale_extra, None
    return tuple(
        None if value is None else np.asarray(value)
        for value in result
    )


def _codes(result, group_size):
    quantized, scales, zeros, _ = result[:4]
    repeats = quantized.shape[1] if group_size == -1 else 128
    return np.rint(
        quantized / np.repeat(scales, repeats, axis=1)
        + np.repeat(zeros, repeats, axis=1)
    ).astype(np.int8)


@pytest.mark.parametrize("group_size", [-1, 128])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_qqq_rounding_boundaries_and_casts(group_size, dtype):
    source = torch.zeros((4, 256), dtype=torch.float32)
    source[:, 0] = -1
    source[:, 1] = 1
    step = torch.tensor(1 / 7 if group_size == -1 else 2 / 15)
    half = torch.arange(-8, 9, dtype=torch.float32) * step + step / 2
    source[1:, 2:19] = torch.nextafter(half, torch.full_like(half, -float("inf")))
    source[1:, 19:36] = half
    source[1:, 36:53] = torch.nextafter(half, torch.full_like(half, float("inf")))
    source[2, 54] = 100
    source[3, 55] = -100
    weight = mx.array(source.numpy()).astype(dtype)
    resident = np.asarray(weight.astype(mx.float32))
    factor = np.eye(256, dtype=np.float32)
    expected = _torch_oracle(resident, factor, group_size)
    actual = _observe(weight, factor, group_size)
    np.testing.assert_array_equal(
        _codes(actual, group_size), _codes(expected, group_size)
    )
    for index in range(4):
        if expected[index] is not None:
            np.testing.assert_allclose(
                actual[index], expected[index], atol=1e-6, rtol=1e-6
            )


@pytest.mark.parametrize("group_size", [-1, 128])
def test_qqq_group_updates_match_torch(group_size):
    rng = np.random.default_rng(744)
    source = rng.normal(0, 0.3, (7, 256)).astype(np.float32)
    source[0] = 0
    factor = np.eye(256, dtype=np.float32)
    factor += np.triu(rng.normal(0, 0.001, (256, 256)).astype(np.float32), 1)
    expected = _torch_oracle(source, factor, group_size)
    actual = _observe(mx.array(source), factor, group_size)
    np.testing.assert_array_equal(
        _codes(actual, group_size), _codes(expected, group_size)
    )
    for index in range(4):
        if expected[index] is not None:
            np.testing.assert_allclose(
                actual[index], expected[index], atol=1e-6, rtol=1e-6
            )


@pytest.mark.parametrize("group_size", [-1, 128])
def test_qqq_loss_matches_torch(group_size):
    rng = np.random.default_rng(745)
    source = rng.normal(0, 0.3, (7, 256)).astype(np.float32)
    factor = np.eye(256, dtype=np.float32)
    factor += np.triu(rng.normal(0, 0.001, (256, 256)).astype(np.float32), 1)
    expected = _torch_oracle(source, factor, group_size, return_loss=True)
    actual = _observe(
        mx.array(source), factor, group_size, return_loss=True
    )
    for index in range(4):
        if expected[index] is not None:
            np.testing.assert_allclose(
                actual[index], expected[index], atol=1e-6, rtol=1e-6
            )
    np.testing.assert_allclose(actual[4], expected[4], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("group_size", [-1, 128])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_qqq_fused_extrema_rows(group_size, dtype):
    source = np.zeros((7, 256), dtype=np.float32)
    source[1] = np.linspace(0.25, 2.0, 256, dtype=np.float32)
    source[2] = np.linspace(-3.0, -0.5, 256, dtype=np.float32)
    source[3] = np.linspace(-2.0, 1.5, 256, dtype=np.float32)
    source[4] = 1
    source[5] = np.linspace(0, 1, 256, dtype=np.float32)
    source[6] = -0.0
    weight = mx.array(source).astype(dtype)
    resident = np.asarray(weight.astype(mx.float32))
    factor = np.eye(256, dtype=np.float32)
    expected = _torch_oracle(resident, factor, group_size)
    actual = _observe(weight, factor, group_size)
    np.testing.assert_array_equal(_codes(actual, group_size), _codes(expected, group_size))
    for index in range(4):
        if expected[index] is not None:
            np.testing.assert_array_equal(actual[index], expected[index])


def _torch_banded_oracle(source, group_size, *, return_loss=False):
    """Torch oracle specialized to unit diagonal and one 0.05 superdiagonal."""
    weight = torch.from_numpy(source.copy())
    columns = weight.shape[1]
    output = torch.empty_like(weight)
    fixed = _params(weight, -1) if group_size == -1 else None
    scales, zeros = [], []
    loss = torch.zeros((), dtype=torch.float32)
    for start in range(0, columns, 128):
        end = min(start + 128, columns)
        scale, zero = fixed if fixed is not None else _params(weight[:, start:end], 128)
        if fixed is None:
            scales.append(scale[:, None])
            zeros.append(zero[:, None])
        for column in range(start, end):
            value = weight[:, column].clone()
            code = (torch.round(value / scale) + zero).clamp(
                -7 if fixed is not None else 0, 7 if fixed is not None else 15
            )
            q = scale * (code - zero)
            output[:, column] = q
            error = value - q
            loss += torch.sum(error * error) / 2
            if column + 1 < columns:
                weight[:, column + 1] -= error * 0.05
            weight[:, column] = q
    if fixed is not None:
        scale, zero = fixed
        quantized_out = output.numpy()
        scales_out = scale[:, None].numpy()
        zeros_out = zero[:, None].numpy()
        scale_extra_out = None
    else:
        quantized_out = output.numpy()
        scales_out = torch.cat(scales, dim=1).numpy()
        zeros_out = torch.cat(zeros, dim=1).numpy()
        # The INT8 export range is fitted to the reconstructed weights.
        bound = output.abs().amax(dim=1, keepdim=True)
        scale_extra_out = (torch.where(bound == 0, 1, bound) / 127).numpy()
    loss_out = loss.numpy() if return_loss else None
    return quantized_out, scales_out, zeros_out, scale_extra_out, loss_out


def _boundary_margin(source_row, quantized_row, scale, column):
    """Measure a disputed quotient using its full row recurrence."""
    with localcontext() as context:
        context.prec = 80
        def decimal(value):
            return Decimal.from_float(float(value))

        h = decimal(np.float32(0.05))
        error = Decimal(0)
        for index in range(column + 1):
            corrected = decimal(source_row[index]) - error * h
            error = corrected - decimal(quantized_row[index])
        quotient = corrected / decimal(scale)
        half = quotient.to_integral_value(rounding=ROUND_FLOOR) + Decimal("0.5")
        return abs(quotient - half)


@pytest.mark.parametrize("group_size", [-1, 128])
@pytest.mark.parametrize(
    "dtype",
    [mx.float16, mx.bfloat16],
    ids=["fp16", "bf16"],
)
@pytest.mark.parametrize("name,rows,columns", QWEN38_27B_PROJECTIONS)
def test_qqq_qwen38_projection_oracle(name, rows, columns, dtype, group_size):
    rng = np.random.default_rng(744 + rows + columns)
    source = rng.normal(0, 0.2, (rows, columns)).astype(np.float32)
    weight = mx.array(source).astype(dtype)
    mx.eval(weight)
    resident = np.asarray(weight.astype(mx.float32))
    factor = np.eye(columns, dtype=np.float32)
    np.fill_diagonal(factor[:, 1:], 0.05)
    expected = _torch_banded_oracle(resident, group_size)
    actual = _observe(weight, factor, group_size)
    for index in (1, 2):
        if expected[index] is not None:
            np.testing.assert_allclose(
                actual[index],
                expected[index],
                atol=1e-6,
                rtol=1e-6,
                err_msg=f"{name} metadata {index}",
            )
    actual_codes = _codes(actual, group_size)
    expected_codes = _codes(expected, group_size)
    changed = actual_codes != expected_codes
    if group_size != -1:
        # `scale_extra` is fitted to the produced codes (max|Q| / 127), so a
        # documented one-step tie flip at the row's largest magnitude element
        # moves it by at most one group scale. Compare exactly where the codes
        # agree, bound the drift where they do not, and require the exported
        # scale to describe the codes this implementation actually emitted.
        unchanged_rows = ~changed.any(axis=1)
        np.testing.assert_allclose(
            actual[3][unchanged_rows],
            expected[3][unchanged_rows],
            atol=1e-6,
            rtol=1e-6,
            err_msg=f"{name} scale_extra away from code drift",
        )
        row_step = np.max(expected[1], axis=1)[:, None] / 127
        assert np.all(
            np.abs(actual[3] - expected[3]) <= row_step + 1e-6
        ), f"{name}: scale_extra drift exceeds one quantization step"
        bound = np.abs(actual[0]).max(axis=1, keepdims=True)
        np.testing.assert_allclose(
            actual[3],
            np.where(bound == 0, 1.0, bound) / 127,
            atol=0.0,
            rtol=1e-6,
            err_msg=f"{name}: scale_extra does not describe the produced codes",
        )
    last_changed = {}
    for row, column in np.argwhere(changed):
        assert (
            abs(int(actual_codes[row, column]) - int(expected_codes[row, column])) == 1
        )
        scale = expected[1][row, 0 if group_size == -1 else column // 128]
        margin = _boundary_margin(resident[row], expected[0][row], scale, column)
        if margin >= Decimal("0.0002"):
            # One superdiagonal can carry a prior tie decision only to the
            # immediately following column.
            assert last_changed.get(int(row)) == column - 1, (
                f"{name}: unexplained code drift {margin} at {(row, column)}"
            )
        last_changed[int(row)] = int(column)
    np.testing.assert_allclose(
        actual[0][~changed],
        expected[0][~changed],
        atol=1e-6,
        rtol=1e-6,
        err_msg=f"{name} quantized weights away from rounding boundaries",
    )


def test_qqq_rejects_invalid_inputs():
    source = mx.zeros((2, 128), dtype=mx.float32)
    factor = mx.eye(128, dtype=mx.float32)
    with pytest.raises(ValueError, match="group_size"):
        qqq_quantize_weight_mlx(source, factor, group_size=64)
    with pytest.raises(ValueError, match="inverse_hessian"):
        qqq_quantize_weight_mlx(source, mx.eye(64), group_size=128)


@pytest.mark.parametrize("group_size", [-1, 128])
@pytest.mark.parametrize("rows", [1, 5, 33])
def test_qqq_warp_kernel_matches_the_threadgroup_kernel(group_size, rows):
    """The single-warp variant must reproduce the threadgroup kernel exactly."""

    from gptqmodel.quantization.mlx_qqq import (
        _qqq_dynamic_group_kernel,
        _qqq_group_kernel,
        _qqq_warp_dynamic_group_kernel,
        _qqq_warp_group_kernel,
    )

    width = 128
    generator = torch.Generator().manual_seed(rows * 31 + group_size)
    source = (
        torch.randn(rows, width, generator=generator, dtype=torch.float32) * 0.2
    )
    factor = torch.eye(width, dtype=torch.float32)
    factor.diagonal(offset=1).fill_(0.05)
    weight = mx.array(source.numpy())
    hinv = mx.array(factor.numpy())

    if group_size == -1:
        scale = mx.maximum(mx.max(weight, axis=1, keepdims=True), 0) / 7
        zero = mx.zeros_like(scale)
        inputs = [weight, hinv, scale, zero]
        template = [("G", width), ("SIGNED", True)]
        shapes = [(rows, width), (rows, width)]
        slow = _qqq_group_kernel()
        fast = _qqq_warp_group_kernel()
    else:
        inputs = [weight, hinv]
        template = [("G", width)]
        shapes = [(rows, width), (rows, width), (rows, 1), (rows, 1)]
        slow = _qqq_dynamic_group_kernel()
        fast = _qqq_warp_dynamic_group_kernel()

    reference = slow(
        inputs=inputs,
        template=template,
        grid=(rows * width, 1, 1),
        threadgroup=(width, 1, 1),
        output_shapes=shapes,
        output_dtypes=[mx.float32] * len(shapes),
    )
    warp = fast(
        inputs=inputs,
        template=template,
        grid=(rows * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=shapes,
        output_dtypes=[mx.float32] * len(shapes),
    )
    mx.eval(*reference, *warp)
    for expected, actual in zip(reference, warp):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
