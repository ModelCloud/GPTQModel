# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent tests for the clean-room AffineQuant solver."""

from __future__ import annotations

import math

import pytest
import torch

from gptqmodel.quantization.affinequant import (
    AffineQuantBlockTrainer,
    AffineQuantError,
    AffineQuantTargetSpec,
    fake_quantize_weight,
    fit_group_grid,
    fold_bias,
    gradual_mask,
    initial_diagonal,
    inverse_diagnostics,
    invert_transform,
    transform_activation,
    transform_weight,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# ---------------------------------------------------------------------------
# Independent scalar oracle helpers


def _round_even(value: float) -> float:
    # Python's round() on floats resolves ties to the nearest even integer.
    return float(round(float(value)))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _oracle_grid(rows, *, bits, group_size, sym):
    """Pure-Python FP64 reference for one weight matrix."""

    maxq = float((1 << bits) - 1)
    z0 = float((1 << (bits - 1)) - 1)
    columns = len(rows[0])
    step = columns if group_size is None or group_size <= 0 else int(group_size)
    groups = (columns + step - 1) // step
    scales, zeros, decoded = [], [], []
    for row in rows:
        row_scales, row_zeros, row_decoded = [], [], []
        for group in range(groups):
            start = group * step
            stop = min(start + step, columns)
            values = [float(v) for v in row[start:stop]]
            if sym:
                peak = max(abs(v) for v in values)
                scale = 1.0 if peak == 0.0 else _clamp(peak / z0, 1e-5, 1e4)
                zero = z0
            else:
                low = min(0.0, min(values))
                high = max(0.0, max(values))
                span = high - low
                if span == 0.0:
                    scale = 1.0
                    zero = 0.0
                else:
                    scale = _clamp(span / maxq, 1e-5, 1e4)
                    zero = _clamp(_round_even(-low / scale), 0.0, maxq)
            row_scales.append(scale)
            row_zeros.append(zero)
            for value in values:
                code = _clamp(_round_even(value / scale) + zero, 0.0, maxq)
                row_decoded.append(scale * (code - zero))
        scales.append(row_scales)
        zeros.append(row_zeros)
        decoded.append(row_decoded)
    return scales, zeros, decoded


# ---------------------------------------------------------------------------
# Initial diagonal and gradual mask


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_initial_diagonal_formula(alpha):
    activation = torch.tensor([4.0, 0.0, 9.0, 1e-8])
    weight = torch.tensor([1.0, 2.0, 0.0, 0.0])
    result = initial_diagonal(activation, weight, alpha=alpha)
    a = activation.double().clamp(min=1e-5)
    w = weight.double().clamp(min=1e-5)
    expected = (a.pow(alpha) / w.pow(1.0 - alpha)).clamp(min=1e-5).float()
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-6)


def test_initial_diagonal_validation():
    with pytest.raises(AffineQuantError):
        initial_diagonal(torch.ones(3), torch.ones(2))
    with pytest.raises(AffineQuantError):
        initial_diagonal(torch.tensor([float("nan")]), torch.ones(1))
    with pytest.raises(AffineQuantError):
        initial_diagonal(torch.ones(2), torch.ones(2), alpha=1.5)
    with pytest.raises(AffineQuantError):
        initial_diagonal(torch.ones(2), torch.ones(2), min_scale=0.0)
    result = initial_diagonal(torch.zeros(2), torch.zeros(2), alpha=0.5, min_scale=1e-3)
    assert torch.allclose(result, torch.ones(2))


def test_gradual_mask_band_width_and_stability_factor():
    mask = gradual_mask(5, epoch=0, epochs=3, stability_factor=0.1)
    assert torch.equal(mask, torch.eye(5, dtype=torch.float32))
    assert mask.dtype == torch.float32

    mask = gradual_mask(5, epoch=1, epochs=3, stability_factor=0.1)
    expected = torch.tensor(
        [
            [1.0, 0.1, 0.1, 0.0, 0.0],
            [0.1, 1.0, 0.1, 0.1, 0.0],
            [0.1, 0.1, 1.0, 0.1, 0.1],
            [0.0, 0.1, 0.1, 1.0, 0.1],
            [0.0, 0.0, 0.1, 0.1, 1.0],
        ]
    )
    torch.testing.assert_close(mask, expected)

    full = gradual_mask(5, epoch=2, epochs=3, stability_factor=0.25)
    expected_full = torch.full((5, 5), 0.25)
    expected_full.fill_diagonal_(1.0)
    torch.testing.assert_close(full, expected_full)

    # R=1 uses the full band instead of dividing by zero.
    one = gradual_mask(4, epoch=0, epochs=1, stability_factor=0.5)
    expected_one = torch.full((4, 4), 0.5)
    expected_one.fill_diagonal_(1.0)
    torch.testing.assert_close(one, expected_one)

    # Width 6, epochs 4: bandwidths floor(5*e/3) = 0, 1, 3, 5.
    for epoch, band in ((0, 0), (1, 1), (2, 3), (3, 5)):
        matrix = gradual_mask(6, epoch=epoch, epochs=4, stability_factor=0.01)
        assert torch.allclose(matrix, matrix.T)
        for i in range(6):
            for j in range(6):
                if i == j:
                    expected_value = 1.0
                elif abs(i - j) <= band:
                    expected_value = 0.01
                else:
                    expected_value = 0.0
                assert float(matrix[i, j]) == pytest.approx(expected_value)


def test_gradual_mask_block_diagonal_and_validation():
    mask = gradual_mask(6, epoch=1, epochs=3, stability_factor=0.1, block_size=3)
    expected = torch.zeros(6, 6)
    for base in (0, 3):
        for i in range(3):
            for j in range(3):
                if i == j:
                    value = 1.0
                elif abs(i - j) <= 1:
                    value = 0.1
                else:
                    value = 0.0
                expected[base + i, base + j] = value
    torch.testing.assert_close(mask, expected)

    with pytest.raises(AffineQuantError):
        gradual_mask(5, epoch=0, epochs=2, block_size=2)
    with pytest.raises(AffineQuantError):
        gradual_mask(0, epoch=0, epochs=1)
    with pytest.raises(AffineQuantError):
        gradual_mask(4, epoch=1, epochs=1)
    with pytest.raises(AffineQuantError):
        gradual_mask(4, epoch=0, epochs=1, stability_factor=-0.1)
    with pytest.raises(AffineQuantError):
        gradual_mask(4, epoch=0, epochs=1, stability_factor=0.0)
    with pytest.raises(AffineQuantError):
        gradual_mask(4, epoch=0, epochs=1, stability_factor=1.5)


# ---------------------------------------------------------------------------
# Group grid and fake quant


@pytest.mark.parametrize("device", DEVICES)
def test_fit_group_grid_matches_scalar_oracle(device):
    rows = [
        [-1.5, 0.5, 1.5, -0.5, 0.0],
        [0.2, 0.0, -0.7, 0.3, 2.0],
    ]
    weight = torch.tensor(rows, dtype=torch.float32, device=device)
    for bits, group_size, sym in (
        (2, 4, True),
        (3, 4, True),
        (2, 4, False),
        (3, 4, False),
        (4, 2, True),
        (4, 2, False),
        (2, -1, True),
        (3, -1, False),
    ):
        scales, zeros, decoded = fit_group_grid(weight, bits=bits, group_size=group_size, sym=sym)
        expected_scales, expected_zeros, expected_decoded = _oracle_grid(
            weight.detach().cpu().double().tolist(),
            bits=bits,
            group_size=group_size,
            sym=sym,
        )
        assert scales.dtype == torch.float32
        assert zeros.dtype == torch.float32
        assert decoded.dtype == torch.float32
        torch.testing.assert_close(
            scales.cpu(),
            torch.tensor(expected_scales, dtype=torch.float32),
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            zeros.cpu(),
            torch.tensor(expected_zeros, dtype=torch.float32),
            rtol=0,
            atol=1e-5,
        )
        torch.testing.assert_close(
            decoded.cpu(),
            torch.tensor(expected_decoded, dtype=torch.float32),
            rtol=1e-5,
            atol=1e-5,
        )


def test_fit_group_grid_zero_one_sided_tail_and_half_even():
    weight = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.00],
            [0.2, 0.5, 1.0, 0.00],
            [-1.0, -0.5, 0.0, 0.00],
            [0.0, 0.25, 0.0, 1.00],
        ],
        dtype=torch.float64,
    )
    scales, zeros, decoded = fit_group_grid(weight, bits=3, group_size=2, sym=False)
    assert scales.shape == (4, 2)
    assert zeros.shape == (4, 2)
    # Row 0: two all-zero groups.
    assert scales[0].tolist() == [1.0, 1.0]
    assert zeros[0].tolist() == [0.0, 0.00]
    assert torch.equal(decoded[0], torch.zeros(4))
    # Row 1, group 1: values [1.0, 0.0], zero-inclusive, scale 1/7.
    assert float(scales[1, 1]) == pytest.approx(1.0 / 7.0)
    assert float(zeros[1, 1]) == 0.0
    # Row 2, group 0: negative one-sided group maps zero to the upper code.
    assert float(zeros[2, 0]) == 7.0
    # Row 3, group 1: values [0.0, 1.0], zero-inclusive.
    assert float(scales[3, 1]) == pytest.approx(1.0 / 7.0)

    tail_weight = torch.tensor(
        [[0.1, 0.2, 0.3, 0.4, 1.0], [-1.0, 0.5, 0.0, 2.0, -0.5]],
        dtype=torch.float64,
    )
    tail_scales, tail_zeros, tail_decoded = fit_group_grid(tail_weight, bits=3, group_size=2, sym=False)
    assert tail_scales.shape == (2, 3)
    assert tail_zeros.shape == (2, 3)
    assert float(tail_scales[0, 2]) == pytest.approx(1.0 / 7.0)
    assert float(tail_zeros[0, 2]) == 0.0
    assert float(tail_scales[1, 2]) == pytest.approx(0.5 / 7.0)
    assert float(tail_zeros[1, 2]) == 7.0

    # Asymmetric bits=2, scale exactly 1 and zero 1. Values 0.5 and 1.5
    # are exact half-way ties, so ties-to-even must pick 0 and 2.
    tie_weight = torch.tensor([[-1.0, 0.5, 1.5, 2.0]], dtype=torch.float32)
    scales, zeros, decoded = fit_group_grid(tie_weight, bits=2, group_size=-1, sym=False)
    assert float(scales[0, 0]) == pytest.approx(1.0)
    assert float(zeros[0, 0]) == pytest.approx(1.0)
    torch.testing.assert_close(
        decoded,
        torch.tensor([[-1.0, 0.0, 2.0, 2.0]]),
        rtol=0,
        atol=1e-6,
    )


def test_fit_group_grid_validation():
    weight = torch.ones(2, 4)
    with pytest.raises(AffineQuantError):
        fit_group_grid(torch.tensor([[float("inf"), 1.0]]), bits=2, group_size=1, sym=True)
    with pytest.raises(AffineQuantError):
        fit_group_grid(weight, bits=1, group_size=2, sym=True)
    with pytest.raises(AffineQuantError):
        fit_group_grid(weight, bits=5, group_size=2, sym=True)
    with pytest.raises(AffineQuantError):
        fit_group_grid(weight, bits=2, group_size=0, sym=True)
    with pytest.raises((AffineQuantError, ValueError)):
        fit_group_grid(torch.ones(4), bits=2, group_size=2, sym=True)


def test_fit_group_grid_symmetric_scale_bounds():
    small = torch.tensor([[1e-8, -1e-8, 0.0, 1e-9]], dtype=torch.float32)
    large = torch.tensor([[1e8, -1e8, 0.0, 1e7]], dtype=torch.float32)
    small_scales, small_zeros, small_decoded = fit_group_grid(small, bits=2, group_size=4, sym=True)
    large_scales, large_zeros, large_decoded = fit_group_grid(large, bits=2, group_size=4, sym=True)
    assert float(small_scales[0, 0]) == pytest.approx(1e-5)
    assert float(small_zeros[0, 0]) == pytest.approx(1.0)
    assert torch.isfinite(small_decoded).all()
    assert float(large_scales[0, 0]) == pytest.approx(1e4)
    assert float(large_zeros[0, 0]) == pytest.approx(1.0)
    assert torch.isfinite(large_decoded).all()


def test_fake_quantize_matches_grid_and_backward():
    torch.manual_seed(3)
    weight = torch.randn(3, 6, dtype=torch.float32, requires_grad=True)
    for sym in (True, False):
        for bits in (2, 4):
            quantized = fake_quantize_weight(weight, bits=bits, group_size=2, sym=sym)
            grid = fit_group_grid(weight.detach(), bits=bits, group_size=2, sym=sym)
            torch.testing.assert_close(quantized, grid[2], rtol=1e-6, atol=1e-6)
            assert quantized.dtype == torch.float32
            quantized.sum().backward(retain_graph=True)
            assert weight.grad is not None
            assert torch.isfinite(weight.grad).all()
            assert torch.count_nonzero(weight.grad) > 0
            weight.grad = None

    # Away from clamped endpoints, the straight-through weight gradient is 1.
    interior = torch.tensor([[-0.4, -0.2, 0.1, 0.2, 0.3, 0.0]], dtype=torch.float32, requires_grad=True)
    quantized = fake_quantize_weight(interior, bits=4, group_size=-1, sym=False)
    quantized.sum().backward()
    # Endpoints clamp to codes 0 and 15; interior points use identity STE.
    expected_grad = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0, 1.0]])
    torch.testing.assert_close(interior.grad, expected_grad, rtol=0, atol=0)


def test_fake_quantize_lwc_clipping_and_gradients():
    weight = torch.tensor([[-4.0, -0.5, 1.0, 4.0]], dtype=torch.float32, requires_grad=True)
    unclipped = fake_quantize_weight(weight, bits=2, group_size=-1, sym=False)
    low = torch.full((1, 1), -2.0, dtype=torch.float32, requires_grad=True)
    up = torch.full((1, 1), 2.0, dtype=torch.float32, requires_grad=True)
    clipped = fake_quantize_weight(
        weight,
        bits=2,
        group_size=-1,
        sym=False,
        low_factor=low,
        up_factor=up,
    )
    assert not torch.allclose(unclipped, clipped)
    assert clipped[0, 0].item() == pytest.approx(0.0, abs=1e-5)
    assert clipped[0, 1].item() == pytest.approx(0.0, abs=1e-5)
    assert clipped[0, 2].item() > 0.0
    assert clipped[0, 3].item() > clipped[0, 2].item()

    clipped.sum().backward()
    assert low.grad is not None and torch.isfinite(low.grad).all()
    assert up.grad is not None and torch.isfinite(up.grad).all()
    assert torch.count_nonzero(low.grad) > 0
    assert torch.count_nonzero(up.grad) > 0

    all_zero = fake_quantize_weight(torch.zeros(1, 4, dtype=torch.float32), bits=2, group_size=2, sym=False)
    assert torch.equal(all_zero, torch.zeros(1, 4))

    with pytest.raises(AffineQuantError):
        fake_quantize_weight(torch.tensor([[float("nan"), 1.0]]), bits=2, group_size=1, sym=True)
    with pytest.raises((AffineQuantError, ValueError)):
        fake_quantize_weight(
            weight.detach(),
            bits=2,
            group_size=2,
            sym=False,
            low_factor=torch.ones(1, 1),
            up_factor=torch.ones(1, 3),
        )


# ---------------------------------------------------------------------------
# Invertibility diagnostics and transforms


@pytest.mark.parametrize("device", DEVICES)
def test_inverse_diagnostics_and_invert_transform(device):
    identity = torch.eye(4, dtype=torch.float64, device=device)
    diag = inverse_diagnostics(identity)
    assert diag["finite"] is True
    assert diag["invertible"] is True
    assert diag["min_row_margin"] == pytest.approx(1.0)
    assert diag["condition_number"] == pytest.approx(1.0)
    assert diag["residual_inf"] < 1e-12
    inv = invert_transform(identity)
    assert inv.dtype == torch.float32
    torch.testing.assert_close(inv, torch.eye(4, dtype=torch.float32, device=device))

    matrix = torch.tensor(
        [[2.0, 0.5, 0.0], [0.1, 1.5, 0.2], [0.0, 0.3, 1.0]],
        dtype=torch.float64,
        device=device,
    )
    diag = inverse_diagnostics(matrix)
    expected_margin = min(
        abs(float(matrix[i, i])) - sum(abs(float(matrix[i, j])) for j in range(3) if j != i) for i in range(3)
    )
    assert diag["min_row_margin"] == pytest.approx(expected_margin)
    assert diag["finite"] and diag["invertible"]
    inv = invert_transform(matrix, residual_tol=1e-9)
    torch.testing.assert_close(inv, torch.linalg.inv(matrix).float(), rtol=1e-6, atol=1e-6)
    # A tolerance tighter than FP64 roundoff must reject.
    with pytest.raises(AffineQuantError):
        invert_transform(matrix, residual_tol=1e-30)

    singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float64, device=device)
    diag = inverse_diagnostics(singular)
    assert diag["invertible"] is False
    assert diag["finite"] is False
    assert diag["condition_number"] == float("inf")
    with pytest.raises(AffineQuantError):
        invert_transform(singular)


@pytest.mark.parametrize("device", DEVICES)
def test_diagonal_transform_helpers(device):
    diagonal = torch.tensor([1e-4, 0.5, 2.0], dtype=torch.float64, device=device)
    inverse = invert_transform(diagonal)
    assert inverse.shape == diagonal.shape
    assert inverse.dtype == torch.float32
    expected_inverse = (1.0 / diagonal).to(torch.float32)
    torch.testing.assert_close(inverse, expected_inverse, rtol=1e-6, atol=1e-8)

    diagnostics = inverse_diagnostics(diagonal)
    assert diagnostics["finite"] is True
    assert diagnostics["invertible"] is True
    assert diagnostics["min_row_margin"] == pytest.approx(float(diagonal.abs().min()))
    expected_condition = float(diagonal.abs().max() / diagonal.abs().min())
    assert diagnostics["condition_number"] == pytest.approx(expected_condition, rel=1e-6)
    assert diagnostics["residual_inf"] < 1e-12

    weight = torch.tensor(
        [[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]],
        dtype=torch.float32,
        device=device,
    )
    torch.testing.assert_close(
        transform_weight(weight, diagonal.to(torch.float32)),
        weight * diagonal.to(torch.float32).unsqueeze(0),
        rtol=0,
        atol=0,
    )

    activation = torch.tensor(
        [[0.5, -0.25, 1.5], [2.0, 0.75, -1.0]],
        dtype=torch.float32,
        device=device,
    )
    shift = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32, device=device)
    torch.testing.assert_close(
        transform_activation(activation, inverse, shift),
        (activation - shift) * inverse,
        rtol=0,
        atol=0,
    )

    zero = torch.tensor([1.0, 0.0], dtype=torch.float32, device=device)
    diagnostics = inverse_diagnostics(zero)
    assert diagnostics["finite"] is False
    assert diagnostics["invertible"] is False
    assert diagnostics["condition_number"] == float("inf")
    with pytest.raises(AffineQuantError):
        invert_transform(zero)

    nonfinite = torch.tensor([[float("nan"), 0.0], [0.0, 1.0]], dtype=torch.float64, device=device)
    diag = inverse_diagnostics(nonfinite)
    assert diag["finite"] is False and diag["invertible"] is False
    with pytest.raises(AffineQuantError):
        invert_transform(nonfinite)


def test_transform_equivalence_and_bias_fold():
    torch.manual_seed(11)
    x = torch.randn(5, 4, dtype=torch.float64)
    weight = torch.randn(3, 4, dtype=torch.float64)
    bias = torch.randn(3, dtype=torch.float64)
    shift = torch.randn(4, dtype=torch.float64)
    matrix = torch.eye(4, dtype=torch.float64) + 0.2 * torch.randn(4, 4, dtype=torch.float64)
    inverse = torch.linalg.inv(matrix)

    original = x @ weight.T + bias
    transformed = transform_activation(x, inverse, shift) @ transform_weight(weight, matrix).T + fold_bias(
        bias, weight, shift
    )
    torch.testing.assert_close(transformed, original, rtol=1e-10, atol=1e-9)
    assert torch.equal(transform_weight(weight, matrix), weight @ matrix.T)
    assert torch.equal(transform_activation(x, inverse, shift), (x - shift) @ inverse)
    assert torch.equal(fold_bias(bias, weight, shift), bias + shift @ weight.T)
    # No original bias: folded bias is the added shift term.
    torch.testing.assert_close(fold_bias(None, weight, shift), shift @ weight.T, rtol=0, atol=0)
    with pytest.raises((AffineQuantError, ValueError)):
        transform_weight(weight, torch.eye(3, dtype=torch.float64))
    with pytest.raises((AffineQuantError, ValueError)):
        transform_activation(torch.randn(2, 3, dtype=torch.float64), inverse, shift)


# ---------------------------------------------------------------------------
# Block trainer


class _TwoLinearBlock(torch.nn.Module):
    def __init__(self, in_features=4, hidden=4, out_features=3):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_features, hidden)
        self.fc2 = torch.nn.Linear(hidden, out_features)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def _make_block_and_data(device="cpu", *, seed=7, in_features=4, hidden=4, out_features=3):
    torch.manual_seed(seed)
    block = _TwoLinearBlock(in_features, hidden, out_features).to(device)
    batches = [torch.randn(2, in_features, device=device) for _ in range(4)]
    with torch.no_grad():
        targets = [block(batch) for batch in batches]
    peaks = {
        "fc1": (
            torch.ones(in_features, device=device),
            torch.ones(in_features, device=device),
        ),
        "fc2": (
            torch.ones(hidden, device=device),
            torch.ones(hidden, device=device),
        ),
    }
    return block, batches, targets, peaks


def _targets(peaks, *, bits=2, group_size=-1, sym=False, use_matrix=True, use_shift=True, lwc=True):
    activation_peaks = {name: peaks[name][0] for name in ("fc1", "fc2")}
    weight_peaks = {name: peaks[name][1] for name in ("fc1", "fc2")}
    specs = [
        AffineQuantTargetSpec(
            name=name,
            bits=bits,
            group_size=group_size,
            sym=sym,
            use_matrix=use_matrix,
            use_shift=use_shift,
            lwc=lwc,
        )
        for name in ("fc1", "fc2")
    ]
    return specs, activation_peaks, weight_peaks


def test_block_trainer_epochs_zero_identity_and_pristine_unchanged():
    block, batches, targets, peaks = _make_block_and_data()
    original_state = {k: v.clone() for k, v in block.state_dict().items()}
    specs, act, wgt = _targets(peaks, bits=8, group_size=-1, sym=True)
    trainer = AffineQuantBlockTrainer(
        block,
        specs,
        activation_peaks=act,
        weight_peaks=wgt,
        alpha=0.5,
        stability_factor=0.1,
    )
    results = trainer.train(
        inputs=batches,
        targets=targets,
        epochs=0,
        micro_batch=2,
        let_lr=5e-3,
        lwc_lr=1e-2,
        weight_decay=0.0,
    )
    assert set(results) == {"fc1", "fc2"}
    for name, result in results.items():
        assert result.name == name
        assert result.transform.dtype == torch.float32
        assert result.inverse.dtype == torch.float32
        assert result.shift.dtype == torch.float32
        assert result.transformed_weight.dtype == torch.float32
        torch.testing.assert_close(result.transform, torch.eye(result.transform.shape[0]), rtol=0, atol=1e-6)
        torch.testing.assert_close(result.inverse, torch.eye(result.inverse.shape[0]), rtol=0, atol=1e-6)
        assert torch.equal(result.shift, torch.zeros_like(result.shift))
        source = block.get_submodule(name)
        torch.testing.assert_close(result.transformed_weight, source.weight.detach().float(), rtol=0, atol=1e-6)
        assert result.folded_bias is not None
        torch.testing.assert_close(result.folded_bias, source.bias.detach().float(), rtol=0, atol=1e-6)
        for key in ("min_row_margin", "condition_number", "residual_inf", "loss"):
            assert key in result.stats
        assert result.stats["finite"] is True
        assert result.stats["invertible"] is True
        assert result.stats["min_row_margin"] > 0
        assert result.stats["residual_inf"] < 1e-6

    # Pristine block must be untouched.
    for key, value in block.state_dict().items():
        assert torch.equal(value, original_state[key])

    # 8-bit RTN with an identity transform stays close to the dense block.
    with torch.no_grad():
        for wrapper in (trainer.working_block.fc1, trainer.working_block.fc2):
            wrapper.mask = torch.eye(wrapper.in_features, dtype=torch.float32)
        dense = [block(batch) for batch in batches]
        quantized = [trainer.working_block(batch) for batch in batches]
    for dense_out, quantized_out in zip(dense, quantized):
        torch.testing.assert_close(quantized_out, dense_out, rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize(
    "use_matrix,use_shift,lwc",
    [(True, True, True), (False, True, True), (True, False, False)],
)
def test_block_trainer_configuration_variants(use_matrix, use_shift, lwc):
    block, batches, targets, peaks = _make_block_and_data(seed=9)
    specs, act, wgt = _targets(
        peaks,
        bits=4,
        group_size=2,
        sym=False,
        use_matrix=use_matrix,
        use_shift=use_shift,
        lwc=lwc,
    )
    trainer = AffineQuantBlockTrainer(
        block,
        specs,
        activation_peaks=act,
        weight_peaks=wgt,
        alpha=0.5,
        stability_factor=0.05,
    )
    results = trainer.train(
        inputs=batches,
        targets=targets,
        epochs=1,
        micro_batch=2,
        let_lr=1e-3,
        lwc_lr=1e-3,
        weight_decay=0.0,
    )
    for name, result in results.items():
        wrapper = trainer.working_block.get_submodule(name)
        assert torch.isfinite(result.transform).all()
        assert torch.isfinite(result.inverse).all()
        assert torch.isfinite(result.transformed_weight).all()
        assert torch.isfinite(result.shift).all()
        assert result.stats["finite"] is True
        assert result.stats["invertible"] is True
        if use_matrix:
            assert wrapper.mask.shape == result.transform.shape
            assert result.transform.ndim == 2
            assert result.inverse.ndim == 2
        else:
            assert not any(buffer.ndim == 2 for key, buffer in wrapper.named_buffers() if key != "weight")
            assert result.transform.ndim == 1
            assert result.inverse.ndim == 1
            assert result.transform.shape == result.inverse.shape
        if not use_shift:
            assert torch.equal(result.shift, torch.zeros_like(result.shift))
            assert result.folded_bias is not None  # source linear has a bias


def test_block_trainer_reduces_loss_and_handles_augmented_loss():
    block, batches, targets, peaks = _make_block_and_data(seed=21)
    specs, act, wgt = _targets(
        peaks,
        bits=2,
        group_size=-1,
        sym=False,
        use_matrix=True,
        use_shift=True,
        lwc=True,
    )
    base = AffineQuantBlockTrainer(block, specs, activation_peaks=act, weight_peaks=wgt, stability_factor=0.05)
    base_results = base.train(inputs=batches, targets=targets, epochs=0, micro_batch=2)
    initial_loss = float(base_results["fc1"].stats["loss"])

    trainer = AffineQuantBlockTrainer(block, specs, activation_peaks=act, weight_peaks=wgt, stability_factor=0.05)
    results = trainer.train(
        inputs=batches,
        targets=targets,
        clean_inputs=batches,
        clean_targets=targets,
        epochs=6,
        micro_batch=2,
        let_lr=2e-2,
        lwc_lr=2e-2,
        weight_decay=0.0,
        aug_loss=True,
    )
    final_loss = float(results["fc1"].stats["loss"])
    assert math.isfinite(final_loss)
    assert final_loss < initial_loss
    for result in results.values():
        assert torch.isfinite(result.transformed_weight).all()
        assert result.stats["invertible"] is True


def test_block_trainer_validation():
    block, batches, targets, peaks = _make_block_and_data()
    specs, act, wgt = _targets(peaks)
    with pytest.raises((AffineQuantError, ValueError)):
        AffineQuantBlockTrainer(
            block,
            specs,
            activation_peaks={"fc1": act["fc1"]},
            weight_peaks=wgt,
        )
    with pytest.raises((AffineQuantError, ValueError)):
        AffineQuantBlockTrainer(
            block,
            [AffineQuantTargetSpec(name="missing", bits=2, group_size=-1, sym=True)],
            activation_peaks={"missing": act["fc1"]},
            weight_peaks={"missing": wgt["fc1"]},
        )
    trainer = AffineQuantBlockTrainer(block, specs, activation_peaks=act, weight_peaks=wgt)
    with pytest.raises((AffineQuantError, ValueError)):
        trainer.train(inputs=batches, targets=targets[:-1], epochs=1)
    with pytest.raises(AffineQuantError):
        trainer.train(inputs=batches, targets=targets, epochs=1, micro_batch=0)
    with pytest.raises(AffineQuantError):
        trainer.train(inputs=[], targets=[], epochs=1)
    with pytest.raises(AffineQuantError):
        AffineQuantBlockTrainer(block, specs, activation_peaks=act, weight_peaks=wgt, alpha=2.0)
    with pytest.raises(AffineQuantError):
        AffineQuantBlockTrainer(block, specs, activation_peaks=act, weight_peaks=wgt, stability_factor=-0.1)
