# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""ReCast solver math against independent FP64 scalar oracles."""

from __future__ import annotations

import math

import pytest
import torch

from gptqmodel.quantization import recast
from gptqmodel.quantization import recast_codec as codec


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("high,expected", [(100_000.0, 99_968.0), (2.0 ** -26, 0.0), (0.5, 0.5)])
def test_grid_search_can_finalize_at_fp16_scale_limits(device, high, expected):
    weight = torch.tensor([[0.0, high]], device=device)
    grid = recast.initialize_recast_grid(
        weight, torch.ones(2, device=device), clip_ratios=(1.0,)
    )
    result = recast.finalize_recast_quantization(weight, grid.scales, grid.zeros)

    assert torch.isfinite(result.scales).all()
    assert (result.scales != 0).all()
    torch.testing.assert_close(
        result.quantized_weight, torch.tensor([[0.0, expected]], device=device), rtol=0, atol=0
    )


def _clip_ratios(clip_min=0.35, clip_max=1.0, clip_step=0.05):
    count = int(round((clip_max - clip_min) / clip_step)) + 1
    return [clip_min + index * clip_step for index in range(count)]


def _oracle_grid_init(weight, h, bits, group_size, mode):
    rows, columns = weight.shape
    step = columns if group_size is None or group_size <= 0 else group_size
    groups = (columns + step - 1) // step
    max_code = (1 << bits) - 1
    z0 = 1 << (bits - 1)
    if mode == "signed":
        z_candidates = [float(z0), float(z0 - 1)]
    elif mode == "ternary":
        z_candidates = [1.0]
    else:
        z_candidates = [i / 2.0 for i in range(2 * max_code + 1)]
    ratios = _clip_ratios()
    scales = [[0.0] * groups for _ in range(rows)]
    zeros = [[0.0] * groups for _ in range(rows)]
    codes = [[0] * columns for _ in range(rows)]
    for row in range(rows):
        for group in range(groups):
            start = group * step
            stop = min(start + step, columns)
            values = [float(weight[row, index]) for index in range(start, stop)]
            energies = [float(h[index]) for index in range(start, stop)]
            if max(abs(value) for value in values) == 0.0:
                if mode == "signed":
                    fallback_z = float(z0)
                elif mode == "ternary":
                    fallback_z = 1.0
                else:
                    fallback_z = 0.0
                scales[row][group] = 1.0
                zeros[row][group] = fallback_z
                for index in range(start, stop):
                    codes[row][index] = int(fallback_z)
                continue
            best = None
            for zero in z_candidates:
                low = max(-min(values), 0.0)
                high = max(max(values), 0.0)
                terms = []
                if zero > 0:
                    terms.append(low / zero)
                if max_code - zero > 0:
                    terms.append(high / (max_code - zero))
                if not terms:
                    continue
                bound = max(terms)
                for ratio in ratios:
                    scale = ratio * bound
                    if not math.isfinite(scale) or scale <= 0:
                        continue
                    group_codes = []
                    error = 0.0
                    for value, energy in zip(values, energies):
                        quotient = value / scale + zero
                        code = max(0, min(max_code, round(quotient)))
                        group_codes.append(code)
                        error += energy * (value - scale * (code - zero)) ** 2
                    if best is None or error < best[0]:
                        best = (error, zero, scale, group_codes)
            assert best is not None
            _, zero, scale, group_codes = best
            scales[row][group] = scale
            zeros[row][group] = zero
            for offset, code in enumerate(group_codes):
                codes[row][start + offset] = code
    return scales, zeros, codes


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "weight_rows,energies,bits,group_size,mode",
    [
        ([[-1.0, 1.0]], [1.0, 1.0], 2, -1, "signed"),
        ([[-0.2, 0.2, 0.7]], [1.0, 1.0, 1.0], 2, 3, "asymmetric"),
        ([[-0.5, 0.0, 0.5]], [1.0, 1.0, 1.0], 2, 3, "ternary"),
        ([[-1.2, 0.4, 0.9, 1.7, -0.3]], [1.0, 4.0, 0.5, 2.0, 0.25], 3, 2, "signed"),
        ([[-0.4, 0.1, 0.8, 0.2, -0.7]], [0.5, 2.0, 1.0, 0.25, 3.0], 4, 4, "asymmetric"),
    ],
)
def test_initialize_recast_grid_matches_scalar_oracle(
    device, weight_rows, energies, bits, group_size, mode
):
    weight = torch.tensor(weight_rows, dtype=torch.float64, device=device)
    h = torch.tensor(energies, dtype=torch.float64, device=device)
    grid = recast.initialize_recast_grid(
        weight, h, bits=bits, group_size=group_size, mode=mode
    )
    expected_scales, expected_zeros, expected_codes = _oracle_grid_init(
        weight.cpu(), h.cpu(), bits, group_size, mode
    )
    assert grid.scales.dtype == torch.float64
    assert torch.allclose(
        grid.scales.cpu(),
        torch.tensor(expected_scales, dtype=torch.float64),
        atol=1e-10,
        rtol=1e-10,
    )
    assert torch.allclose(
        grid.zeros.cpu(),
        torch.tensor(expected_zeros, dtype=torch.float64),
        atol=1e-10,
        rtol=1e-10,
    )
    assert grid.codes.cpu().tolist() == expected_codes


def test_grid_init_tie_order_and_all_zero_group():
    weight = torch.tensor([[-1.0, 1.0]], dtype=torch.float64)
    h = torch.tensor([1.0, 1.5], dtype=torch.float64)
    grid = recast.initialize_recast_grid(
        weight, h, bits=2, group_size=-1, mode="signed"
    )
    assert grid.zeros.tolist() == [[2.0]]
    assert grid.scales.tolist() == [[1.0]]
    assert grid.codes.tolist() == [[1, 3]]

    zero_grid = recast.initialize_recast_grid(
        torch.zeros((1, 4), dtype=torch.float64),
        torch.ones(4, dtype=torch.float64),
        bits=2,
        group_size=2,
        mode="signed",
    )
    assert zero_grid.scales.tolist() == [[1.0, 1.0]]
    assert zero_grid.zeros.tolist() == [[2.0, 2.0]]
    assert zero_grid.codes.tolist() == [[2, 2, 2, 2]]


def test_grid_init_skips_dead_channel_energy():
    weight = torch.tensor([[0.0, 1.2]], dtype=torch.float64)
    live = torch.tensor([0.0, 1.0], dtype=torch.float64)
    dead = torch.tensor([1.0, 1.0], dtype=torch.float64)
    grid_live = recast.initialize_recast_grid(
        weight, live, bits=2, group_size=-1, mode="signed"
    )
    grid_dead = recast.initialize_recast_grid(
        weight, dead, bits=2, group_size=-1, mode="signed"
    )
    assert grid_live.scales.tolist() == grid_dead.scales.tolist()
    assert grid_live.codes.tolist() == grid_dead.codes.tolist()


def _oracle_penalty(weight, scales, zeros, h, bits, group_size, mode):
    rows, columns = weight.shape
    step = columns if group_size <= 0 else group_size
    max_code = float((1 << bits) - 1)
    z0 = float(1 << (bits - 1)) if mode == "signed" else 1.0
    numerator = 0.0
    denominator = 0.0
    for row in range(rows):
        for column in range(columns):
            group = column // step
            scale = float(scales[row, group])
            zero = float(zeros[row, group]) if zeros is not None else z0
            value = float(weight[row, column])
            v = value / scale + zero
            vbar = min(max(v, 0.0), max_code)
            e = scale / math.pi * math.sin(math.pi * vbar) + scale * (v - vbar)
            energy = float(h[column])
            numerator += energy * e * e
            denominator += energy * value * value
    if denominator == 0.0:
        return None
    return numerator / denominator


@pytest.mark.parametrize("device", DEVICES)
def test_grid_penalty_value_and_gradients(device):
    weight = torch.tensor(
        [[0.2, 1.4, -0.3, 2.6], [-0.7, 0.8, 1.1, -1.9]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    scales = torch.tensor(
        [[0.5, 0.75], [0.6, 0.5]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    zeros = torch.tensor(
        [[1.0, 2.0], [1.0, 2.0]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    h = torch.tensor([1.0, 0.5, 2.0, 0.25], dtype=torch.float64, device=device)
    penalty = recast.recast_grid_penalty(
        weight, scales, zeros, h, bits=2, group_size=2, mode="signed"
    )
    expected = _oracle_penalty(
        weight.detach().cpu(),
        scales.detach().cpu(),
        zeros.detach().cpu(),
        h.cpu(),
        2,
        2,
        "signed",
    )
    assert penalty.item() == pytest.approx(expected, rel=1e-10, abs=1e-10)

    grad_weight, grad_scales, grad_zeros = torch.autograd.grad(
        penalty, (weight, scales, zeros)
    )
    eps = 1e-6
    base_weight = weight.detach().cpu()
    base_scales = scales.detach().cpu()
    base_zeros = zeros.detach().cpu()
    for tensor, grad in (
        (weight, grad_weight),
        (scales, grad_scales),
        (zeros, grad_zeros),
    ):
        flat = tensor.detach().cpu().reshape(-1)
        grad_flat = grad.detach().cpu().reshape(-1)
        for index in range(min(flat.numel(), 4)):
            w_plus, w_minus = base_weight.clone(), base_weight.clone()
            s_plus, s_minus = base_scales.clone(), base_scales.clone()
            z_plus, z_minus = base_zeros.clone(), base_zeros.clone()
            if tensor is weight:
                w_plus.reshape(-1)[index] += eps
                w_minus.reshape(-1)[index] -= eps
            elif tensor is scales:
                s_plus.reshape(-1)[index] += eps
                s_minus.reshape(-1)[index] -= eps
            else:
                z_plus.reshape(-1)[index] += eps
                z_minus.reshape(-1)[index] -= eps
            p_plus = _oracle_penalty(w_plus, s_plus, z_plus, h.cpu(), 2, 2, "signed")
            p_minus = _oracle_penalty(
                w_minus, s_minus, z_minus, h.cpu(), 2, 2, "signed"
            )
            numeric = (p_plus - p_minus) / (2 * eps)
            assert grad_flat[index].item() == pytest.approx(
                numeric, rel=1e-4, abs=1e-6
            )


def test_grid_penalty_half_grid_outside_range_and_zero_energy():
    weight = torch.tensor([[0.5, 1.0, 2.0, 4.0]], dtype=torch.float64)
    scales = torch.tensor([[1.0]], dtype=torch.float64)
    zeros = torch.tensor([[0.5]], dtype=torch.float64)

    def oracle(w):
        total = 0.0
        for value in w:
            v = value / 1.0 + 0.5
            vbar = min(max(v, 0.0), 3.0)
            e = 1.0 / math.pi * math.sin(math.pi * vbar) + (v - vbar)
            total += e * e
        denom = sum(value * value for value in w)
        return total / denom if denom else None

    penalty = recast.recast_grid_penalty(
        weight,
        scales,
        zeros,
        torch.ones(4, dtype=torch.float64),
        bits=2,
        group_size=-1,
        mode="asymmetric",
    )
    assert penalty.item() == pytest.approx(oracle(weight[0].tolist()), rel=1e-12)

    grid_only = torch.tensor([[0.5]], dtype=torch.float64)
    penalty_grid = recast.recast_grid_penalty(
        grid_only,
        torch.tensor([[1.0]], dtype=torch.float64),
        torch.tensor([[0.5]], dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
        bits=2,
        group_size=-1,
        mode="asymmetric",
    )
    assert penalty_grid.item() == pytest.approx(0.0, abs=1e-12)

    zero_weight = recast.recast_grid_penalty(
        torch.zeros((1, 2), dtype=torch.float64),
        torch.ones((1, 1), dtype=torch.float64),
        torch.tensor([[0.5]], dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        bits=2,
        group_size=-1,
        mode="asymmetric",
    )
    assert zero_weight is None
    zero_energy = recast.recast_grid_penalty(
        weight,
        scales,
        zeros,
        torch.zeros(4, dtype=torch.float64),
    bits=2,
    group_size=-1,
    mode="asymmetric",
    )
    assert zero_energy is None


@pytest.mark.parametrize("device", DEVICES)
def test_token_loss_matches_scalar_oracle(device):
    produced = torch.tensor(
        [[[0.5, -0.5], [1.0, 2.0]], [[0.0, 0.0], [3.0, 1.0]]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    target = torch.tensor(
        [[[1.0, 0.0], [0.0, 0.0]], [[0.5, -0.5], [1.0, 2.0]]],
        dtype=torch.float64,
        device=device,
    )
    keep_mask = torch.tensor([[True, False], [True, True]])
    loss = recast.recast_token_loss(
        produced, target, keep_mask=keep_mask, token_floor=1e-8
    )
    expected = 0.0
    count = 0
    for batch in range(2):
        for token in range(2):
            if not bool(keep_mask[batch, token]):
                continue
            diff = produced[batch, token].detach().cpu() - target[batch, token].cpu()
            ref = target[batch, token].cpu()
            num = float((diff * diff).sum())
            den = max(float((ref * ref).sum()), 1e-8)
            expected += num / den
            count += 1
    expected /= count
    assert loss.item() == pytest.approx(expected, rel=1e-12, abs=1e-12)

    zero_target = torch.zeros_like(produced)
    zero_loss = recast.recast_token_loss(
        torch.ones_like(produced), zero_target, token_floor=1e-8
    )
    assert torch.isfinite(zero_loss).all()

    grad = torch.autograd.grad(loss, produced)[0]
    assert torch.isfinite(grad).all()
    assert grad[0, 1].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape,target_value,prediction",
    [
        ((1, 4096), 1.0, 1e18),  # Unnormalized squared residual sum overflows.
        ((1, 4096), 0.0, 1e12),  # The token floor sets the denominator.
        ((1, 1), 4.0, 6e19),  # The token norm's gradient overflows before rescaling.
        ((2, 1), 4.0, 6e19),  # The sum of token losses overflows before averaging.
    ],
)
def test_token_loss_large_prediction_matches_wide_gradients(device, shape, target_value, prediction):
    target = torch.full(shape, target_value, dtype=torch.float32, device=device, requires_grad=True)
    produced = torch.full_like(target, prediction, requires_grad=True)
    wide = produced.detach().double().requires_grad_()
    ref = target.detach().double().requires_grad_()
    expected = ((wide - ref).square().sum(-1) / ref.square().sum(-1).clamp_min(1e-8)).mean()

    loss = recast.recast_token_loss(produced, target)
    torch.testing.assert_close(loss, expected.float(), atol=0, rtol=1e-6)
    actual_grad = torch.autograd.grad(loss, (produced, target))
    expected_grad = torch.autograd.grad(expected, (wide, ref))
    for actual, reference in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, reference.float(), atol=0, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("amplitude", [1e20, 2e38])
def test_token_loss_handles_large_finite_activations(device, amplitude):
    target = torch.tensor([[amplitude, -amplitude]], dtype=torch.float32, device=device)
    produced = torch.tensor([[-amplitude, 0]], dtype=torch.float32, device=device, requires_grad=True)
    reference = produced.detach().double().requires_grad_()
    target_wide = target.double()
    expected = ((reference - target_wide).square().sum(-1) / target_wide.square().sum(-1)).mean()

    loss = recast.recast_token_loss(produced, target)

    torch.testing.assert_close(loss, expected.float(), atol=0, rtol=1e-6)
    grad = torch.autograd.grad(loss, produced)[0]
    expected_grad = torch.autograd.grad(expected, reference)[0].float()
    torch.testing.assert_close(grad, expected_grad, atol=0, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ("signed", "asymmetric", "ternary"))
def test_rtn_finalize_uses_fp16_grid_and_codec(device, mode):
    bits = 2
    columns, group_size, rows = 6, 4, 2
    groups = codec.recast_group_count(columns, group_size)
    weight = torch.tensor(
        [
            [0.1, 0.4, -0.2, 0.7, 0.3, -0.6],
            [0.2, -0.3, 0.5, 0.1, 0.6, -0.4],
        ],
        dtype=torch.float32,
        device=device,
    )
    scales = torch.tensor(
        [[0.5, 0.25], [0.4, 0.3]], dtype=torch.float32, device=device
    )
    zeros = (
        torch.tensor([[1.5, 0.5], [1.0, 2.0]], dtype=torch.float32, device=device)
        if mode == "asymmetric"
        else None
    )
    result = recast.finalize_recast_quantization(
        weight,
        scales,
        zeros,
        bits=bits,
        group_size=group_size,
        mode=mode,
        quantizer="rtn",
    )
    assert result.codes.dtype == torch.uint8
    assert result.scales.dtype == torch.float16
    assert result.codes.shape == (rows, codec.recast_packed_bytes(columns, bits, mode))
    assert result.scales.shape == (rows, groups)
    if mode == "asymmetric":
        assert result.zeros is not None and result.zeros.dtype == torch.float16
    else:
        assert result.zeros is None
    assert result.quantized_weight.shape == (rows, columns)
    assert torch.isfinite(result.quantized_weight).all()
    decoded = codec.decode_recast_weight(
        result.codes,
        result.scales,
        result.zeros,
        in_features=columns,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=torch.float32,
        out_features=rows,
    )
    torch.testing.assert_close(result.quantized_weight, decoded, rtol=0, atol=0)


def _oracle_gptq(weight, hessian, scales, zeros, bits, group_size, mode, damping):
    rows, columns = weight.shape
    work = torch.float64
    w = weight.to(work).clone()
    h = hessian.to(work)
    diag = torch.diagonal(h)
    mean_diag = diag.mean()
    if float(mean_diag) <= 0:
        return codec.encode_recast_codes(
            weight, scales, zeros, group_size=group_size, bits=bits, mode=mode
        )
    hd = h + damping * mean_diag * torch.eye(columns, dtype=work, device=h.device)
    hinv = torch.linalg.inv(hd)
    r = torch.linalg.cholesky(hinv, upper=True)
    step = columns if group_size <= 0 else group_size
    z0 = 1 << (bits - 1) if mode == "signed" else 1
    max_code = (1 << bits) - 1
    out = torch.zeros((rows, columns), dtype=torch.int64, device=weight.device)
    scales_w = scales.to(work)
    zeros_w = None if zeros is None else zeros.to(work)
    for i in range(columns):
        group = i // step
        s = scales_w[:, group]
        z = torch.full_like(s, z0) if zeros_w is None else zeros_w[:, group]
        v = w[:, i] / s + z
        qcode = torch.clamp(torch.round(v), 0, max_code).to(torch.int64)
        out[:, i] = qcode
        q = s * (qcode.to(work) - z)
        delta = (w[:, i] - q) / r[i, i]
        w[:, i:] = w[:, i:] - delta[:, None] * r[i, i:][None, :]
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_gptq_fixed_grid_matches_independent_schur_oracle(device, monkeypatch):
    monkeypatch.setattr(recast, "_GPTQ_BLOCK_SIZE", 3)
    weight = torch.tensor(
        [[0.2, 1.4, -0.3, 2.6], [-0.7, 0.8, 1.1, -1.9]],
        dtype=torch.float64,
        device=device,
    )
    x = torch.tensor(
        [
            [1.0, 0.2, -0.5, 0.3],
            [0.0, 1.0, 0.4, -0.2],
            [-0.3, 0.5, 1.0, 0.1],
            [0.2, -0.1, 0.3, 1.0],
        ],
        dtype=torch.float64,
        device=device,
    )
    h = x.T @ x
    scales = torch.tensor(
        [[0.5, 0.75], [0.6, 0.5]], dtype=torch.float64, device=device
    )
    zeros = torch.tensor(
        [[1.0, 2.0], [1.0, 2.0]], dtype=torch.float64, device=device
    )
    for mode, z in (("signed", None), ("asymmetric", zeros)):
        actual = recast.fixed_grid_gptq(
            weight,
            h,
            scales,
            z,
            bits=2,
            group_size=2,
            mode=mode,
            damping=0.01,
            work_dtype=torch.float64,
        )
        expected = _oracle_gptq(
            weight, h, scales, z, 2, 2, mode, 0.01
        )
        assert actual.cpu().tolist() == expected.cpu().tolist()


@pytest.mark.parametrize("singular", [False, True])
def test_gptq_fixed_grid_degenerate_hessian_falls_back_to_rtn(singular):
    weight = torch.tensor([[0.2, 1.4, -0.3, 2.6]], dtype=torch.float64)
    h = torch.zeros((4, 4), dtype=torch.float64)
    if singular:
        h.fill_(1.0)
    scales = torch.tensor([[0.5, 0.75]], dtype=torch.float64)
    actual = recast.fixed_grid_gptq(
        weight,
        h,
        scales,
        None,
        bits=2,
        group_size=2,
        mode="signed",
        damping=0.0,
        work_dtype=torch.float64,
    )
    expected = codec.encode_recast_codes(
        weight, scales, None, group_size=2, bits=2, mode="signed"
    )
    assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize("error", [RuntimeError, torch.OutOfMemoryError])
def test_gptq_fixed_grid_propagates_backend_errors(monkeypatch, error):
    def fail_factorization(matrix):
        raise error("factorization backend failed")

    monkeypatch.setattr(recast, "cholesky_upper", fail_factorization)
    with pytest.raises(error, match="factorization backend failed"):
        recast.fixed_grid_gptq(
            torch.ones(1, 2), torch.eye(2), torch.ones(1, 1), None,
            bits=2, group_size=2, mode="signed", damping=0.01,
        )
