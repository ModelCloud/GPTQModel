# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room numerical tests for the SliM-LLM solver."""

from __future__ import annotations

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import SlimLLMConfig
from gptqmodel.quantization.slim_llm import (
    SlimLLM,
    fit_slim_llm_weight,
    quantize_slim_llm_group,
    select_slim_llm_bits,
)


def _hessian_from(activation: torch.Tensor) -> torch.Tensor:
    return (2.0 / activation.shape[0]) * (activation.t() @ activation)


def _damped_factor(hessian: torch.Tensor, damp_percent: float = 0.01):
    h = hessian.to(torch.float64).clone()
    damp = float(damp_percent) * torch.mean(torch.diag(h))
    h.diagonal().add_(damp)
    chol = torch.linalg.cholesky(h)
    inv = torch.cholesky_inverse(chol)
    upper = torch.linalg.cholesky(inv, upper=True)
    return upper


def _simple_quantize(values: torch.Tensor, bits: int):
    rows, columns = values.shape
    if bits == 1:
        center = values.mean(dim=1, keepdim=True)
        scale = (values - center).abs().mean(dim=1, keepdim=True)
        codes = (values >= center).to(torch.int64)
        decoded = center + (2 * codes - 1) * scale
        return decoded, center.squeeze(1), scale.squeeze(1)
    minimum = torch.minimum(values.amin(dim=1, keepdim=True), torch.zeros(1, 1))
    maximum = torch.maximum(values.amax(dim=1, keepdim=True), torch.zeros(1, 1))
    span = maximum - minimum
    zero_rows = span == 0
    safe = torch.where(zero_rows, torch.ones_like(span), span)
    max_code = (1 << bits) - 1
    scale = safe / max_code
    zero = torch.round(-minimum / scale)
    codes = (values / scale + zero).round().clamp_(0, max_code)
    decoded = scale * (codes - zero)
    scale = torch.where(zero_rows, torch.ones_like(scale), scale)
    zero = torch.where(zero_rows, torch.zeros_like(zero), zero)
    decoded = torch.where(zero_rows, torch.zeros_like(decoded), decoded)
    return decoded, scale.squeeze(1), zero.squeeze(1)


def test_select_bits_assigns_low_and_high_to_salience_edges():
    group_size = 4
    weight = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 2.0, -1.5, 0.5, 1.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.5, -2.0, 0.5],
        ],
        dtype=torch.float32,
    )
    activation = torch.randn(32, 8, generator=torch.Generator().manual_seed(4))
    hessian = _hessian_from(activation)
    group_bits, stats = select_slim_llm_bits(
        weight,
        hessian=hessian,
        activation=activation,
        bits=2,
        group_size=group_size,
        use_sba=True,
        tau_radius=0.1,
        tau_steps=8,
    )
    assert group_bits.tolist() == [1, 3]
    assert stats["pair_count"] == 1
    assert stats["selected_p"] == 1


def test_select_bits_keeps_uniform_when_kl_is_tied():
    weight = torch.randn(3, 8, generator=torch.Generator().manual_seed(7))
    activation = torch.zeros(16, 8)
    hessian = torch.eye(8)
    group_bits, stats = select_slim_llm_bits(
        weight,
        hessian=hessian,
        activation=activation,
        bits=3,
        group_size=4,
        use_sba=True,
        tau_radius=0.1,
        tau_steps=4,
    )
    assert group_bits.tolist() == [3, 3]
    assert stats["selected_p"] == 0
    assert stats["kl"] == pytest.approx(0.0)


def test_select_bits_disabled_returns_uniform_base_width():
    weight = torch.randn(2, 12, generator=torch.Generator().manual_seed(9))
    activation = torch.randn(8, 12, generator=torch.Generator().manual_seed(10))
    group_bits, stats = select_slim_llm_bits(
        weight,
        hessian=_hessian_from(activation),
        activation=activation,
        bits=3,
        group_size=4,
        use_sba=False,
    )
    assert group_bits.tolist() == [3, 3, 3]
    assert stats["selected_p"] == 0


def test_sqc_matches_independent_tau_search_oracle():
    weights = torch.tensor(
        [[-0.7, -0.2, 0.1, 0.3, 0.5, 0.7, 1.4, -0.4, 0.0, 0.2, -0.1, 0.6]],
        dtype=torch.float32,
    )
    bits = 3
    radius = 0.1
    steps = 4
    salience_weight = 3.0
    codes, scales, zeros = quantize_slim_llm_group(
        weights,
        bits=bits,
        use_sqc=True,
        salience_weight=salience_weight,
        tau_radius=radius,
        tau_steps=steps,
    )
    row = weights[0].to(torch.float64)
    mean = row.mean()
    std = row.std(unbiased=False)
    salient = (row - mean).abs() > 3.0 * std
    if not bool(salient.any()):
        salient = torch.zeros_like(salient, dtype=torch.bool)
    low = min(float(row.min()), 0.0)
    high = max(float(row.max()), 0.0)
    max_code = (1 << bits) - 1
    best = None
    for tau in torch.linspace(1.0 - radius, 1.0 + radius, 2 * steps + 1).tolist():
        scale = tau * (high - low) / max_code
        zero = round(-tau * low / scale)
        code = torch.clamp(torch.round(row / scale) + zero, 0, max_code)
        decoded = scale * (code - zero)
        loss = float(((row - decoded) ** 2 * torch.where(salient, salience_weight, 1.0)).sum())
        if best is None or loss < best[0]:
            best = (loss, scale, zero, code.to(torch.int64))
    _, expected_scale, expected_zero, expected_codes = best
    assert int(zeros[0]) == expected_zero
    assert float(scales[0]) == pytest.approx(expected_scale, rel=1e-6, abs=1e-8)
    assert codes[0].tolist() == expected_codes.tolist()


def test_one_bit_group_has_exactly_two_levels():
    weights = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]])
    codes, scales, zeros = quantize_slim_llm_group(weights, bits=1, use_sqc=True)
    center = float(weights.mean())
    amplitude = float((weights - center).abs().mean())
    assert float(zeros[0]) == pytest.approx(center)
    assert float(scales[0]) == pytest.approx(amplitude)
    decoded = float(zeros[0]) + (2 * codes[0].to(torch.float32) - 1) * float(scales[0])
    unique = sorted(set(decoded.tolist()))
    assert len(unique) == 2
    assert unique[0] == pytest.approx(center - amplitude)
    assert unique[1] == pytest.approx(center + amplitude)
    assert set(codes[0].tolist()) == {0, 1}


def test_fit_reduces_calibration_output_error_and_roundtrips_codec():
    out_features, in_features = 6, 12
    generator = torch.Generator().manual_seed(17)
    weight = torch.randn(out_features, in_features, generator=generator)
    activation = torch.randn(24, in_features, generator=generator)
    hessian = _hessian_from(activation)
    result = fit_slim_llm_weight(
        weight,
        hessian=hessian,
        activation=activation,
        bits=2,
        group_size=4,
        use_sba=True,
        use_sqc=True,
        tau_radius=0.1,
        tau_steps=6,
        damp_percent=0.01,
    )
    assert result.group_bits.shape == (3,)
    assert set(result.group_bits.tolist()) <= {1, 2, 3}
    assert result.group_bits.tolist().count(1) == result.group_bits.tolist().count(3)
    assert result.quantized_weight.shape == weight.shape

    target = activation @ weight.t()
    fitted = activation @ result.quantized_weight.t()
    uniform = torch.zeros_like(weight)
    for index in range(3):
        start, stop = index * 4, (index + 1) * 4
        decoded, _, _ = _simple_quantize(weight[:, start:stop], 2)
        uniform[:, start:stop] = decoded
    rtn_error = float(((target - activation @ uniform.t()) ** 2).sum())
    fit_error = float(((target - fitted) ** 2).sum())
    assert fit_error < rtn_error

    decoded = result.decode(dtype=torch.float64)
    torch.testing.assert_close(decoded, result.quantized_weight.to(torch.float64), rtol=0, atol=1e-5)

    repeat = fit_slim_llm_weight(
        weight,
        hessian=hessian,
        activation=activation,
        bits=2,
        group_size=4,
        use_sba=True,
        use_sqc=True,
        tau_radius=0.1,
        tau_steps=6,
        damp_percent=0.01,
    )
    assert torch.equal(repeat.group_bits, result.group_bits)
    assert torch.equal(repeat.codes, result.codes)
    assert torch.equal(repeat.scales, result.scales)
    assert torch.equal(repeat.zeros, result.zeros)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_solver_matches_cpu_on_accelerator():
    weight = torch.randn(4, 8, generator=torch.Generator().manual_seed(31))
    activation = torch.randn(12, 8, generator=torch.Generator().manual_seed(32))
    hessian = _hessian_from(activation)
    kwargs = {
        "bits": 2,
        "group_size": 4,
        "use_sba": True,
        "use_sqc": True,
        "tau_radius": 0.1,
        "tau_steps": 4,
        "damp_percent": 0.01,
    }
    cpu = fit_slim_llm_weight(weight, hessian=hessian, activation=activation, **kwargs)
    gpu = fit_slim_llm_weight(
        weight.cuda(), hessian=hessian.cuda(), activation=activation.cuda(), **kwargs
    )
    assert torch.equal(gpu.group_bits.cpu(), cpu.group_bits)
    assert torch.equal(gpu.codes.cpu(), cpu.codes)
    torch.testing.assert_close(gpu.scales.cpu(), cpu.scales, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gpu.zeros.cpu(), cpu.zeros, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_fused_block_feedback_matches_eager_column_feedback():
    from gptqmodel.quantization.gptq_cuda import block_update_available

    if not block_update_available():
        pytest.skip("native block update is unavailable on this accelerator")
    weight = torch.randn(
        16, 256, generator=torch.Generator().manual_seed(41)
    ).cuda()
    activation = torch.randn(
        64, 256, generator=torch.Generator().manual_seed(42)
    ).cuda()
    hessian = _hessian_from(activation)
    kwargs = {
        "bits": 3,
        "group_size": 128,
        "use_sba": False,
        "use_sqc": False,
        "damp_percent": 0.01,
    }
    eager = fit_slim_llm_weight(
        weight, hessian=hessian, activation=activation, use_fused_block=False, **kwargs
    )
    fused = fit_slim_llm_weight(
        weight, hessian=hessian, activation=activation, use_fused_block=True, **kwargs
    )
    assert torch.equal(fused.codes, eager.codes)
    assert torch.equal(fused.scales, eager.scales)
    assert torch.equal(fused.zeros, eager.zeros)
    assert torch.equal(fused.quantized_weight, eager.quantized_weight)



@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sba_projection_ignores_ambient_autocast(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("accelerator unavailable")
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(3, 8, generator=generator).to(device)
    activation = torch.randn(16, 8, generator=generator).to(device)
    hessian = _hessian_from(activation)
    kwargs = {"hessian": hessian, "activation": activation, "bits": 3, "group_size": 4}
    reference, reference_stats = select_slim_llm_bits(weight, **kwargs)
    dtype = torch.bfloat16 if device == "cpu" else torch.float16
    with torch.autocast(device, dtype=dtype):
        actual, actual_stats = select_slim_llm_bits(weight, **kwargs)
        assert torch.is_autocast_enabled(device)
    assert torch.equal(actual, reference)
    assert actual_stats["kl_by_p"] == reference_stats["kl_by_p"]


def test_unobserved_weights_cannot_change_live_group_grid():
    activation = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    weight = torch.tensor([[1., 0.5, 0., 0.], [-1., 0.25, 0., 0.]])
    different_dead_weights = weight.clone()
    different_dead_weights[:, 2:] = 1000.
    hessian = _hessian_from(activation)
    kwargs = {"hessian": hessian, "activation": activation, "bits": 3, "group_size": 4}
    reference = fit_slim_llm_weight(weight, **kwargs)
    actual = fit_slim_llm_weight(different_dead_weights, **kwargs)
    expected = activation.double() @ reference.decode().t()
    assert expected.abs().max() > 0
    torch.testing.assert_close(activation.double() @ actual.decode().t(), expected, atol=0, rtol=0)

    # With no signal at all, preserve the weight-only fallback.
    no_signal = fit_slim_llm_weight(weight, **{**kwargs, "hessian": torch.zeros_like(hessian)})
    uncaptured = fit_slim_llm_weight(weight, **{**kwargs, "hessian": None})
    assert torch.equal(no_signal.codes, uncaptured.codes)



def test_sba_capture_uses_batch_order_not_worker_completion():
    module = torch.nn.Linear(2, 1)
    config = SlimLLMConfig(sba_tokens=8, offload=OffloadConfig(enabled=False))

    def capture(order):
        task = SlimLLM(module, qcfg=config)
        for index in order:
            task.add_batch(torch.tensor([[index + 1., 1.]]), None, batch_index=index)
        return task.slim_activation()

    ascending = capture(range(12))
    descending = capture(reversed(range(12)))
    assert ascending.shape == (8, 2)
    assert torch.equal(ascending, descending)
    torch.testing.assert_close(ascending[:, 0], torch.arange(5., 13.))
