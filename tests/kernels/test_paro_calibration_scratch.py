# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Paro calibration pseudo-quantization and export transient scratch regressions.

"""Regression tests for Paro calibration export and reference STE scratch.

``pseudo_quantize_dequant(use_ste=False)`` used to materialize the scaled,
rounded, shifted, clamped and dequantized planes as separate full-size tensors,
and ``_ParoOptimLinear._export_runtime_state`` kept the transformed weight alive
through the inverse rotation while also materializing a second full-size
pseudo-weight product.  These tests pin the bounded peaks and the bitwise
behavior of the in-place reference path.
"""

import pytest
import torch

from gptqmodel.quantization.paro import optimization as paro_optimization
from gptqmodel.utils.paro import (
    build_identity_rotation_buffers,
)


MIB = 1024**2

requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required for Paro calibration scratch tests",
)


def _peak_delta(fn) -> int:
    """Return the peak device allocation made by ``fn`` over its live inputs."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del result
    torch.cuda.synchronize()
    return peak


def _out_of_place_pseudo_quantize(weight, *, bits, group_size, sym, scale, zero_point=None):
    """Composed out-of-place reference for FP32 weights (unbounded code grid)."""
    view = weight.reshape(-1, group_size)
    bounded = scale.clamp(min=1e-5, max=1e5)
    if sym:
        qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        quant = torch.round(view / bounded).clamp(qmin, qmax)
        return (quant * bounded).reshape_as(weight)
    qmax = 2**bits - 1
    round_zero = torch.round(zero_point).neg().clamp(0, qmax)
    quant = (torch.round(view / bounded) + round_zero).clamp(0, qmax)
    return ((quant - round_zero) * bounded).reshape_as(weight)


def _out_of_place_pseudo_quantize_typed(weight, *, bits, group_size, sym, scale, zero_point=None):
    """Composed out-of-place reference using the finite-code bounds helper."""
    view = weight.reshape(-1, group_size)
    bounded = paro_optimization._clamp_scale(scale, 1e-5, 1e5)
    if sym:
        qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        code_lo, code_hi = paro_optimization._finite_code_bounds_for_weight(
            weight, bounded, torch.zeros_like(bounded), qmin, qmax, sym=True
        )
        quant = torch.clamp(torch.round(view / bounded), code_lo, code_hi)
        return (quant * bounded).reshape_as(weight).to(weight.dtype)
    qmin, qmax = 0, 2**bits - 1
    round_zero = torch.clamp(-torch.round(zero_point), qmin, qmax)
    code_lo, code_hi = paro_optimization._finite_code_bounds_for_weight(
        weight, bounded, round_zero, qmin, qmax, sym=False
    )
    quant = torch.clamp(torch.round(view / bounded) + round_zero, code_lo, code_hi)
    return ((quant - round_zero) * bounded).reshape_as(weight).to(weight.dtype)


def _boundary_weight(rows: int, columns: int, device: torch.device) -> torch.Tensor:
    values = torch.tensor(
        [
            -3.5,
            -2.5,
            -1.5,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.5,
            2.5,
            3.5,
            -0.5000001,
            -0.4999999,
            0.4999999,
            0.5000001,
            -1.5000001,
            -1.4999999,
            1.4999999,
            1.5000001,
            -16.0,
            16.0,
            -100.0,
            100.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    repeats = (rows * columns + values.numel() - 1) // values.numel()
    return values.repeat(repeats)[: rows * columns].reshape(rows, columns)


@pytest.mark.parametrize("sym", [False, True])
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_paro_pseudo_quantize_in_place_matches_out_of_place_boundaries(sym, bits, group_size):
    """The in-place reference path must be bitwise equal at rounding boundaries."""
    rows = 7
    columns = group_size * 3
    weight = _boundary_weight(rows, columns, torch.device("cpu"))
    groups = rows * columns // group_size
    scale = torch.linspace(0.01, 0.2, steps=groups, dtype=torch.float32).reshape(groups, 1)
    zero_point = None if sym else torch.linspace(-3.0, 3.0, steps=groups, dtype=torch.float32).reshape(groups, 1)

    expected = _out_of_place_pseudo_quantize(
        weight,
        bits=bits,
        group_size=group_size,
        sym=sym,
        scale=scale,
        zero_point=zero_point,
    )
    actual = paro_optimization.pseudo_quantize_dequant(
        weight,
        bits=bits,
        group_size=group_size,
        sym=sym,
        scale=scale,
        zero_point_float=zero_point,
        use_ste=False,
    )
    assert torch.equal(actual, expected)
    assert actual.dtype == weight.dtype


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sym", [False, True])
def test_paro_pseudo_quantize_in_place_matches_typed_rounding(dtype, sym):
    """Low-precision weights keep the same code clamp and final dtype cast."""
    rows, columns, group_size, bits = 6, 96, 32, 4
    weight = _boundary_weight(rows, columns, torch.device("cpu")).to(dtype)
    groups = rows * columns // group_size
    scale = torch.linspace(0.02, 0.2, steps=groups, dtype=torch.float32).reshape(groups, 1)
    zero_point = None if sym else torch.linspace(-3.0, 3.0, steps=groups, dtype=torch.float32).reshape(groups, 1)
    expected = _out_of_place_pseudo_quantize_typed(
        weight,
        bits=bits,
        group_size=group_size,
        sym=sym,
        scale=scale,
        zero_point=zero_point,
    )
    actual = paro_optimization.pseudo_quantize_dequant(
        weight,
        bits=bits,
        group_size=group_size,
        sym=sym,
        scale=scale,
        zero_point_float=zero_point,
        use_ste=False,
    )
    assert torch.equal(actual, expected)
    assert actual.dtype == dtype


@pytest.mark.parametrize("sym", [False, True])
def test_paro_pseudo_quantize_no_ste_preserves_autograd(sym):
    """A differentiable call must keep the out-of-place graph and its gradients."""
    rows, columns, group_size, bits = 4, 32, 16, 4
    base = _boundary_weight(rows, columns, torch.device("cpu"))
    groups = rows * columns // group_size
    base_scale = torch.linspace(0.02, 0.2, steps=groups, dtype=torch.float32).reshape(groups, 1)
    base_zero = None if sym else torch.linspace(-2.0, 2.0, steps=groups, dtype=torch.float32).reshape(groups, 1)

    def _run(fn, weight, scale, zero_point):
        output = fn(weight, scale, zero_point)
        inputs = [weight, scale] if zero_point is None else [weight, scale, zero_point]
        grads = torch.autograd.grad(output.sum(), inputs)
        return output, grads

    actual_weight = base.clone().requires_grad_(True)
    actual_scale = base_scale.clone().requires_grad_(True)
    actual_zero = None if base_zero is None else base_zero.clone().requires_grad_(True)

    def _actual(w, s, z):
        return paro_optimization.pseudo_quantize_dequant(
            w,
            bits=bits,
            group_size=group_size,
            sym=sym,
            scale=s,
            zero_point_float=z,
            use_ste=False,
        )

    expected_weight = base.clone().requires_grad_(True)
    expected_scale = base_scale.clone().requires_grad_(True)
    expected_zero = None if base_zero is None else base_zero.clone().requires_grad_(True)

    def _expected(w, s, z):
        return _out_of_place_pseudo_quantize(w, bits=bits, group_size=group_size, sym=sym, scale=s, zero_point=z)

    actual_out, actual_grads = _run(_actual, actual_weight, actual_scale, actual_zero)
    expected_out, expected_grads = _run(_expected, expected_weight, expected_scale, expected_zero)
    assert torch.equal(actual_out, expected_out)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert torch.equal(actual_grad, expected_grad)


@requires_nvidia_cuda
@pytest.mark.parametrize("sym", [False, True])
def test_paro_pseudo_quantize_peak_bounded(sym):
    """A 4096x4096 FP32 weight must stay near one plane, not four."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    shape, group_size, bits = (4096, 4096), 128, 4
    groups = shape[0] * shape[1] // group_size
    weight = torch.randn(shape, device=device, dtype=torch.float32) * 0.02
    scale = torch.rand(groups, 1, device=device, dtype=torch.float32) * 0.01 + 1e-3
    zero_point = None if sym else torch.randn(groups, 1, device=device, dtype=torch.float32) * 0.3

    def _quantize():
        return paro_optimization.pseudo_quantize_dequant(
            weight,
            bits=bits,
            group_size=group_size,
            sym=sym,
            scale=scale,
            zero_point_float=zero_point,
            use_ste=False,
        )

    _quantize()
    peak = _peak_delta(_quantize)
    assert peak < 96 * MIB, (
        f"{'symmetric' if sym else 'affine'} pseudo-quantize peak {peak / MIB:.1f} MiB exceeded 96 MiB"
    )


@requires_nvidia_cuda
@pytest.mark.parametrize("sym", [False, True])
def test_paro_export_runtime_state_peak_bounded(sym):
    """Export must release the transformed plane before the pseudo weight."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    rows, columns, group_size, bits = 4096, 4096, 128, 4
    weight = torch.randn(rows, columns, device=device, dtype=torch.float32) * 0.02
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=columns,
        group_size=group_size,
        krot=1,
        device=device,
        dtype=torch.float32,
    )
    theta_mask = torch.zeros_like(theta, dtype=torch.bool)
    model = paro_optimization._ParoOptimLinear(
        weight,
        None,
        bits=bits,
        group_size=group_size,
        quantizer_sym=sym,
        pairs=pairs,
        theta_mask=theta_mask,
        clone_weight=False,
    )
    with torch.no_grad():
        model.theta.copy_(theta)
        model.channel_scales_opt.copy_(channel_scales.reshape(-1))

    model._export_runtime_state()
    peak = _peak_delta(model._export_runtime_state)
    assert peak < 160 * MIB, f"export peak {peak / MIB:.1f} MiB exceeded 160 MiB"


def test_paro_export_does_not_mutate_quantized_weight():
    """The scaled pseudo weight must be a distinct plane from the packed plane."""
    rows, columns, group_size, bits = 8, 32, 16, 4
    weight = torch.randn(rows, columns, dtype=torch.float32) * 0.2
    pairs = torch.empty((0, columns), dtype=torch.int16)
    theta_mask = torch.empty((0, columns // 2), dtype=torch.bool)
    model = paro_optimization._ParoOptimLinear(
        weight,
        None,
        bits=bits,
        group_size=group_size,
        quantizer_sym=False,
        pairs=pairs,
        theta_mask=theta_mask,
        fused_rotation=False,
        clone_weight=False,
    )
    with torch.no_grad():
        model.channel_scales_opt.copy_(torch.linspace(0.5, 2.0, steps=columns))
        model.quantizer = paro_optimization.GroupLinearQuantizer(weight, bits=bits, group_size=group_size, sym=False)

    quantized, _q_scales, _q_zeros, _theta, runtime_scales, pseudo_weight = model._export_runtime_state()
    transformed = weight * model._safe_channel_scales(use_ste=False)
    expected_quantized = paro_optimization.pseudo_quantize_dequant(
        transformed,
        bits=bits,
        group_size=group_size,
        sym=False,
        scale=model.quantizer.scale.detach(),
        zero_point_float=model.quantizer.zero_point_float.detach(),
        use_ste=False,
    )
    assert torch.equal(quantized, expected_quantized)
    expected_pseudo = expected_quantized * runtime_scales
    assert torch.equal(pseudo_weight, expected_pseudo)
    assert pseudo_weight.data_ptr() != quantized.data_ptr()
