# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""QQQ consumes the same replay-dtype contract as the other weight solvers.

A weight grid is fitted on an FP32 copy and narrowed back to the module dtype.
The negative end of a symmetric grid reconstructs wider than ``amax`` - at
``amax = 61440`` the INT4 endpoint is ``-65536``, outside FP16 - so the selected
codes have to stay inside the replay dtype (#6001, #6012, #6020). QQQ used to
plumb a bare ``value_limit`` through its own quantizer; its block loop, RTN
fallback, and INT8 channel scale now derive ``FitLimits`` once and fit through
``fit_weight``. The clipping and MSE fallbacks consume
``FitLimits.max_abs_value`` directly.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization.config import (
    Fallback,
    FallbackStrategy,
    QQQConfig,
    QuantizeConfig,
    SmoothRowCol,
)
from gptqmodel.quantization.qqq import QQQ, Quantizer
from gptqmodel.quantization.quantizer import SCALE_STORAGE_FLOOR, FitLimits


WIDTH = 32
FP16_MAX = torch.finfo(torch.float16).max


def _symmetric_weight(magnitude: float, dtype: torch.dtype) -> torch.Tensor:
    weight = torch.zeros(WIDTH, WIDTH, dtype=dtype)
    weight[:, 0] = -magnitude
    weight[:, 1] = magnitude
    return weight


def _quantizer(bits: int = 4, group: int = WIDTH, sym: bool = True) -> Quantizer:
    quantizer = Quantizer(qcfg=QuantizeConfig(bits=bits, group_size=group, sym=sym))
    quantizer.configure(bits=bits, perchannel=True, sym=sym, groupsize=group)
    return quantizer


def test_a_weight_fit_without_fit_limits_is_refused():
    quantizer = _quantizer()

    with pytest.raises(TypeError, match="requires FitLimits"):
        quantizer.fit_weight(torch.randn(8, 8), {"dtype": torch.float16})


@pytest.mark.parametrize(
    "magnitude,expected,code_lo",
    [
        # 8 * 2 * 61408 / 15 = 65501.87 < 65504: code 0 is legal and narrows to
        # -65504. The wider grid would be excluded only once that product passes
        # the finite limit.
        (61408.0, -FP16_MAX, 0),
        (61440.0, -57344.0, 1),
    ],
)
def test_the_endpoint_comes_from_the_limits(magnitude, expected, code_lo):
    quantizer = _quantizer()
    weight = _symmetric_weight(magnitude, torch.float16)

    grid = quantizer.fit_weight(weight, FitLimits.for_dtype(torch.float16))

    assert grid.bounded
    assert int(grid.code_lo.min()) == code_lo
    assert torch.isfinite(grid.scale).all()

    quantized = quantizer.quantize(weight).to(torch.float16)
    assert torch.isfinite(quantized).all()
    assert quantized[0, 0].item() == expected

    codes = torch.clamp(
        torch.round(quantized.float() / grid.scale.float()) + grid.zero.float(),
        min=grid.code_lo.float(),
        max=torch.full_like(grid.code_lo.float(), 15.0),
    )
    rebuilt = ((codes - grid.zero.float()) * grid.scale.float()).to(torch.float16)
    assert rebuilt[0, 0].item() == expected


def test_fp32_keeps_the_unconstrained_grid():
    quantizer = _quantizer()

    grid = quantizer.fit_weight(
        _symmetric_weight(61440.0, torch.float32), FitLimits.for_dtype(torch.float32)
    )

    assert grid.code_lo is None
    assert grid.code_hi is None


def test_qqq_quantize_keeps_the_fp16_endpoint_finite():
    layer = nn.Linear(WIDTH, WIDTH, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.copy_(_symmetric_weight(61440.0, torch.float16))
    task = QQQ(layer, QuantizeConfig(bits=4, group_size=WIDTH, sym=True, desc_act=False))
    task.quantizer.configure(4, perchannel=True, sym=True, groupsize=WIDTH)
    task.H = torch.eye(WIDTH, dtype=torch.float32)
    task._materialized_samples = WIDTH
    task.nsamples = WIDTH

    quantized, *_rest = task.quantize(blocksize=WIDTH)

    assert quantized.dtype == torch.float16
    assert torch.isfinite(quantized).all()
    assert quantized[0, 0].item() == -57344.0


def test_static_groups_are_fitted_inside_the_limits():
    layer = nn.Linear(WIDTH, WIDTH, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.copy_(_symmetric_weight(61440.0, torch.float16))
    task = QQQ(
        layer,
        QuantizeConfig(bits=4, group_size=WIDTH, sym=True, desc_act=False, static_groups=True),
    )
    task.quantizer.configure(4, perchannel=True, sym=True, groupsize=WIDTH)
    task.H = torch.eye(WIDTH, dtype=torch.float32)
    task._materialized_samples = WIDTH
    task.nsamples = WIDTH

    quantized, scale, *_rest = task.quantize(blocksize=WIDTH)

    assert torch.isfinite(quantized).all()
    assert quantized[0, 0].item() == -57344.0
    assert torch.isfinite(scale).all()


def test_the_fused_bounds_read_the_grid_the_fit_returned():
    from gptqmodel.quantization.gptq import _fused_code_bounds

    quantizer = _quantizer()
    grid = quantizer.fit_weight(
        _symmetric_weight(61440.0, torch.float16), FitLimits.for_dtype(torch.float16)
    )

    lo, hi = _fused_code_bounds(quantizer, torch.device("cpu"))

    assert torch.equal(lo, grid.code_lo.flatten())
    assert torch.equal(hi, grid.code_hi.flatten())


def test_fused_bounds_follow_a_refit():
    from gptqmodel.quantization.gptq import _fused_code_bounds

    quantizer = _quantizer()
    weight = _symmetric_weight(61440.0, torch.float16).float()
    limits = FitLimits.for_dtype(torch.float16)
    grid = quantizer.fit_weight(weight, limits)
    assert grid.code_lo is not None
    assert (grid.code_lo == 1).all()

    # Both fitting entry points update the registered buffers used by eager
    # quantization. The fused consumer must see the updated range too.
    quantizer.find_params(weight, weight=True)
    assert _fused_code_bounds(quantizer, weight.device) == (None, None)

    quantizer.fit_weight(weight, limits)
    lo, hi = _fused_code_bounds(quantizer, weight.device)
    torch.testing.assert_close(lo, torch.ones_like(lo), rtol=0, atol=0)
    torch.testing.assert_close(hi, torch.full_like(hi, 15), rtol=0, atol=0)


def test_grouped_qqq_does_not_apply_the_raw_scale_floor():
    """Grouped QQQ stores ``scale / s_channel``, so the raw scale is not floored."""

    weight = torch.zeros(4, WIDTH)
    weight[:, :8] = torch.linspace(1e-8, 2e-7, 8)
    limits = FitLimits.for_dtype(torch.float16)

    scales = []
    for mse in (False, True):
        quantizer = _quantizer()
        quantizer.configure(4, perchannel=True, sym=True, groupsize=WIDTH, mse=mse, norm=2.4)
        scales.append(quantizer.fit_weight(weight, limits).scale.min().item())

    assert scales[0] == pytest.approx(scales[1])
    assert scales[0] < SCALE_STORAGE_FLOOR


def test_the_smoothed_rtn_fallback_uses_the_module_limits():
    """The fallback's per-row factor reaches fit_weight without broadcasting."""

    layer = nn.Linear(WIDTH, 8, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.fill_(1e-4)
    qcfg = QQQConfig(
        bits=4,
        group_size=WIDTH,
        fallback=Fallback(strategy=FallbackStrategy.RTN, smooth=SmoothRowCol(axis="row")),
    )
    task = QQQ(layer, qcfg)
    task.quantizer.configure(4, perchannel=True, sym=True, groupsize=WIDTH)
    assert task.nsamples == 0

    quantized, scale, *_rest = task.quantize(blocksize=WIDTH)

    assert torch.isfinite(quantized).all()
    assert torch.isfinite(scale).all()
    assert (scale > 0).all()


def test_the_int8_channel_scale_is_bounded():
    layer = nn.Linear(WIDTH, WIDTH, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.copy_(_symmetric_weight(61440.0, torch.float16))
    task = QQQ(layer, QuantizeConfig(bits=4, group_size=16, sym=True, desc_act=False))
    task.quantizer.configure(4, perchannel=True, sym=True, groupsize=16)
    task.H = torch.eye(WIDTH, dtype=torch.float32)
    task._materialized_samples = WIDTH
    task.nsamples = WIDTH

    result = task.quantize(blocksize=WIDTH)
    scale_extra = result[7]
    quantized = result[0]

    assert torch.isfinite(quantized).all()
    assert scale_extra is not None
    assert torch.isfinite(scale_extra).all()
    assert (scale_extra > 0).all()

