# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""QQQ consumes the same replay-dtype contract as the other weight solvers.

A weight grid is fitted on an FP32 copy and narrowed back to the module dtype.
The negative end of a symmetric grid reconstructs wider than ``amax`` - at
``amax = 61440`` the INT4 endpoint is ``-65536``, outside FP16 - so the selected
codes have to stay inside the replay dtype (#6001, #6012, #6020). QQQ used to
plumb a bare ``value_limit`` through its own quantizer; it now derives
``FitLimits`` once and fits through ``fit_weight`` like RTN and GPTQ.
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

    quantized, scale, zero, g_idx, *_rest = task.quantize(blocksize=WIDTH)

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

    quantized, scale, zero, g_idx, *_rest = task.quantize(blocksize=WIDTH)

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

def test_a_subnormal_scale_is_floored_to_the_storage_floor():
    """A scale below the stored dtype's range would decode the group to zero."""

    quantizer = _quantizer()
    limits = FitLimits.for_dtype(torch.float16)
    weight = torch.full((4, WIDTH), 1e-8, dtype=torch.float16)

    grid = quantizer.fit_weight(weight, limits)

    assert torch.isfinite(grid.scale).all()
    assert (grid.scale >= limits.scale_floor).all()
    assert (grid.scale > 0).all()

def test_the_smoothed_rtn_fallback_uses_lane_aligned_limits():
    """The fallback's per-row factor must floor the restored scale, not broadcast."""

    torch.manual_seed(4468)
    layer = nn.Linear(WIDTH, 8, bias=False, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.fill_(1e-8)
    qcfg = QQQConfig(
        bits=4,
        group_size=WIDTH,
        fallback=Fallback(strategy=FallbackStrategy.RTN, smooth=SmoothRowCol(axis="row")),
    )
    task = QQQ(layer, qcfg)
    task.quantizer.configure(4, perchannel=True, sym=True, groupsize=WIDTH)
    assert task.nsamples == 0

    quantized, scale, zero, *_rest = task.quantize(blocksize=WIDTH)

    assert torch.isfinite(quantized).all()
    assert torch.isfinite(scale).all()
    assert scale.min().item() >= SCALE_STORAGE_FLOOR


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

