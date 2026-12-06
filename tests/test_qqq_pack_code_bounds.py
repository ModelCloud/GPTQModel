# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""QQQ's selected codes must stay inside what the packed layout can recover.

The checkpoint stores one biased nibble per grouped weight
(``round(Q / scale) + 8`` clamped to ``[0, 15]``) and a signed nibble per
channelwise weight (clamped to ``[-8, 7]``). Neither form stores the fitted
zero point. An asymmetric grid whose ``zero`` is not the layout's fixed bias
therefore used to clamp whole code ranges at pack time: an all-positive
``[0, 15]`` range fitted ``zero = 0`` and every code above 7 stored as 15.

``find_params`` now intersects the finite-range code bound with the codes the
packed layout can recover, so the quantizer never selects a code that would be
saturated later. The same fix applies to FP32 modules, where no finite-range
bound is needed but the pack layout still cannot represent the grid.
"""

import pytest
import torch

from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.qqq import Quantizer
from gptqmodel.quantization.quantizer import FitLimits


def _fit(weight, *, sym, groupsize):
    quantizer = Quantizer(
        qcfg=QuantizeConfig(bits=4, group_size=groupsize, sym=sym)
    )
    quantizer.configure(4, perchannel=True, sym=sym, groupsize=groupsize)
    quantizer.find_params(weight, weight=True)
    return quantizer


def _packed_roundtrip(quantizer, weight, *, grouped):
    quantized = quantizer.quantize(weight)
    if grouped:
        stored = (torch.round(quantized / quantizer.scale) + 8).clamp(0, 15)
        rebuilt = (stored - 8) * quantizer.scale
    else:
        stored = torch.round(quantized / quantizer.scale).clamp(-8, 7)
        rebuilt = stored * quantizer.scale
    return quantized, rebuilt


@pytest.mark.parametrize("groupsize", [32, -1], ids=["grouped", "channelwise"])
def test_an_asymmetric_positive_range_only_selects_recoverable_codes(groupsize):
    weight = torch.linspace(0.0, 15.0, 32).reshape(1, 32)
    quantizer = _fit(weight, sym=False, groupsize=groupsize)

    quantized, rebuilt = _packed_roundtrip(
        quantizer, weight, grouped=groupsize != -1
    )

    assert quantizer.zero.flatten()[0].item() == 0.0
    assert quantizer.code_lo.flatten()[0].item() == 0.0
    assert quantizer.code_hi.flatten()[0].item() == 7.0
    # Without the intersection the upper half would clamp to one value.
    assert (rebuilt - quantized).abs().max().item() == 0.0


@pytest.mark.parametrize("groupsize", [32, -1], ids=["grouped", "channelwise"])
def test_an_asymmetric_negative_range_only_selects_recoverable_codes(groupsize):
    weight = torch.linspace(-15.0, 0.0, 32).reshape(1, 32)
    quantizer = _fit(weight, sym=False, groupsize=groupsize)

    quantized, rebuilt = _packed_roundtrip(
        quantizer, weight, grouped=groupsize != -1
    )

    assert quantizer.zero.flatten()[0].item() == 15.0
    assert (rebuilt - quantized).abs().max().item() == 0.0


def test_a_centered_asymmetric_range_keeps_the_full_grid():
    weight = torch.linspace(-15.0, 15.0, 32).reshape(1, 32)
    quantizer = _fit(weight, sym=True, groupsize=32)

    quantized, rebuilt = _packed_roundtrip(quantizer, weight, grouped=True)

    assert quantizer.zero.flatten()[0].item() == 8.0
    # The pack layout spans the natural grid, so no explicit bound is needed.
    assert quantizer.code_lo is None
    assert quantizer.code_hi is None
    assert (rebuilt - quantized).abs().max().item() == 0.0


def test_channelwise_symmetric_keeps_the_signed_range():
    weight = torch.linspace(-15.0, 15.0, 32).reshape(1, 32)
    quantizer = _fit(weight, sym=True, groupsize=-1)

    quantized, rebuilt = _packed_roundtrip(quantizer, weight, grouped=False)

    # Signed channelwise codes already fit the packed nibble; no bound needed.
    assert quantizer.code_lo is None
    assert quantizer.code_hi is None
    assert (rebuilt - quantized).abs().max().item() == 0.0


def test_fp32_asymmetric_is_bounded_by_the_pack_layout():
    weight = torch.linspace(0.0, 15.0, 32).reshape(1, 32)
    quantizer = _fit(weight, sym=False, groupsize=32)

    assert quantizer.code_lo is not None
    assert quantizer.code_hi.flatten()[0].item() == 7.0


def test_a_zero_cell_bounds_does_not_invert():
    weight = torch.zeros(1, 32)
    quantizer = _fit(weight, sym=False, groupsize=32)

    assert (quantizer.code_lo <= quantizer.code_hi).all()
    assert torch.isfinite(quantizer.quantize(weight)).all()


def _endpoint_weight(magnitude, dtype):
    """Rows with positive-only, negative-only and centered endpoint ranges."""

    columns = 256
    base = torch.linspace(0.0, magnitude, columns)
    weight = torch.empty(128, columns)
    weight[:43] = base
    weight[43:86] = -base
    weight[86:] = torch.linspace(-magnitude / 2, magnitude / 2, columns)
    # ``torch.linspace`` on +/-max would overflow the FP32 endpoint
    # subtraction; each row stays inside one half-range and is exactly
    # representable, so the narrowed tensor is finite.
    weight = weight.to(dtype)
    assert bool(torch.isfinite(weight).all())
    return weight


@pytest.mark.parametrize(
    "dtype,magnitudes",
    [
        (torch.float16, [50000.0, 61408.0, 61440.0, 65248.0, 65504.0]),
        (torch.bfloat16, [3.0e38, 3.3e38]),
    ],
    ids=["fp16", "bf16"],
)
@pytest.mark.parametrize("groupsize", [128, -1], ids=["grouped", "channelwise"])
@pytest.mark.parametrize("sym", [True, False], ids=["sym", "asym"])
def test_replay_and_pack_stay_finite_at_the_replay_dtype_endpoints(
    dtype, magnitudes, groupsize, sym
):
    limit = FitLimits.for_dtype(dtype).max_abs_value
    for magnitude in magnitudes:
        weight = _endpoint_weight(magnitude, dtype)
        quantizer = Quantizer(
            qcfg=QuantizeConfig(bits=4, group_size=groupsize, sym=sym)
        )
        quantizer.configure(4, perchannel=True, sym=sym, groupsize=groupsize)
        quantizer.find_params(weight, weight=True, value_limit=limit)

        quantized = quantizer.quantize(weight)
        assert bool(torch.isfinite(quantized).all()), magnitude

        if groupsize != -1:
            stored = (torch.round(quantized / quantizer.scale) + 8).clamp(0, 15)
            rebuilt = (stored - 8) * quantizer.scale
        else:
            stored = torch.round(quantized / quantizer.scale).clamp(-8, 7)
            rebuilt = stored * quantizer.scale
        assert torch.equal(rebuilt, quantized), magnitude
