# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""#6822: reject non-finite source weights before packing E8M0 NaN bytes.

``pre_mode="balance"`` already rejects non-finite statistics, but the
``pre_mode="none"`` path and the no-calibration fallback bypass it. The packer
then emits the reserved E8M0 NaN code 0xFF, which the loader rejects, so the
failure was deferred from quantize time to load time.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from gptqmodel.quantization import MacaqConfig, macaq


@pytest.mark.parametrize("nonfinite", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("pre_mode", ["none", "balance"])
def test_macaq_quantize_weight_rejects_nonfinite_source(nonfinite, pre_mode):
    weight = torch.ones((2, macaq.MXFP4_BLOCK), dtype=torch.float32)
    weight[0, 0] = nonfinite

    with pytest.raises(ValueError, match="non-finite"):
        macaq.macaq_quantize_weight(
            weight,
            torch.eye(macaq.MXFP4_BLOCK),
            1,
            pre_mode=pre_mode,
            do_flip=False,
            exp_screen=False,
        )


def test_macaq_quantize_fallback_rejects_nonfinite_source():
    """The no-calibration fallback must not defer the failure to checkpoint load."""

    layer = nn.Linear(macaq.MXFP4_BLOCK, 2, bias=False)
    with torch.no_grad():
        layer.weight[0, 0] = float("nan")

    quantizer = macaq.Macaq(
        layer,
        MacaqConfig(pre_mode="none", do_flip=False, exp_screen=False),
    )
    with pytest.raises(ValueError, match="non-finite"):
        quantizer.quantize()


def test_macaq_finite_source_still_packs_without_e8m0_nan():
    torch.manual_seed(0)
    weight = torch.randn((2, macaq.MXFP4_BLOCK), dtype=torch.float32)

    result = macaq.macaq_quantize_weight(
        weight,
        torch.eye(macaq.MXFP4_BLOCK),
        1,
        pre_mode="none",
        do_flip=False,
        exp_screen=False,
    )

    assert (result.W_scales.view(torch.uint8) != 255).all()


def test_macaq_quantize_weight_rejects_rotation_overflow():
    """A finite source that overflows in the Hadamard sums must not pack 0xFF."""

    weight = torch.full((2, macaq.MXFP4_BLOCK), 3.0e38, dtype=torch.float32)
    assert torch.isfinite(weight).all()

    with pytest.raises(ValueError, match="non-finite"):
        macaq.macaq_quantize_weight(
            weight,
            torch.eye(macaq.MXFP4_BLOCK),
            1,
            pre_mode="none",
            do_flip=False,
            exp_screen=False,
        )
