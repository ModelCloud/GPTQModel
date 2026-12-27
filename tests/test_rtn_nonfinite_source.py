# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""RTN-family source-weight validation for NaN/Inf checkpoints."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization import RTNConfig, SINQConfig
from gptqmodel.quantization.rtn import RTN
from gptqmodel.quantization.sinq import SINQ


pytestmark = [pytest.mark.cpu]

_NON_FINITE = (float("nan"), float("inf"), float("-inf"))


def _linear(value: float) -> nn.Linear:
    linear = nn.Linear(32, 8, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(value)
    return linear


@pytest.mark.parametrize("value", _NON_FINITE, ids=("nan", "inf", "-inf"))
def test_rtn_quantize_rejects_non_finite_source_weight(value):
    task = RTN(_linear(value), RTNConfig(bits=4, group_size=32))

    with pytest.raises(
        ValueError, match=r"^RTN: source weight contains non-finite values$"
    ):
        task.quantize()


@pytest.mark.parametrize("value", _NON_FINITE, ids=("nan", "inf", "-inf"))
@pytest.mark.parametrize("tiling_mode", ("1d", "2d"))
@pytest.mark.parametrize("kurtosis_threshold", (None, 10.0))
def test_sinq_quantize_rejects_non_finite_source_weight(
    value, tiling_mode, kurtosis_threshold
):
    task = SINQ(
        _linear(value),
        SINQConfig(
            bits=4,
            group_size=16,
            tiling_mode=tiling_mode,
            kurtosis_threshold=kurtosis_threshold,
        ),
    )

    with pytest.raises(
        ValueError, match=r"^SINQ: source weight contains non-finite values$"
    ):
        task.quantize()
    # The guard runs before any fit, so no SINQ statistics are published.
    assert task.sinkhorn_stats is None


def test_sinq_quantize_still_accepts_finite_source_weight():
    linear = nn.Linear(32, 8, bias=False, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.normal_()
    task = SINQ(linear, SINQConfig(bits=4, group_size=16, kurtosis_threshold=None))

    replay, scale, zero, *_ = task.quantize()

    assert torch.isfinite(replay).all()
    assert torch.isfinite(scale).all()
    assert torch.isfinite(zero).all()
