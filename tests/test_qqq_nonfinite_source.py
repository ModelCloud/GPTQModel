# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""QQQ must reject non-finite inputs and outputs before returning weights."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import gptqmodel.quantization.qqq as qqq_module
from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import (
    Fallback,
    FallbackStrategy,
    QQQConfig,
    SmoothMSE,
)
from gptqmodel.quantization.qqq import QQQ
from gptqmodel.utils.load_policy import PlacementConfig


pytestmark = [pytest.mark.cpu]

_NON_FINITE = (float("nan"), float("inf"), float("-inf"))


def _linear(*, dtype: torch.dtype = torch.float16, in_features: int = 32) -> nn.Linear:
    layer = nn.Linear(in_features, 4, bias=False, dtype=dtype)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    return layer


def _task(
    layer: nn.Linear,
    *,
    strategy: FallbackStrategy = FallbackStrategy.RTN,
    smooth=None,
    group_size: int = 32,
) -> QQQ:
    qcfg = QQQConfig(
        bits=4,
        group_size=group_size,
        sym=True,
        fallback=Fallback(strategy=strategy, threshold=False, smooth=smooth),
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    task = QQQ(layer, qcfg)
    task.quantizer.configure(
        bits=4,
        perchannel=True,
        sym=True,
        groupsize=group_size,
    )
    return task


@pytest.mark.parametrize("value", _NON_FINITE, ids=("nan", "inf", "-inf"))
def test_qqq_fallback_rejects_non_finite_source_weight(value):
    layer = _linear()
    layer.weight.data[0, 0] = value
    task = _task(layer)

    with pytest.raises(
        ValueError, match=r"^QQQ: source weight contains non-finite values$"
    ):
        task._fallback_quantize(FallbackStrategy.RTN)


@pytest.mark.parametrize("value", _NON_FINITE, ids=("nan", "inf", "-inf"))
def test_qqq_quantize_rejects_non_finite_source_weight(value):
    layer = _linear()
    layer.weight.data[0, 0] = value
    task = _task(layer)
    task.add_batch(torch.ones(1, 4, 32), None)

    with pytest.raises(
        ValueError, match=r"^QQQ: source weight contains non-finite values$"
    ):
        task.quantize(blocksize=32)


def test_qqq_fallback_rejects_non_finite_hessian_diagonal():
    layer = _linear()
    task = _task(
        layer,
        strategy=FallbackStrategy.RTN,
        smooth=SmoothMSE(steps=4),
    )
    hessian_diag = torch.ones(32)
    hessian_diag[0] = float("nan")

    with pytest.raises(ValueError, match=r"^QQQ: Hessian contains non-finite values$"):
        task._fallback_quantize(FallbackStrategy.RTN, hessian_diag=hessian_diag)


def test_qqq_quantize_rejects_non_finite_hessian():
    layer = _linear()
    task = _task(layer)
    task.H = torch.eye(32)
    task.H[0, 0] = float("nan")
    task.nsamples = 4
    task._materialized_samples = 4

    with pytest.raises(ValueError, match=r"^QQQ: Hessian contains non-finite values$"):
        task.quantize(blocksize=32)


def test_qqq_fallback_rejects_non_finite_output(monkeypatch):
    layer = _linear()
    task = _task(layer, strategy=FallbackStrategy.MIDPOINT)
    original = qqq_module.affine_fallback_quantize

    def poisoned(*args, **kwargs):
        dequant, scale, zero = original(*args, **kwargs)
        return dequant, torch.full_like(scale, float("inf")), zero

    monkeypatch.setattr(qqq_module, "affine_fallback_quantize", poisoned)

    with pytest.raises(ValueError, match=r"^QQQ: scale contains non-finite values$"):
        task._fallback_quantize(FallbackStrategy.MIDPOINT)


@pytest.mark.parametrize(
    "field",
    ["weight", "scale", "zero", "channel scale"],
)
def test_qqq_output_validation_rejects_each_non_finite_field(field):
    outputs = {
        "weight": torch.ones(4, 32),
        "scale": torch.ones(4, 1),
        "zero": torch.ones(4, 1),
        "channel scale": torch.ones(4),
    }
    outputs[field][0] = float("nan")

    with pytest.raises(
        ValueError, match=rf"^QQQ: {field} contains non-finite values$"
    ):
        QQQ._validate_outputs(
            outputs["weight"],
            outputs["scale"],
            outputs["zero"],
            outputs["channel scale"],
        )


def test_qqq_fallback_accepts_finite_source_weight():
    layer = _linear()
    task = _task(layer)

    weight, scale, zero, _g_idx, _duration, avg_loss, _damp, _extra, _samples = (
        task._fallback_quantize(FallbackStrategy.RTN)
    )

    assert torch.isfinite(weight).all()
    assert torch.isfinite(scale).all()
    assert torch.isfinite(zero).all()
    assert avg_loss.startswith("fallback(rtn):")
