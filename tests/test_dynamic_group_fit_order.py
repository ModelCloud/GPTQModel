# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.quantization.config import (
    FOEMConfig,
    GPTAQConfig,
    QQQConfig,
    QuantizeConfig,
)
from gptqmodel.quantization.foem import FOEM
from gptqmodel.quantization.gptaq import GPTAQ
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.qqq import QQQ


ROWS = 8
COLUMNS = 32
GROUP_SIZE = 8
SAMPLES = 16


def _fixture():
    torch.manual_seed(20260714)
    weight = torch.randn(ROWS, COLUMNS)
    factors = torch.randn(COLUMNS, COLUMNS) / COLUMNS**0.5
    hessian = factors.T @ factors + torch.diag(
        torch.full((COLUMNS,), 2.0)
    )
    native_factors = torch.randn(COLUMNS, COLUMNS) / COLUMNS**0.5
    native_hessian = 0.1 * (native_factors.T @ native_factors)
    return weight, hessian, native_hessian


def _recovered_codes(result):
    quantized, scale, zero, g_idx = result[:4]
    transposed = quantized.detach().to(torch.float32).T
    rows = g_idx.long()
    group_scale = scale.to(torch.float32).T[rows]
    group_zero = zero.to(torch.float32).T[rows]
    return torch.clamp(
        torch.round(transposed / group_scale) + group_zero,
        0,
        (1 << 4) - 1,
    ).T


def _task(kind, blocksize):
    weight, hessian, native_hessian = _fixture()
    layer = nn.Linear(COLUMNS, ROWS, bias=False, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(weight)

    common = {
        "bits": 4,
        "group_size": GROUP_SIZE,
        "sym": True,
        "desc_act": False,
        "act_group_aware": False,
        "static_groups": False,
        "fallback": None,
        "damp_percent": 0.01,
        "damp_auto_increment": 0.0,
    }

    if kind == "gptq":
        task = GPTQ(layer, QuantizeConfig(**common))
        task.quantizer.configure(perchannel=True)
        task.H = hessian
        task.nsamples = SAMPLES
    elif kind == "gptaq":
        layer = NamedModule(
            layer, name="proj", full_name="model.layers.0.proj", layer_index=0
        )
        layer.state[NATIVE_INPUTS_STATE_KEY] = []
        task = GPTAQ(
            layer,
            QuantizeConfig(gptaq=GPTAQConfig(alpha=1.0), **common),
        )
        task.quantizer.configure(perchannel=True)
        task.H = hessian
        task.dXXT = native_hessian
        task.nsamples = SAMPLES
        task._gptaq_batch_request_count = SAMPLES
    elif kind == "foem":
        layer = NamedModule(
            layer, name="proj", full_name="model.layers.0.proj", layer_index=0
        )
        layer.state[NATIVE_INPUTS_STATE_KEY] = []
        task = FOEM(
            layer,
            QuantizeConfig(
                foem=FOEMConfig(alpha=0.0, beta=0.2),
                **common,
            ),
        )
        task.quantizer.configure(perchannel=True)
        task.H = hessian
        task.nsamples = SAMPLES
    else:
        task = QQQ(layer, QQQConfig(**common))
        task.quantizer.configure(
            bits=4,
            perchannel=True,
            sym=True,
            groupsize=GROUP_SIZE,
            mse=False,
        )
        task.H = hessian
        task.nsamples = SAMPLES
        task._materialized_samples = SAMPLES

    return task.quantize(blocksize=blocksize)


@pytest.mark.cpu
@pytest.mark.parametrize("kind", ["gptq", "gptaq", "foem", "qqq"])
def test_processing_blocksize_does_not_change_dynamic_group_fits(kind):
    group_aligned = _task(kind, blocksize=GROUP_SIZE)
    crosses_group = _task(kind, blocksize=2 * GROUP_SIZE)

    # The first group is the exact control. Later groups may only be fitted
    # from the working weight after earlier groups have propagated their error.
    torch.testing.assert_close(
        crosses_group[1][:, :1],
        group_aligned[1][:, :1],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        crosses_group[1][:, 1:],
        group_aligned[1][:, 1:],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        crosses_group[0],
        group_aligned[0],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        crosses_group[2],
        group_aligned[2],
        rtol=0,
        atol=0,
    )
    assert torch.equal(crosses_group[3], group_aligned[3])
    assert torch.equal(
        _recovered_codes(crosses_group),
        _recovered_codes(group_aligned),
    )
