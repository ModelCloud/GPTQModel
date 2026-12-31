# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent model-level references for shared normalization reductions."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from gptqmodel_torch.baichuan_layers import RMSNorm
from gptqmodel_torch.cohere import _LayerNorm
from gptqmodel_torch.deepseek_v4_ops import DeepseekV4RMSNorm, DeepseekV4UnweightedRMSNorm
from gptqmodel_torch.deepseek_v41.layers import V41RMSNorm
from gptqmodel_torch.dory import DoryL2Norm
from gptqmodel_torch.ernie5_5.layers import ErnieLayerNorm
from gptqmodel_torch.ernie5_5.ops import rms_norm
from gptqmodel_torch.gemma import GemmaScaledRMSNorm, _GemmaNorm
from gptqmodel_torch.gemma3n_media import Gemma3nAudioCumulativeGroupNorm
from gptqmodel_torch.lara_mini import _LaraGatedNorm
from gptqmodel_torch.qwen4_ops import Qwen4ExpTextRMSNorm, Qwen4ExpTextRMSNormGated
from gptqmodel_torch.qwen_delta import GatedRMSNorm, OffsetRMSNorm, l2norm
from gptqmodel_torch.xlstm_blocks import Norm


EPS = 1e-6
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _rms(values):
    return values * (values.square().mean(-1, keepdim=True) + EPS).rsqrt()


def _check(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weight_dtype", (torch.float32, torch.bfloat16))
def test_projection_norm_rounding(dtype, weight_dtype):
    rng = torch.Generator().manual_seed(129)
    x = torch.randn((2, 7, 32), generator=rng).to(dtype)[..., ::2]
    gate = torch.randn(x.shape, generator=rng).to(dtype)
    w = torch.randn(16, generator=rng).to(weight_dtype)
    y = _rms(x.float())

    def run(module, *args):
        module.to(weight_dtype).load_state_dict({"weight": w}, strict=True)
        return module(x, *args)

    _check(run(RMSNorm(16, EPS)), w * y.to(weight_dtype))
    _check(run(_LayerNorm(16, EPS)), w * _rms(x.float() - x.float().mean(-1, keepdim=True)).to(dtype))
    for module in (V41RMSNorm(16, EPS, weight_dtype), DeepseekV4RMSNorm(16, EPS), GemmaScaledRMSNorm(16, EPS)):
        _check(run(module), (y * w.float()).to(dtype))
    _check(GemmaScaledRMSNorm(16, EPS, scaled=False)(x), y.to(dtype))
    _check(rms_norm(x, w, EPS, out_dtype=torch.float32), y * w.float())
    _check(DeepseekV4UnweightedRMSNorm(EPS)(x), x * (x.float().square().mean(-1, keepdim=True) + EPS).rsqrt().to(dtype))
    for module in (_GemmaNorm(16, EPS), OffsetRMSNorm(16, EPS)):
        _check(run(module), (y * (1 + w.float())).to(dtype))
    grouped = _rms(x.float().unflatten(-1, (-1, 4))).flatten(-2)
    _check(run(Qwen4ExpTextRMSNorm(16, 4, EPS)), (grouped * (1 + w.float())).to(dtype))
    _check(run(_LaraGatedNorm(16), gate), (w.float() * y * F.silu(gate.float())).to(dtype))
    _check(run(GatedRMSNorm(16), gate), (y.to(dtype) * w * F.silu(gate.float())).to(dtype))
    _check(run(Qwen4ExpTextRMSNormGated(16, activation="sigmoid"), gate), (y * w * gate.float().sigmoid()).to(dtype))
    _check(DoryL2Norm()(x), (x.float() * (x.float().square().sum(-1, keepdim=True) + EPS).rsqrt()).to(dtype))
    _check(l2norm(x, dim=1), x * (x.square().sum(1, keepdim=True) + EPS).rsqrt())

    layer = ErnieLayerNorm(16, EPS, weight_dtype)
    layer.load_state_dict({"weight": w, "bias": -w})
    _check(layer(x), _rms(x.float() - x.float().mean(-1, keepdim=True)) * w.float() - w.float())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("upcast", [False, True])
@pytest.mark.parametrize("center", [False, True])
def test_per_head_reduction(dtype, upcast, center):
    config = SimpleNamespace(use_bias=center, norm_eps=EPS, norm_reduction_force_float32=upcast)
    norm = Norm(16, config, heads=4, center=center).to(dtype)
    x = torch.linspace(-3, 3, 128).reshape(2, 4, 16).to(dtype)
    y = (x.float() if upcast else x).reshape(2, 4, 4, 4)
    if center:
        y = y - y.mean(-1, keepdim=True)
    _check(norm(x), _rms(y).reshape_as(x).to(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_audio_cumulative_reduction(dtype):
    norm = Gemma3nAudioCumulativeGroupNorm(4, EPS).to(dtype)
    x = torch.linspace(-1, 1, 96).reshape(2, 4, 3, 4).to(dtype)
    y = x.permute(0, 2, 3, 1).contiguous()
    count = torch.tensor([16, 32, 48], dtype=dtype).view(1, 3, 1, 1)
    centered = y - y.sum((2, 3), keepdim=True).cumsum(1) / count
    variance = centered.square().sum((2, 3), keepdim=True).cumsum(1) / count
    _check(norm(x), (centered * (variance + EPS).rsqrt()).permute(0, 3, 1, 2))


@pytest.mark.parametrize("dtype", DTYPES)
def test_fastvit_channel_reduction(dtype):
    pytest.importorskip("timm")
    from gptqmodel_torch.fastvlm.fastvit import LayerNormChannel

    norm = LayerNormChannel(4, EPS).to(dtype)
    x = torch.linspace(-1, 1, 96).reshape(2, 4, 3, 4).to(dtype)
    centered = x - x.mean(1, keepdim=True)
    _check(norm(x), centered / (centered.pow(2).mean(1, keepdim=True) + EPS).sqrt())
