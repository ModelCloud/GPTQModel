# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear


@pytest.mark.parametrize("cls", [TorchCpuAvx512Linear, TorchCpuAvx512AwqLinear])
@pytest.mark.parametrize("cancel_bias", [False, True])
@pytest.mark.parametrize("out_features", [32, 160])
def test_avx512_pre_scale_overflow_does_not_destroy_finite_result(cls, cancel_bias, out_features):
    available, error = cls.cached_validate_once()
    if not available:
        pytest.skip(str(error))
    layer = cls(bits=4, group_size=32, sym=True, desc_act=False,
                in_features=32, out_features=out_features, bias=cancel_bias,
                register_buffers=True).eval()
    layer.qweight.fill_(-1)
    layer.qzeros.fill_(0x77777777)
    split = out_features // 2
    if cls is TorchCpuAvx512Linear:
        layer.qweight[0, split:] = -9  # First input nibble is 7, all others are 15.
    else:
        layer.qweight[0, split // 8:] = 0x77777777
    layer.scales.fill_(0.25 if cancel_bias else 0.125)
    if getattr(layer, "g_idx", None) is not None:
        layer.g_idx.zero_()
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    x[0, 0] = torch.finfo(x.dtype).max
    x[0, 1] = 2.0 ** -120
    x[1, 0] = 1
    bias = torch.zeros(out_features)
    if cancel_bias:
        bias[:split] = -x[0, 0].float()
        layer.bias = bias.clone()
    layer.post_init()
    weight = torch.full((32, out_features), 2.0 if cancel_bias else 1.0, dtype=torch.float64)
    weight[0, split:] = 0
    oracle = (x.double() @ weight + bias.double()).to(x.dtype)
    assert oracle[0, split] != 0
    with torch.inference_mode():
        actual = layer(x)

    assert layer.linear_mode == "inference"
    assert torch.isfinite(oracle).all()
    torch.testing.assert_close(actual, oracle, rtol=0, atol=0)


@pytest.mark.parametrize("cls", [TorchCpuAvx512Linear, TorchCpuAvx512AwqLinear])
def test_avx512_group_scaling_preserves_bf16_subnormal_activations(cls):
    available, error = cls.cached_validate_once()
    if not available:
        pytest.skip(str(error))
    layer = cls(bits=4, group_size=32, sym=False, desc_act=False,
                in_features=32, out_features=32, bias=False,
                register_buffers=True).eval()
    layer.qweight.fill_(0x77777777)
    layer.qzeros.fill_(0x66666666)
    scale = 2.0 ** (126 if cls is TorchCpuAvx512AwqLinear else 15)
    layer.scales = torch.full((1, 32), scale, dtype=(
        torch.float32 if cls is TorchCpuAvx512AwqLinear else torch.float16
    ))
    if getattr(layer, "g_idx", None) is not None:
        layer.g_idx.zero_()
    layer.post_init()
    x = torch.zeros((4, 32), dtype=torch.bfloat16)
    x[:, 0] = torch.tensor([2.0 ** -127, -2.0 ** -127, 2.0 ** -126, 0], dtype=x.dtype)
    expected = (x.double() @ torch.full((32, 32), scale, dtype=torch.float64)).to(x.dtype)
    with torch.inference_mode():
        actual = layer(x)
    assert layer.linear_mode == "inference"
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
