# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear import w4a_triton
from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear
from tests.w4a_hardware_marks import FP8_HARDWARE, GLUON_FP8


def _layer():
    layer = W4AFP8Linear(bits=4, group_size=128, sym=True, desc_act=False, in_features=128,
                        out_features=128, bias=True).cuda().eval()
    layer.qweight.fill_(0x99999999 - 2**32)
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.125)
    layer.bias.fill_(0.0625)
    layer.post_init()
    return layer


@pytest.mark.cuda
@GLUON_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_fp8_carrier_writes_model_dtype_directly(dtype, monkeypatch):
    layer = _layer()
    x = torch.zeros((2, 3, 128), device="cuda", dtype=dtype)
    x[..., 0] = 0.5
    carrier = pack_activation(x, "w4afp8")
    native = w4a_triton.fp8_linear_prepacked
    output_dtypes = []

    def observe(q, row_scale, weight, scales, bias, output_dtype):
        output_dtypes.append(output_dtype)
        return native(q, row_scale, weight, scales, bias, output_dtype)

    monkeypatch.setattr(w4a_triton, "fp8_linear_prepacked", observe)
    result = layer(carrier)
    assert result.dtype == dtype
    torch.testing.assert_close(result, torch.full_like(x, 0.125), rtol=0, atol=0)
    assert output_dtypes == [dtype]


@pytest.mark.cuda
@GLUON_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("shape", [(0, 128), (3, 0, 128)])
@torch.inference_mode()
def test_zero_row_fp8_skips_preparing_the_weight(encoded, shape, monkeypatch):
    layer = _layer()
    x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    activation = pack_activation(x, "w4afp8") if encoded else x
    prepare = layer.fp8_weight_operand
    weight_calls = []

    def observe():
        weight_calls.append(True)
        return prepare()

    monkeypatch.setattr(layer, "fp8_weight_operand", observe)
    result = layer(activation)
    assert result.shape == shape
    assert result.dtype == x.dtype
    assert result.device == x.device
    assert not weight_calls
