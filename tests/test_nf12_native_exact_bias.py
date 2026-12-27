# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
from gptqmodel.utils import nf12 as nf12_runtime


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("value", "updated", "update_via_data", "use_native"),
    [
        (-2048, None, False, True),
        (-2047, None, False, False),
        (-2048, -2047, False, False),
        (-2048, -2047, True, False),
    ],
    ids=["exact", "inexact", "changed-before-forward", "changed-through-data"],
)
def test_nf12_fp32_bias_uses_native_only_when_the_conversion_is_exact(
    value, updated, update_via_data, use_native
):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    if not nf12_runtime.available():
        pytest.skip(nf12_runtime.last_error())

    k, n = 128, 16
    source = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    source.weight.data.fill_(1)
    source.bias = torch.nn.Parameter(torch.full((n,), value, dtype=torch.float32), requires_grad=False)
    layer = NF12Linear(bits=12, in_features=k, out_features=n, bias=True, dtype=torch.float32)
    layer.pack_original(source)
    layer = layer.cuda().eval()
    layer.post_init()
    if updated is not None:
        version = layer.bias._version
        if update_via_data:
            layer.bias.data.fill_(updated)
            assert layer.bias._version == version
            assert not torch.equal(
                layer.bias, layer.bias.to(torch.bfloat16).to(torch.float32)
            )
        else:
            layer.bias.fill_(updated)
            assert layer.bias._version != version
    assert layer.bias.dtype == torch.float32
    packed_weight = layer.dequantize_weight(dtype=torch.float32)
    assert packed_weight.eq(1).all()
    x = torch.full((3, k), 16, dtype=torch.bfloat16, device="cuda")
    expected = (x.double() @ packed_weight.double().t() + layer.bias.double()).to(x.dtype)
    original_bias = layer.bias
    with torch.inference_mode():
        output = layer(x)
        native = layer._native_forward(x, layer.bias)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert (native is not None) is use_native
    assert layer.bias is original_bias
