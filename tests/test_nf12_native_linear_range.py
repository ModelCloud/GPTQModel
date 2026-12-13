# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
from gptqmodel.utils import nf12 as nf12_runtime


@pytest.mark.cuda
@pytest.mark.parametrize("rows", [1, 8, 33])
def test_native_nf12_recovers_a_bf16_product_that_overflows_before_bias(rows):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    if not nf12_runtime.available():
        pytest.skip(nf12_runtime.last_error())

    k, n = 64, 16
    source = torch.nn.Linear(k, n, bias=True, dtype=torch.bfloat16)
    with torch.no_grad():
        source.weight.fill_(2)
        source.bias[::2].fill_(-2.0**127)
        source.bias[1::2].fill_(2.0**127)
    layer = NF12Linear(bits=12, in_features=k, out_features=n, bias=True)
    layer.pack_original(source)
    layer = layer.cuda().eval()
    layer.post_init()
    weight = layer.dequantize_weight(dtype=torch.float32)
    assert weight.eq(2).all()
    x = torch.zeros((rows, k), dtype=torch.bfloat16, device="cuda")

    def native():
        return nf12_runtime.linear(
            x, layer.nf12_packed, layer.nf12_escapes, layer._exp_base(), layer.bias,
        )

    with torch.inference_mode():
        native()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = native()
        x[::2, 0] = 2.0**127
        x[1::2, 0] = -2.0**127
        actual = native()
        integrated = layer(x)
        graph.replay()
    expected = (x.double() @ weight.double().t() + layer.bias.double()).to(x.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(integrated, expected, rtol=0, atol=0)
    torch.testing.assert_close(replayed, expected, rtol=0, atol=0)
