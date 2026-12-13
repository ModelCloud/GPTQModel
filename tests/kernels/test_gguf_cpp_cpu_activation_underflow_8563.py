# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cpu_q8_0_underflow_recovers_tiny_blocks_and_keeps_native_rows(dtype):
    available, error = GGUFCppKernel.cached_validate_once()
    if not available:
        pytest.skip(str(error))
    layer = GGUFCppKernel(
        bits="q8_0", group_size=-1, sym=True, desc_act=False,
        in_features=64, out_features=32, bias=False, exact_matmul=False,
    ).eval()
    payload = layer.qweight.view(32, 2, 34)
    payload[:, 0, :2] = torch.tensor([4096], dtype=torch.float16).view(torch.uint8)
    payload[:, 0, 2:] = 16
    payload[:, 1, :2] = torch.tensor([1], dtype=torch.float16).view(torch.uint8)
    payload[:, 1, 2:] = 1
    layer.post_init()
    x = torch.zeros(4, 64, dtype=dtype)
    x[0, 0] = 2.0 ** -24
    x[1, 0] = 1
    x[2, 0] = 2.0 ** -24
    x[2, 32] = 2.0 ** -5
    decoded = torch.cat([torch.full((32,), 65536.0), torch.ones(32)]).double()
    expected = (x.double() @ decoded).unsqueeze(1).expand(-1, 32).to(x.dtype)
    with torch.inference_mode():
        native = layer._forward_ggml_cpu(x).to(x.dtype)
        actual = layer(x)
        decoded = torch.cat([layer(x[0:1]), layer(x[1:2])])
    assert native[0, 0] == 0
    assert native[2, 0] != expected[2, 0]
    torch.testing.assert_close(actual[[0, 2]], expected[[0, 2]], rtol=0, atol=0)
    torch.testing.assert_close(decoded, expected[:2], rtol=2e-4, atol=0)
    torch.testing.assert_close(actual[[1, 3]], native[[1, 3]], rtol=0, atol=0)
    assert not layer._gguf_cpu_autotune_cache
