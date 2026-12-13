# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel


def test_cpu_ggml_recovers_q8_activation_overflow_without_disabling_native():
    available, error = GGUFCppKernel.cached_validate_once()
    if not available:
        pytest.skip(str(error))
    layer = GGUFCppKernel(bits="q8_0", group_size=-1, sym=True, desc_act=False,
                          in_features=32, out_features=32, bias=False,
                          register_buffers=True, exact_matmul=False).eval()
    layer.qweight[:, :2] = torch.tensor([2.0 ** -14], dtype=torch.float16).view(torch.uint8)
    layer.qweight[:, 2:] = 1
    layer.post_init()
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    x[:, 0] = torch.tensor([2.0 ** 24, 2.0 ** 21], dtype=x.dtype)
    reference = (x.double() @ torch.full((32, 32), 2.0 ** -14, dtype=torch.float64)).to(x.dtype)
    with torch.inference_mode():
        native = layer._forward_ggml_cpu(x)
        actual = layer(x)
        ordinary = layer(x[1:2])
    # Check the exact fallback row and the independently measured native neighbor.
    assert not torch.isfinite(native[0]).all()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(ordinary, native[1:2].to(x.dtype), rtol=0, atol=0)
    assert not layer._gguf_cpu_autotune_cache
