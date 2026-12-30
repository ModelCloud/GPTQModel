# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AWQ clipping operates independently of the optional Triton GEMM."""

import pytest
import torch

from gptqmodel.quantization.awq.quantize import clip_cuda
from gptqmodel.quantization.awq.quantize.scale import _clip_in_place


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width,offset", [(128, 0), (128, 1), (37, 0)])
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or clip_cuda.driver is None,
    reason="requires NVIDIA CUDA and cuda.bindings",
)
def test_native_clip_layouts_and_special_values(dtype, width, offset):
    with torch.cuda.stream(torch.cuda.Stream()):
        weight = torch.randn(13 * 7 * width + offset, device="cuda", dtype=dtype)[offset:].view(13, -1)
        bounds = torch.rand(13, 7, 1, device="cuda", dtype=dtype)
        bounds[1, 0] = float("nan")
        weight[0, :4] = torch.tensor([-0., float("nan"), float("inf"), -float("inf")], device="cuda")
        expected = weight.view(13, 7, width).clamp(-bounds, bounds).view_as(weight)
        assert clip_cuda.try_clip_cuda(weight, bounds)
        torch.testing.assert_close(weight, expected, rtol=0, atol=0, equal_nan=True)
        assert torch.signbit(weight[0, 0])


def test_clip_fallback_crosses_bound_chunk():
    weight = torch.randn(1025, 512)
    bounds = torch.rand(1025, 256, 1)
    expected = weight.view(1025, 256, 2).clamp(-bounds, bounds).view_as(weight)
    assert not clip_cuda.try_clip_cuda(weight, bounds)
    _clip_in_place(weight, bounds)
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)
