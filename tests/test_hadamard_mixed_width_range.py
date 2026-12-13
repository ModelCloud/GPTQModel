# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.quantization.rotation.hadamard_utils import apply_online_hadamard, get_hadK
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
])
@pytest.mark.parametrize("dtype,exponent", [(torch.float32, 127), (torch.bfloat16, 127), (torch.float16, 15)])
def test_mixed_hadamard_preserves_finite_cancellation_beside_overflow(device, dtype, exponent):
    width = 768
    factor, order = get_hadK(width)
    inner = width // order
    large = (factor[0].double() * 2.0**exponent).repeat_interleave(inner)
    ordinary = (factor[1].double() * 0.25).repeat_interleave(inner)
    x = torch.stack((large, ordinary)).to(device, dtype)
    expected = torch.zeros((2, order, inner), dtype=torch.float64)
    scale = torch.tensor(width).sqrt().reciprocal().item()
    expected[0, 0, 0] = 2.0**exponent * width * scale
    expected[1, 1, 0] = 0.25 * width * scale

    actual = apply_online_hadamard(x, True, False, factor, order).reshape(2, order, inner).cpu()

    assert actual.dtype == dtype
    assert torch.isposinf(actual[0, 0, 0])
    assert not torch.isnan(actual).any()
    torch.testing.assert_close(actual[0], expected[0].to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1].to(dtype), rtol=2 * torch.finfo(dtype).eps, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_mixed_hadamard_recovers_overflow_during_cuda_graph_replay():
    width = 768
    factor, order = get_hadK(width)
    inner = width // order
    x = torch.zeros((1, width), device="cuda", dtype=torch.bfloat16)
    factor = factor.to(x)

    apply_online_hadamard(x, True, False, factor, order)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = apply_online_hadamard(x, True, False, factor, order)
    graph.replay()
    assert torch.count_nonzero(result) == 0

    x.copy_((factor[0].double() * 2.0**127).repeat_interleave(inner))
    graph.replay()
    assert torch.isposinf(result[0, 0])
    assert torch.count_nonzero(result[0, 1:]) == 0
