# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="VPTQ CUDA native reconstruction requires NVIDIA CUDA",
)
@pytest.mark.parametrize("vector_length", [4, 8])
@pytest.mark.parametrize("centroid", [1.0, 32768.0])
def test_vptq_cuda_preserves_half_codebook_sum_range(vector_length, centroid):
    module = VPTQCudaLinear(
        bits=4, in_features=32, out_features=16, bias=True, vector_lens=(-1, vector_length),
        num_centroids=(-1, 16), num_res_centroids=(-1, 2), dtype=torch.float16, group_size=-1,
    ).cuda().eval()
    device = module.indices.device
    signs = torch.where(torch.arange(vector_length, device=device) % 2 == 0, 1.0, -1.0)
    with torch.no_grad():
        module.indices.zero_()
        module.centroids.weight.copy_((signs * centroid).repeat(16))
        module.res_centroids.weight.copy_((signs * centroid).repeat(2))
        module.bias.fill_(-0.25)
        module.post_init()
    activation = torch.zeros((5, 32), device=device, dtype=torch.float16)
    activation[::2, 3] = 0.25
    activation[1::2, 4] = 0.125
    decoded = (signs.double() * (centroid + centroid)).repeat(16 // vector_length)
    expected = (activation.double().sum(1, keepdim=True) * decoded[None, :] - 0.25).half()

    with torch.inference_mode():
        for rows in (1, 4, 5):
            actual = module(activation[:rows])
            assert actual.dtype == activation.dtype
            torch.testing.assert_close(actual, expected[:rows], rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = module(activation)
        activation.copy_(activation.flip(0))
        activation.mul_(-1)
        graph.replay()
        changed = (activation.double().sum(1, keepdim=True) * decoded[None, :] - 0.25).half()
        torch.testing.assert_close(actual, changed, rtol=0, atol=0)
