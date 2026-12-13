# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="VPTQ native validation requires NVIDIA CUDA",
)
def test_vptq_cuda_steady_validation_avoids_host_reads():
    k, n = 128, 32
    module = VPTQCudaLinear(
        bits=4, in_features=k, out_features=n, bias=False, vector_lens=(-1, 4),
        num_centroids=(-1, 15), num_res_centroids=(-1, -1), dtype=torch.float16,
        group_size=-1, enable_perm=True,
    ).cuda().eval()
    device = module.indices.device
    with torch.no_grad():
        module.indices.zero_()
        module.centroids.weight.fill_(0.125)
        module.perm.copy_(torch.arange(k, device=device, dtype=module.perm.dtype))
        module.post_init()
    x = torch.full((1, k), 0.25, dtype=torch.float16, device=device)
    expected = (x.double().sum(-1, keepdim=True) * 0.125).to(x.dtype).expand(1, n)

    with torch.inference_mode():
        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual = module(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not any(event.key == "aten::item" for event in profile.key_averages())

        # A replacement has not been prepared, even if its contents are equal.
        module.indices = module.indices.clone()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual = module(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert any(event.key == "aten::item" for event in profile.key_averages())

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = module(x)
        x.fill_(0.125)
        graph.replay()
        torch.testing.assert_close(actual, expected / 2, rtol=0, atol=0)
