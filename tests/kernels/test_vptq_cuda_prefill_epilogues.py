# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.utils import vptq_cuda


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="the native VPTQ CUDA kernels require an NVIDIA GPU",
)


def _prepared_layer(dtype, *, centroids, bias):
    layer = VPTQCudaLinear(
        bits=4, in_features=128, out_features=64, bias=bias is not None,
        vector_lens=(-1, 4), num_centroids=(-1, centroids), num_res_centroids=(-1, -1),
        enable_perm=False, enable_norm=False, group_size=128, dtype=dtype,
    ).cuda().eval()
    layer.indices.zero_()
    layer.centroids.weight.fill_(1)
    if bias is not None:
        layer.bias.fill_(bias)
    layer.post_init()
    return layer


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [-2048.0, -2047.75])
@torch.inference_mode()
def test_dense_prefill_uses_the_stored_vptq_bias_without_a_host_read(dtype, bias):
    layer = _prepared_layer(dtype, centroids=16, bias=bias)
    x = torch.zeros((32, 128), dtype=dtype, device="cuda")
    x[:, 0] = 2048.0
    expected = torch.full((32, 64), 2048.0 + bias, dtype=dtype, device=x.device)
    layer(x)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        eager = layer(x)
    torch.testing.assert_close(eager, expected, rtol=0, atol=0)
    assert not any(event.key == "aten::equal" for event in profile.key_averages())

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(x)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@requires_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_prepared_prefill_passes_stream_local_validation_to_the_actual_dequantizer(monkeypatch):
    layer = _prepared_layer(torch.float16, centroids=12, bias=None)
    checks = []
    real = vptq_cuda.vptq_cuda_dequantize

    def observe(*args, **kwargs):
        checks.append(kwargs.get("validate_on_device", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(vptq_cuda, "vptq_cuda_dequantize", observe)
    x = torch.zeros((32, 128), dtype=torch.float16, device="cuda")
    x[:, 0] = 0.125
    expected = torch.full((32, 64), 0.125, dtype=x.dtype, device=x.device)
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    layer.clear_weight_cache()
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    assert checks == [True, False]
