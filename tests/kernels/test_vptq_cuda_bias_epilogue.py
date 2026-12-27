# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="VPTQ CUDA native bias requires NVIDIA CUDA",
)
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vector_len", [4, 8])
@pytest.mark.parametrize("stored_bias", [-2048.0, -2047.75])
def test_vptq_cuda_uses_the_canonical_bias_in_packed_decode(monkeypatch, vector_len, stored_bias, dtype):
    k, n = 128, 32
    layer = VPTQCudaLinear(
        bits=4, group_size=-1, in_features=k, out_features=n, bias=True,
        vector_lens=(-1, vector_len), num_centroids=(-1, 16),
        num_res_centroids=(-1, -1), dtype=dtype,
    ).cuda().eval()
    device = layer.indices.device
    assert layer.bias.dtype == torch.float32
    with torch.no_grad():
        layer.indices.zero_()
        layer.centroids.weight.fill_(1)
        layer.bias.fill_(stored_bias)
        layer.post_init()

    native_dequantize = layer._dequantize_cuda
    dense_calls = []

    def observe_dense(*args, **kwargs):
        dense_calls.append(True)
        return native_dequantize(*args, **kwargs)

    monkeypatch.setattr(layer, "_dequantize_cuda", observe_dense)
    x = torch.zeros((1, k), dtype=dtype, device=device)
    x[:, 0] = 2048.0
    with torch.inference_mode():
        torch.testing.assert_close(
            layer(x), torch.full((1, n), 2048.0 + stored_bias, device=device, dtype=x.dtype),
            rtol=0, atol=0,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer(x)
        layer.bias.fill_(-2047.625)
        graph.replay()
        torch.testing.assert_close(output, torch.full_like(output, 0.375), rtol=0, atol=0)
    assert not dense_calls
