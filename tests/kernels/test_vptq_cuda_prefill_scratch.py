# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ CUDA dense prefill bounds its FP32 reduction product plane."""

from __future__ import annotations

import pytest
import torch

import gptqmodel.nn_modules.qlinear.vptq_cuda as vptq_cuda_module
from gptqmodel.nn_modules.qlinear._numerics import linear_fp32_reduce
from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.utils.vptq import pack_vptq_indices


requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="the native VPTQ CUDA kernels require an NVIDIA GPU",
)


def _packed_cuda_layer(
    *,
    in_features,
    out_features,
    vector_len=8,
    num_centroids=16,
    num_res_centroids=4,
    group_size=None,
    seed=20261231,
):
    if group_size is None:
        group_size = in_features
    module = VPTQCudaLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        vector_lens=(-1, vector_len),
        num_centroids=(-1, num_centroids),
        num_res_centroids=(-1, num_res_centroids),
        group_size=group_size,
        dtype=torch.float16,
    ).cuda().eval()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        module.centroids.weight.copy_(
            (torch.randn(module.centroids.weight.shape, generator=generator) * 0.2).to(
                torch.float16
            )
        )
        module.res_centroids.weight.copy_(
            (torch.randn(module.res_centroids.weight.shape, generator=generator) * 0.05).to(
                torch.float16
            )
        )
        module.bias.fill_(0.5)
        main_codes = torch.randint(
            0,
            module.num_centroids,
            (module.group_num, module.num_indices, module.group_size),
            generator=generator,
            dtype=torch.int64,
        )
        res_codes = torch.randint(
            0,
            module.num_res_centroids,
            main_codes.shape,
            generator=generator,
            dtype=torch.int64,
        )
        for group in range(module.group_num):
            module.indices[group].copy_(
                pack_vptq_indices(
                    main_codes[group],
                    module.index_bits,
                    res_indices=res_codes[group],
                    res_bits=module.res_index_bits,
                )
            )
    module.post_init()
    return module, main_codes, res_codes


def _oracle_weight(module, main_codes, res_codes, device):
    """Reconstruct the decoded weight in FP64 independently of the native kernel."""

    rows = module.num_indices * module.vector_len
    columns = module.group_num * module.group_size
    weight = torch.zeros((rows, columns), dtype=torch.float64, device=device)
    for group in range(module.group_num):
        centroids = module.centroids.weight[group].to(device=device, dtype=torch.float64).reshape(
            module.num_centroids, module.vector_len
        )
        selected = centroids[main_codes[group].to(centroids.device)]
        residual = module.res_centroids.weight[group].to(
            device=device, dtype=torch.float64
        ).reshape(
            module.num_res_centroids, module.vector_len
        )
        selected = selected + residual[res_codes[group].to(residual.device)]
        selected = selected.permute(0, 2, 1).reshape(rows, module.group_size)
        weight[:, group * module.group_size : (group + 1) * module.group_size] = selected
    return weight[: module.out_features, : module.in_features].to(
        module.centroids.weight.dtype
    )


def _record_linear_calls(monkeypatch):
    rows = []
    real_reduce = vptq_cuda_module.linear_fp32_reduce

    def record_reduce(x, weight, bias=None):
        rows.append(x.shape[0])
        return real_reduce(x, weight, bias)

    monkeypatch.setattr(vptq_cuda_module, "linear_fp32_reduce", record_reduce)
    return rows


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_prefill_chunks_match_fp64_oracle(monkeypatch):
    module, main_codes, res_codes = _packed_cuda_layer(
        in_features=64,
        out_features=14336,
    )
    x = torch.randn(
        2, 1024, 64, device="cuda", dtype=torch.float16
    )
    calls = _record_linear_calls(monkeypatch)
    actual = module(x)
    # Wide output (>8192) uses 1024-row chunks; the layer's FP32 product plane
    # (2048 x 14336 x 4 B = 112 MiB) exceeds the 32 MiB budget.
    assert calls == [1024, 1024], "prefill did not split into bounded row chunks"
    assert actual.shape == (2, 1024, 14336)
    weight = _oracle_weight(module, main_codes, res_codes, x.device).to(torch.float64)
    expected = torch.nn.functional.linear(
        x.to(torch.float64), weight, module.bias.to(torch.float64)
    ).to(torch.float16)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_prefill_chunk_bounds_peak(monkeypatch):
    module, _, _ = _packed_cuda_layer(
        in_features=64,
        out_features=16384,
    )
    x = torch.randn(4096, 64, device="cuda", dtype=torch.float16)
    calls = _record_linear_calls(monkeypatch)
    module(x)
    torch.cuda.synchronize()
    calls.clear()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    module(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    # The single-GEMM product plane alone is 4096 x 16384 x 4 B = 256 MiB;
    # bounding it to 64 MiB keeps the whole forward peak under 300 MiB.
    assert peak < 300 * 1024 * 1024, (
        f"prefill peak {peak / 2**20:.1f} MiB reached the unbounded product plane"
    )
    assert len(calls) == 4, "wide-output prefill did not use four 1024-row chunks"


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_prefill_chunk_leaves_decode_and_fp32_unchanged(monkeypatch):
    decode_module, _, _ = _packed_cuda_layer(
        in_features=64,
        out_features=14336,
    )
    decode = torch.randn(8, 64, device="cuda", dtype=torch.float16)
    calls = _record_linear_calls(monkeypatch)
    decode_module(decode)
    assert calls == [8], "decode must keep its single reduction"

    calls.clear()
    fp32_module, _, _ = _packed_cuda_layer(
        in_features=64,
        out_features=14336,
    )
    fp32_prefill = torch.randn(2048, 64, device="cuda", dtype=torch.float32)
    fp32_module(fp32_prefill)
    assert calls == [2048], "FP32 activation has no FP32 product plane to bound"


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_chunked_prefill_graph_replays():
    module, _, _ = _packed_cuda_layer(
        in_features=64,
        out_features=14336,
    )
    static_input = torch.randn(
        2048, 64, device="cuda", dtype=torch.float16
    )
    module(static_input)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = module(static_input)

    static_input.copy_(
        torch.randn(2048, 64, device="cuda", dtype=torch.float16)
    )
    graph.replay()
    torch.cuda.synchronize()
    eager = module(static_input)
    torch.testing.assert_close(captured, eager, rtol=2e-3, atol=2e-3)


@requires_nvidia_cuda
@pytest.mark.cuda
def test_vptq_cuda_chunked_prefill_matches_single_gemm_gradients():
    module, _, _ = _packed_cuda_layer(
        in_features=64,
        out_features=16384,
    )
    x = torch.randn(2048, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        actual = module(x)
        actual.sum().backward()
        weight = module._dequantize_cuda(out_dtype=torch.float16)
        expected = linear_fp32_reduce(reference_x, weight, module.bias)
        expected.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=2e-3, atol=2e-3)
