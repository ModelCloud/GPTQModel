# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ CUDA dense decode bounds its reconstructed weight by output-row tiles."""

from __future__ import annotations

import pytest
import torch

import gptqmodel.nn_modules.qlinear.vptq_cuda as vptq_cuda_module
import gptqmodel.nn_modules.qlinear.vptq_torch as vptq_torch_module
import gptqmodel.utils.vptq_cuda as vptq_cuda_utils
from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.utils.vptq import pack_vptq_indices


requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="the native VPTQ CUDA kernels require an NVIDIA GPU",
)


def _codes(shape, bound, generator):
    return torch.randint(0, bound, shape, generator=generator, dtype=torch.int64)


def _packed_cuda_layer(
    *,
    in_features,
    out_features,
    dtype=torch.float16,
    vector_len=8,
    num_centroids=16,
    num_res_centroids=4,
    group_size=128,
    seed=20261228,
):
    module = VPTQCudaLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        vector_lens=(-1, vector_len),
        num_centroids=(-1, num_centroids),
        num_res_centroids=(-1, num_res_centroids),
        group_size=group_size,
        dtype=dtype,
    ).cuda().eval()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        module.centroids.weight.copy_(
            (torch.randn(module.centroids.weight.shape, generator=generator) * 0.2).to(dtype)
        )
        if module.enable_residual:
            module.res_centroids.weight.copy_(
                (
                    torch.randn(module.res_centroids.weight.shape, generator=generator)
                    * 0.05
                ).to(dtype)
            )
        main_codes = _codes(
            (module.group_num, module.num_indices, module.group_size),
            module.num_centroids,
            generator,
        )
        res_codes = None
        if module.enable_residual:
            res_codes = _codes(
                (module.group_num, module.num_indices, module.group_size),
                module.num_res_centroids,
                generator,
            )
        packed = torch.stack(
            [
                pack_vptq_indices(
                    main_codes[group],
                    module.index_bits,
                    res_indices=None if res_codes is None else res_codes[group],
                    res_bits=module.res_index_bits,
                )
                for group in range(module.group_num)
            ]
        )
        module.indices.copy_(packed)
    module.post_init()
    return module, main_codes, res_codes


def _oracle_weight(module, main_codes, res_codes):
    """Rebuild the weight from known codes without the native dequantizer."""

    rows = module.num_indices * module.vector_len
    columns = module.group_num * module.group_size
    weight = torch.zeros((rows, columns), dtype=torch.float64)
    for group in range(module.group_num):
        centroids = module.centroids.weight[group].to(torch.float64).reshape(
            module.num_centroids, module.vector_len
        )
        selected = centroids[main_codes[group].to(centroids.device)]
        if res_codes is not None:
            residual = module.res_centroids.weight[group].to(torch.float64).reshape(
                module.num_res_centroids, module.vector_len
            )
            selected = selected + residual[res_codes[group].to(residual.device)]
        selected = selected.permute(0, 2, 1).reshape(rows, module.group_size)
        weight[:, group * module.group_size : (group + 1) * module.group_size] = selected
    return weight[: module.out_features, : module.in_features].to(
        module.centroids.weight.dtype
    )


def _record_dequantize_calls(monkeypatch):
    ranges = []
    real_dequantize = vptq_cuda_utils.vptq_cuda_dequantize

    def record_dequantize(*args, **kwargs):
        ranges.append(
            (
                kwargs.get("preserve_half_range"),
                kwargs.get("index_start", 0),
                kwargs.get("index_end"),
            )
        )
        return real_dequantize(*args, **kwargs)

    monkeypatch.setattr(vptq_cuda_utils, "vptq_cuda_dequantize", record_dequantize)
    return ranges


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_tiled_dense_bounds_peak_and_matches_full_gemm(monkeypatch):
    in_features, out_features = 14336, 4096
    module, _, _ = _packed_cuda_layer(
        in_features=in_features,
        out_features=out_features,
        vector_len=8,
        group_size=in_features,
        num_res_centroids=-1,
    )
    x = torch.randn(16, in_features, device="cuda", dtype=torch.float16)
    module(x)
    torch.cuda.synchronize()

    with monkeypatch.context() as patch:
        # The same module's single-GEMM path is the performance/correctness control.
        patch.setattr(VPTQCudaLinear, "_forward_tile_bounds", lambda self, **kwargs: None)
        reference = module(x)

    calls = _record_dequantize_calls(monkeypatch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    actual = module(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base

    dense_bytes = (
        out_features * in_features * torch.tensor([], dtype=torch.float16).element_size()
    )
    assert len(calls) > 1, "the dense prefill path did not split into bounded tiles"
    ranges = [(start, end) for _, start, end in calls]
    assert ranges[0][0] == 0
    assert all(end is not None for _, end in ranges)
    for (_, end), (next_start, _) in zip(ranges, ranges[1:]):
        assert next_start == end
    assert ranges[-1][1] == module.num_indices
    # The full FP16 weight alone is 112 MiB; each tile is capped near 32 MiB.
    assert peak < dense_bytes, (
        f"tiled dense peak {peak / 2**20:.1f} MiB reached the full weight "
        f"{dense_bytes / 2**20:.1f} MiB"
    )
    torch.testing.assert_close(actual, reference, rtol=2e-3, atol=2e-3)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("vector_len", [4, 8])
@torch.inference_mode()
def test_vptq_cuda_tiled_dense_matches_independent_oracle(monkeypatch, vector_len):
    in_features, out_features = 512, 257
    module, main_codes, res_codes = _packed_cuda_layer(
        in_features=in_features,
        out_features=out_features,
        vector_len=vector_len,
        num_res_centroids=4,
        group_size=128,
    )
    # Force multiple tiles while keeping the independent oracle small.
    monkeypatch.setattr(vptq_torch_module, "_VPTQ_FORWARD_TILE_BYTES", 256 * 1024)
    monkeypatch.setattr(
        vptq_cuda_module, "_VPTQ_CUDA_TILED_MIN_BYTES", 0, raising=False
    )
    calls = _record_dequantize_calls(monkeypatch)

    x = torch.randn(8, in_features, device="cuda", dtype=torch.float16)
    actual = module(x)
    assert len(calls) > 1
    weight = _oracle_weight(module, main_codes, res_codes).to(x.device).to(torch.float64)
    expected = (x.to(torch.float64) @ weight.t()).to(torch.float16)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_tiled_dense_graph_capture_replays(monkeypatch):
    in_features, out_features = 512, 257
    module = VPTQCudaLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        vector_lens=(-1, 4),
        num_centroids=(-1, 12),
        num_res_centroids=(-1, -1),
        group_size=128,
        dtype=torch.float16,
    ).cuda().eval()
    generator = torch.Generator().manual_seed(31)
    with torch.no_grad():
        module.centroids.weight.copy_(
            (torch.randn(module.centroids.weight.shape, generator=generator) * 0.2).to(
                torch.float16
            )
        )
        codes = _codes(
            (module.group_num, module.num_indices, module.group_size),
            module.num_centroids,
            generator,
        )
        packed = torch.stack(
            [
                pack_vptq_indices(codes[group], module.index_bits)
                for group in range(module.group_num)
            ]
        )
        module.indices.copy_(packed)
    module.post_init()
    monkeypatch.setattr(vptq_torch_module, "_VPTQ_FORWARD_TILE_BYTES", 256 * 1024)
    monkeypatch.setattr(
        vptq_cuda_module, "_VPTQ_CUDA_TILED_MIN_BYTES", 0, raising=False
    )
    calls = _record_dequantize_calls(monkeypatch)
    static_input = torch.randn(8, in_features, device="cuda", dtype=torch.float16)
    module(static_input)
    calls.clear()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = module(static_input)
    assert len(calls) > 1, "graph capture did not run the tiled path"

    static_input.copy_(torch.randn_like(static_input))
    graph.replay()
    torch.cuda.synchronize()
    eager = module(static_input)
    torch.testing.assert_close(captured, eager, rtol=0, atol=0)


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_dequantize_index_range_matches_full():
    in_features, out_features = 128, 67
    module, _, _ = _packed_cuda_layer(
        in_features=in_features,
        out_features=out_features,
        vector_len=8,
        group_size=128,
        num_res_centroids=-1,
    )
    full = module._dequantize_cuda(out_dtype=torch.float16)
    start, end = 3, 8
    row_start = start * module.vector_len
    row_end = min(end * module.vector_len, out_features)
    tile = module._dequantize_cuda(
        out_dtype=torch.float16, index_start=start, index_end=end
    )
    assert torch.equal(tile, full[row_start:row_end])

    empty = module._dequantize_cuda(
        out_dtype=torch.float16,
        index_start=module.num_indices,
        index_end=module.num_indices,
    )
    assert empty.shape == (0, in_features)
    empty_mid = module._dequantize_cuda(
        out_dtype=torch.float16, index_start=start, index_end=start
    )
    assert empty_mid.shape == (0, in_features)
    with pytest.raises(RuntimeError, match="index range"):
        module._dequantize_cuda(
            out_dtype=torch.float16,
            index_start=0,
            index_end=module.num_indices + 1,
        )


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_wide_prefill_keeps_one_full_weight_call(monkeypatch):
    in_features, out_features = 128, 64
    module = VPTQCudaLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        vector_lens=(-1, 4),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, 4),
        group_size=128,
        dtype=torch.float16,
    ).cuda().eval()
    with torch.no_grad():
        module.indices.zero_()
        module.centroids.weight.fill_(40000.0)
        module.res_centroids.weight.fill_(40000.0)
    module.post_init()
    monkeypatch.setattr(vptq_torch_module, "_VPTQ_FORWARD_TILE_BYTES", 1)
    monkeypatch.setattr(
        vptq_cuda_module, "_VPTQ_CUDA_TILED_MIN_BYTES", 0, raising=False
    )
    calls = _record_dequantize_calls(monkeypatch)
    # Decode-sized batches tile the wide path; prefill-sized batches keep one
    # full-width GEMM (the decode limit is 64 rows).
    x = torch.full((128, in_features), 0.0005, device="cuda", dtype=torch.float16)
    module(x)
    assert calls == [(True, 0, None)]
