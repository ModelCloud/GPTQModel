# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ CUDA dense decode bounds FP32 weight and widened-activation scratch."""

from __future__ import annotations

import pytest
import torch

import gptqmodel.nn_modules.qlinear.vptq_cuda as vptq_cuda_module
import gptqmodel.nn_modules.qlinear.vptq_torch as vptq_torch_module
import gptqmodel.utils.vptq_cuda as vptq_cuda_utils
from gptqmodel.nn_modules.qlinear._numerics import (
    linear_fp32_reduce,
    linear_wide_bias,
)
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
    dtype=torch.float16,
    vector_len=8,
    num_centroids=16,
    num_res_centroids=4,
    group_size=None,
    fill=None,
    seed=20261230,
):
    if group_size is None:
        group_size = in_features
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
        if fill is not None:
            module.centroids.weight.fill_(fill)
            if module.enable_residual:
                module.res_centroids.weight.fill_(fill)
        else:
            module.centroids.weight.copy_(
                (torch.randn(module.centroids.weight.shape, generator=generator) * 0.2).to(
                    dtype
                )
            )
            if module.enable_residual:
                module.res_centroids.weight.copy_(
                    (
                        torch.randn(module.res_centroids.weight.shape, generator=generator)
                        * 0.05
                    ).to(dtype)
                )
        for group in range(module.group_num):
            main = torch.randint(
                0,
                module.num_centroids,
                (module.num_indices, module.group_size),
                generator=generator,
                dtype=torch.int64,
            )
            residual = None
            if module.enable_residual:
                residual = torch.randint(
                    0,
                    module.num_res_centroids,
                    (module.num_indices, module.group_size),
                    generator=generator,
                    dtype=torch.int64,
                )
            module.indices[group].copy_(
                pack_vptq_indices(
                    main,
                    module.index_bits,
                    res_indices=residual,
                    res_bits=module.res_index_bits,
                )
            )
    module.post_init()
    return module


def _record_dequantize_calls(monkeypatch):
    calls = []
    real_dequantize = vptq_cuda_utils.vptq_cuda_dequantize

    def record_dequantize(*args, **kwargs):
        calls.append(
            (
                kwargs.get("preserve_half_range"),
                kwargs.get("index_start", 0),
                kwargs.get("index_end"),
                kwargs.get("out_dtype"),
            )
        )
        return real_dequantize(*args, **kwargs)

    monkeypatch.setattr(vptq_cuda_utils, "vptq_cuda_dequantize", record_dequantize)
    return calls


def _peak_bytes(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return out, torch.cuda.max_memory_allocated() - base


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_fp32_activation_avoids_second_weight_copy(monkeypatch):
    """A wider activation decodes once to FP32 instead of FP16 then FP32."""

    in_features, out_features = 4096, 4096
    module = _packed_cuda_layer(
        in_features=in_features,
        out_features=out_features,
        num_res_centroids=-1,
        group_size=in_features,
    )
    x = torch.randn(8, in_features, device="cuda", dtype=torch.float32)
    module(x)
    calls = _record_dequantize_calls(monkeypatch)
    actual, peak = _peak_bytes(lambda: module(x))
    assert calls == [(True, 0, None, torch.float32)], (
        "FP32 activations must decode directly to FP32 with codebook rounding"
    )
    full_fp16_weight = out_features * in_features * 2
    # The old path held an FP16 weight and a second FP32 copy (~104 MiB here).
    assert peak < full_fp16_weight * 3, (
        f"FP32 activation peak {peak / 2**20:.1f} MiB still stages a second weight"
    )

    # The old two-stage path is the bitwise parity control for the new
    # single-pass kernel output.
    reference_weight = module._dequantize_cuda(out_dtype=torch.float16).to(
        dtype=torch.float32
    )
    expected = linear_fp32_reduce(x, reference_weight, None)
    assert torch.equal(actual, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_fp32_activation_tiles_large_decode(monkeypatch):
    in_features, out_features = 14336, 4096
    module = _packed_cuda_layer(
        in_features=in_features,
        out_features=out_features,
        num_res_centroids=-1,
        group_size=in_features,
    )
    x = torch.randn(8, in_features, device="cuda", dtype=torch.float32)
    module(x)
    calls = _record_dequantize_calls(monkeypatch)
    actual, peak = _peak_bytes(lambda: module(x))
    assert len(calls) > 1, "large FP32 decode did not split into bounded tiles"
    assert all(call[0] is True and call[3] == torch.float32 for call in calls)
    ranges = [(start, end) for _, start, end, _ in calls]
    assert ranges[0][0] == 0
    assert all(end is not None for _, end in ranges)
    for (_, end), (next_start, _) in zip(ranges, ranges[1:]):
        assert next_start == end
    assert ranges[-1][1] == module.num_indices
    # The old tiled path staged an FP16 tile and a second FP32 cast tile
    # (~104 MiB); the single-pass tile stays near 40 MiB.
    assert peak < 64 * 1024 * 1024, (
        f"tiled FP32 activation peak {peak / 2**20:.1f} MiB exceeded 64 MiB"
    )

    with monkeypatch.context() as patch:
        patch.setattr(vptq_cuda_module, "_VPTQ_CUDA_TILED_MAX_TOKENS", 0)
        untiled = module(x)
    torch.testing.assert_close(actual, untiled, rtol=2e-3, atol=2e-3)


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_wide_decode_tiles_and_matches_full_weight(monkeypatch):
    in_features, out_features = 14336, 4096
    module = _packed_cuda_layer(
        in_features=in_features,
        out_features=out_features,
        num_res_centroids=4,
        group_size=in_features,
        fill=40000.0,
    )
    x = torch.randn(8, in_features, device="cuda", dtype=torch.float16) * 1e-6
    module(x)
    calls = _record_dequantize_calls(monkeypatch)
    actual, peak = _peak_bytes(lambda: module(x))
    assert len(calls) > 1, "wide FP16 decode did not split into bounded FP32 tiles"
    assert all(call[0] is True and call[3] is None for call in calls)
    ranges = [(start, end) for _, start, end, _ in calls]
    assert ranges[0][0] == 0
    assert all(end is not None for _, end in ranges)
    for (_, end), (next_start, _) in zip(ranges, ranges[1:]):
        assert next_start == end
    assert ranges[-1][1] == module.num_indices
    assert peak < 64 * 1024 * 1024, (
        f"tiled wide decode peak {peak / 2**20:.1f} MiB exceeded 64 MiB"
    )

    full_weight = module._dequantize_cuda(preserve_half_range=True)
    expected = linear_wide_bias(x, full_weight, None)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_wide_small_layer_keeps_single_gemm(monkeypatch):
    """Layers below the tile threshold keep one GEMM to avoid launch cost."""

    in_features, out_features = 4096, 4096
    module = _packed_cuda_layer(
        in_features=in_features,
        out_features=out_features,
        num_res_centroids=4,
        group_size=in_features,
        fill=40000.0,
    )
    x = torch.randn(8, in_features, device="cuda", dtype=torch.float16) * 1e-6
    module(x)
    calls = _record_dequantize_calls(monkeypatch)
    module(x)
    assert calls == [(True, 0, None, None)]


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_wide_tiled_graph_capture_replays(monkeypatch):
    module = _packed_cuda_layer(
        in_features=512,
        out_features=257,
        vector_len=4,
        num_res_centroids=4,
        group_size=128,
        fill=40000.0,
    )
    monkeypatch.setattr(
        vptq_cuda_module, "_VPTQ_CUDA_TILED_MIN_BYTES", 0, raising=False
    )
    monkeypatch.setattr(
        vptq_torch_module,
        "_VPTQ_FORWARD_TILE_BYTES",
        128 * 1024,
        raising=False,
    )
    calls = _record_dequantize_calls(monkeypatch)
    static_input = torch.randn(8, 512, device="cuda", dtype=torch.float16) * 1e-6
    module(static_input)
    calls.clear()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = module(static_input)
    assert len(calls) > 1, "graph capture did not run the tiled wide path"

    static_input.copy_(
        torch.randn(8, 512, device="cuda", dtype=torch.float16) * 1e-6
    )
    graph.replay()
    torch.cuda.synchronize()
    eager = module(static_input)
    torch.testing.assert_close(captured, eager, rtol=0, atol=0)


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_fp32_activation_rounds_codebook_once():
    """FP32 activation keeps FP16 codebook rounding before the wide output."""

    in_features, out_features = 512, 257
    module = _packed_cuda_layer(
        in_features=in_features,
        out_features=out_features,
        vector_len=4,
        num_res_centroids=4,
        group_size=128,
        fill=None,
    )
    with torch.no_grad():
        module.centroids.weight.fill_(1.0)
        module.res_centroids.weight.fill_(2.0**-11)
    module.post_init()
    x = torch.zeros(8, in_features, device="cuda", dtype=torch.float32)
    x[:, 0] = 1.0
    actual = module(x)
    # 1 + 2**-11 is a midpoint between 1.0 and the next FP16 value; the
    # codebook sum must round to even (1.0) before widening to FP32.
    expected = torch.ones(out_features, dtype=torch.float32, device="cuda").expand(8, -1)
    assert torch.equal(actual, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_cuda_wide_path_preserves_overflow_value():
    """Finite FP16-overflow codebook sums stay wide for FP16 activations."""

    in_features, out_features = 512, 257
    module = _packed_cuda_layer(
        in_features=in_features,
        out_features=out_features,
        vector_len=4,
        num_res_centroids=4,
        group_size=128,
        fill=40000.0,
    )
    x = torch.zeros(8, in_features, device="cuda", dtype=torch.float16)
    x[:, 0] = 2.0**-10
    actual = module(x)
    # 40000 + 40000 = 80000 exceeds FP16; 80000 * 2**-10 = 78.125 is finite.
    assert actual.dtype is torch.float16
    expected = torch.full((8, out_features), 78.125, device="cuda", dtype=torch.float16)
    assert torch.equal(actual, expected)
