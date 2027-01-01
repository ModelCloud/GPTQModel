# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ portable Torch CUDA decode/prefill scratch bounds.

The group-major decode must not widen a plain codebook gather to FP32 before
casting to the requested dtype, and the CUDA prefill reduction must bound its
FP32 product plane by row chunks while keeping one full reconstructed weight.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.nn_modules.qlinear.vptq_torch as vptq_torch_module
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.utils.vptq import pack_vptq_indices


requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="the VPTQ portable CUDA path requires an NVIDIA GPU",
)


def _packed_layer(
    *,
    in_features,
    out_features,
    dtype=torch.float16,
    vector_len=8,
    num_centroids=16,
    num_res_centroids=-1,
    group_size=None,
    seed=20261231,
):
    if group_size is None:
        group_size = in_features
    module = VPTQLinear(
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
    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        module.centroids.weight.copy_(
            (
                torch.randn(
                    module.centroids.weight.shape,
                    generator=generator,
                    device="cuda",
                )
                * 0.2
            ).to(dtype)
        )
        if module.enable_residual:
            module.res_centroids.weight.copy_(
                (
                    torch.randn(
                        module.res_centroids.weight.shape,
                        generator=generator,
                        device="cuda",
                    )
                    * 0.05
                ).to(dtype)
            )
        main_codes = torch.randint(
            0,
            module.num_centroids,
            (module.num_indices, module.group_size),
            generator=generator,
            device="cuda",
            dtype=torch.int64,
        )
        residual_codes = None
        if module.enable_residual:
            residual_codes = torch.randint(
                0,
                module.num_res_centroids,
                (module.num_indices, module.group_size),
                generator=generator,
                device="cuda",
                dtype=torch.int64,
            )
        module.indices[0].copy_(
            pack_vptq_indices(
                main_codes,
                module.index_bits,
                res_indices=residual_codes,
                res_bits=module.res_index_bits,
            )
        )
    module._refresh_codebook_bound()
    module.optimized = True
    return module, main_codes, residual_codes


def _oracle_weight(module, main_codes, residual_codes):
    """Rebuild the dense weight from known codes with explicit indexing."""

    table = module.centroids.weight.reshape(-1, module.vector_len)
    selected = table[main_codes]  # [num_indices, group_size, vector_len]
    if residual_codes is not None:
        res_table = module.res_centroids.weight.reshape(-1, module.vector_len)
        selected = selected + res_table[residual_codes]
    weight = selected.permute(0, 2, 1).reshape(
        module.num_indices * module.vector_len,
        module.group_num * module.group_size,
    )
    return weight[: module.out_features, : module.in_features]


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_group_major_decode_avoids_fp32_weight_plane():
    """Plain-codebook decode must not stage a full FP32 copy before casting."""

    in_features, out_features = 4096, 4096
    module, main_codes, _ = _packed_layer(
        in_features=in_features,
        out_features=out_features,
        vector_len=8,
        num_centroids=4096,
        num_res_centroids=-1,
        group_size=in_features,
    )
    module._dequantize_cuda_group_major(torch.float16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    weight = module._dequantize_cuda_group_major(torch.float16)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base

    expected = _oracle_weight(module, main_codes, None)
    assert torch.equal(weight, expected), "group-major decode changed codebook values"
    # The old path held a 64 MiB FP32 weight beside the FP16 gather and output
    # (176 MiB peak); the direct cast peaks at 80 MiB.
    assert peak < 112 * 1024 * 1024, (
        f"group-major decode peak {peak / 2**20:.1f} MiB still stages an FP32 weight"
    )


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@torch.inference_mode()
def test_vptq_group_major_cast_matches_oracle(dtype):
    """Every requested decode dtype matches the independent cast oracle bitwise."""

    in_features, out_features = 512, 257
    module, main_codes, _ = _packed_layer(
        in_features=in_features,
        out_features=out_features,
        vector_len=4,
        num_centroids=16,
        num_res_centroids=-1,
        group_size=in_features,
    )
    actual = module._dequantize_cuda_group_major(dtype)
    expected = _oracle_weight(module, main_codes, None).to(dtype)
    assert torch.equal(actual, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("rows", [2048, 2049])
@torch.inference_mode()
def test_vptq_portable_prefill_matches_fp64_oracle(rows):
    """The row-chunk boundary must match an independent FP64 reference."""

    in_features, out_features = 16, 4096
    module, main_codes, residual_codes = _packed_layer(
        in_features=in_features,
        out_features=out_features,
        vector_len=4,
        num_centroids=8,
        num_res_centroids=4,
        group_size=in_features,
    )
    generator = torch.Generator(device="cuda").manual_seed(31)
    x = torch.randn(
        rows, in_features, generator=generator, device="cuda", dtype=torch.float16
    )
    actual = module(x)
    weight = _oracle_weight(module, main_codes, residual_codes)
    expected = (x.to(torch.float64) @ weight.to(torch.float64).t()).to(torch.float16)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype is torch.float16


@requires_nvidia_cuda
@pytest.mark.cuda
@torch.inference_mode()
def test_vptq_prefill_bounds_fp32_product_plane(monkeypatch):
    """Prefill must bound its FP32 product plane while keeping one weight decode."""

    in_features, out_features, rows = 1024, 14336, 4096
    module, _, _ = _packed_layer(
        in_features=in_features,
        out_features=out_features,
        vector_len=8,
        num_centroids=16,
        num_res_centroids=4,
        group_size=in_features,
    )
    generator = torch.Generator(device="cuda").manual_seed(37)
    x = torch.randn(
        rows, in_features, generator=generator, device="cuda", dtype=torch.float16
    )

    # Measure the shipped path with no previous full output live.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    actual = module(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base

    # The same tree's single full-product path is the parity control.
    with monkeypatch.context() as patch:
        patch.setattr(
            vptq_torch_module, "_vptq_prefill_chunk_rows", lambda *_: None, raising=False
        )
        reference = module(x)

    assert torch.equal(actual, reference), "row chunks changed the reduction result"
    # A 4096 x 14336 FP32 product plane alone is 224 MiB; the 1024-row chunks
    # keep the peak below the old 364 MiB single-plane path.
    assert peak < 300 * 1024 * 1024, (
        f"prefill peak {peak / 2**20:.1f} MiB still stages the full FP32 product plane"
    )


@requires_nvidia_cuda
@pytest.mark.parametrize("chunk_rows", [3, 11])
def test_strided_prefill_slices_before_flattening(chunk_rows):
    x = torch.randn(5, 7, 32, device="cuda", dtype=torch.float16).transpose(0, 1)
    chunks = list(vptq_torch_module._vptq_row_chunks(x, chunk_rows))
    for chunk in chunks:
        assert chunk.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        assert chunk.numel() <= chunk_rows * x.shape[-1]
    weight = torch.eye(32, device=x.device, dtype=x.dtype)
    actual = vptq_torch_module._vptq_chunked_fp32_reduce(x, weight, None, 35, chunk_rows)
    torch.testing.assert_close(actual, x, rtol=0, atol=0)
