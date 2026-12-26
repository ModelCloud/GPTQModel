# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Grouped (`group_size` != -1) AllSpark W8A16 CUDA coverage.

The grouped path is still a canonical GPTQ/AWQ checkpoint: only the existing
scale/zero group axis changes. These tests pin the kernel/repack/module math
against an independent FP64 oracle, the AWQ zero-point convention, split-K
shapes, and the canonical state-dict contract.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.utils.allspark as allspark_utils
from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear
from gptqmodel.nn_modules.qlinear.allspark_awq import AllSparkAwqLinear
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.allspark import (
    allspark_gemm,
    allspark_repack,
    allspark_repack_awq,
    allspark_supported,
    prewarm_allspark_extension,
)
from gptqmodel.utils.rocm import IS_ROCM


pytestmark = pytest.mark.skipif(
    IS_ROCM or not allspark_supported(),
    reason="grouped AllSpark CUDA kernel requires an Ampere+ NVIDIA GPU",
)

DTYPES = [torch.float16, torch.bfloat16]
GROUPS = [32, 64, 128]


@pytest.fixture(scope="module", autouse=True)
def _prewarm():
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"


def _gptq_inputs(k, n, group_size, dtype, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
    scales = (
        torch.rand(k // group_size, n, device="cuda", dtype=torch.float32, generator=gen)
        * 0.01
        + 0.001
    ).to(dtype)
    return codes, scales


def _awq_inputs(k, n, group_size, dtype, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
    zeros = torch.randint(0, 256, (k // group_size, n), device="cuda", dtype=torch.int32, generator=gen)
    scales = (
        torch.rand(k // group_size, n, device="cuda", dtype=torch.float32, generator=gen)
        * 0.01
        + 0.001
    ).to(dtype)
    return codes, zeros, scales


def _dense_weight(codes, scales, group_size, dtype, *, zeros=None):
    k, n = codes.shape
    weight = torch.empty(k, n, dtype=dtype, device="cuda")
    for group in range(k // group_size):
        lo = group * group_size
        hi = lo + group_size
        values = (codes[lo:hi].double() - (zeros[group].double()[None, :] if zeros is not None else 128.0))
        weight[lo:hi] = (values * scales[group].double()[None, :]).to(dtype)
    return weight


def _assert_rounded_close(out, ref64, dtype):
    rounded = ref64.to(dtype)
    step = (
        torch.nextafter(rounded, torch.full_like(rounded, float("inf"))).double()
        - rounded.double()
    ).abs()
    excess = ((out.double() - ref64).abs() - step).clamp_min(0)
    assert torch.all(excess <= 2e-3 + 2e-3 * ref64.abs()), float(excess.max())


@pytest.mark.parametrize("group_size", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m", [1, 16, 64])
def test_grouped_gptq_matches_fp64_oracle(group_size, dtype, m):
    k, n = 256, 128
    codes, scales = _gptq_inputs(k, n, group_size, dtype, seed=group_size + m)
    packed, packed_scales, _ = allspark_repack(
        codes.to(torch.uint8), scales, n, k, group_size=group_size
    )
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    out = allspark_gemm(x, packed, packed_scales, n, group_size=group_size)
    ref64 = x.double() @ _dense_weight(codes, scales, group_size, dtype).double()
    assert out.dtype == dtype
    _assert_rounded_close(out, ref64, dtype)


@pytest.mark.parametrize("group_size", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_grouped_awq_matches_fp64_oracle(group_size, dtype):
    k, n = 256, 128
    codes, zeros, scales = _awq_inputs(k, n, group_size, dtype, seed=group_size)
    qweight, qzeros = pack_awq(codes, zeros, 8)
    packed, packed_scales, packed_zeros = allspark_repack_awq(
        qweight, qzeros, scales, n, k, group_size
    )
    x = torch.randn(8, k, dtype=dtype, device="cuda")
    out = allspark_gemm(x, packed, packed_scales, n, b_qzeros=packed_zeros, group_size=group_size)
    ref64 = x.double() @ _dense_weight(codes, scales, group_size, dtype, zeros=zeros).double()
    assert out.dtype == dtype
    _assert_rounded_close(out, ref64, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_grouped_awq_zero_point_convention_is_load_bearing(dtype):
    k, n, group_size = 256, 128, 32
    codes, zeros, scales = _awq_inputs(k, n, group_size, dtype, seed=91)
    qweight, qzeros = pack_awq(codes, zeros, 8)
    packed, packed_scales, packed_zeros = allspark_repack_awq(
        qweight, qzeros, scales, n, k, group_size
    )
    x = torch.randn(8, k, dtype=dtype, device="cuda")
    good = allspark_gemm(x, packed, packed_scales, n, b_qzeros=packed_zeros, group_size=group_size)
    bad = allspark_gemm(
        x,
        packed,
        packed_scales,
        n,
        b_qzeros=(packed_zeros.float() + 128.0).to(dtype),
        group_size=group_size,
    )
    ref = x.double() @ _dense_weight(codes, scales, group_size, dtype, zeros=zeros).double()
    good_rel = (good.double() - ref).abs().max().item() / ref.abs().max().item()
    bad_rel = (bad.double() - ref).abs().max().item() / ref.abs().max().item()
    assert good_rel < 2e-2, good_rel
    assert bad_rel > 0.05 and bad_rel > 10 * good_rel, (good_rel, bad_rel)


@pytest.mark.parametrize("group_size", GROUPS)
def test_grouped_split_k_matches_fp64_oracle(group_size):
    k, n = 4096, 256
    dtype = torch.float16
    codes, scales = _gptq_inputs(k, n, group_size, dtype, seed=7)
    packed, packed_scales, _ = allspark_repack(
        codes.to(torch.uint8), scales, n, k, group_size=group_size
    )
    x = torch.randn(64, k, dtype=dtype, device="cuda")
    out = allspark_gemm(x, packed, packed_scales, n, group_size=group_size)
    ref64 = x.double() @ _dense_weight(codes, scales, group_size, dtype).double()
    _assert_rounded_close(out, ref64, dtype)


@pytest.mark.parametrize("group_size", GROUPS)
def test_grouped_large_m_bias_stays_on_mma_path(group_size):
    """Grouped M>1024 must stay on the grouped MMA path (no cuBLAS fallback)."""

    k, n, m = 256, 128, 1025
    dtype = torch.float16
    codes, scales = _gptq_inputs(k, n, group_size, dtype, seed=group_size + 101)
    bias = torch.randn(n, dtype=dtype, device="cuda")
    packed, packed_scales, _ = allspark_repack(
        codes.to(torch.uint8), scales, n, k, group_size=group_size
    )
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    out = allspark_gemm(x, packed, packed_scales, n, bias=bias, group_size=group_size)
    ref64 = x.double() @ _dense_weight(codes, scales, group_size, dtype).double()
    ref64 += bias.double()[None, :]
    _assert_rounded_close(out, ref64, dtype)


@pytest.mark.parametrize("group_size", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_grouped_gptq_large_m_cublas_fallback_matches_fp64(group_size, dtype, monkeypatch):
    """Force the grouped dequant+cuBLAS path and check its affine pass."""

    # Lower the dispatch threshold so the test exercises the fallback on Ada
    # (which otherwise raises its threshold to 16384).
    monkeypatch.setattr(allspark_utils, "ALLSPARK_M_CUBLAS_THRESHOLD", 0)
    k, n, m = 256, 128, 2049
    codes, scales = _gptq_inputs(k, n, group_size, dtype, seed=group_size + m)
    packed, packed_scales, _ = allspark_repack(
        codes.to(torch.uint8), scales, n, k, group_size=group_size
    )
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    out = allspark_gemm(x, packed, packed_scales, n, group_size=group_size)
    ref64 = x.double() @ _dense_weight(codes, scales, group_size, dtype).double()
    _assert_rounded_close(out, ref64, dtype)


@pytest.mark.parametrize("group_size", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_grouped_awq_large_m_cublas_fallback_matches_fp64(group_size, dtype, monkeypatch):
    monkeypatch.setattr(allspark_utils, "ALLSPARK_M_CUBLAS_THRESHOLD", 0)
    k, n, m = 256, 128, 2049
    codes, zeros, scales = _awq_inputs(k, n, group_size, dtype, seed=group_size + 11)
    qweight, qzeros = pack_awq(codes, zeros, 8)
    packed, packed_scales, packed_zeros = allspark_repack_awq(
        qweight, qzeros, scales, n, k, group_size
    )
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    out = allspark_gemm(
        x, packed, packed_scales, n, b_qzeros=packed_zeros, group_size=group_size
    )
    ref64 = x.double() @ _dense_weight(
        codes, scales, group_size, dtype, zeros=zeros
    ).double()
    _assert_rounded_close(out, ref64, dtype)


@pytest.mark.parametrize("group_size", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_grouped_gptq_module_load_and_export(group_size, dtype):
    k, n = 256, 128
    codes, scales = _gptq_inputs(k, n, group_size, dtype, seed=group_size)
    qweight = (
        (codes.view(k // 4, 4, n) << (torch.arange(4, device="cuda", dtype=torch.int32) * 8).view(1, 4, 1))
        .sum(1)
        .to(torch.int32)
    )
    module = AllSparkLinear(
        bits=8,
        group_size=group_size,
        desc_act=False,
        sym=True,
        in_features=k,
        out_features=n,
        bias=False,
        dtype=dtype,
    ).cuda()
    module.qweight.data.copy_(qweight)
    module.scales.data.copy_(scales.contiguous())
    module.post_init()
    x = torch.randn(4, k, dtype=dtype, device="cuda")
    out = module(x)
    ref64 = x.double() @ _dense_weight(codes, scales, group_size, dtype).double()
    _assert_rounded_close(out, ref64, dtype)
    assert module.scales.shape == (k // group_size, n)
    assert module.scales_packed.shape == (k // group_size, 128)
    assert "qweight_packed" not in module.state_dict()
    assert "scales" in module.state_dict()


@pytest.mark.parametrize("group_size", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_grouped_awq_module_load_and_export(group_size, dtype):
    k, n = 256, 128
    codes, zeros, scales = _awq_inputs(k, n, group_size, dtype, seed=group_size)
    qweight, qzeros = pack_awq(codes, zeros, 8)
    module = AllSparkAwqLinear(
        bits=8,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=k,
        out_features=n,
        bias=False,
        register_buffers=True,
        dtype=dtype,
    ).cuda()
    module.qweight.copy_(qweight)
    module.qzeros.copy_(qzeros.to(module.qzeros.dtype))
    module.scales.copy_(scales.contiguous())
    module.post_init()
    x = torch.randn(4, k, dtype=dtype, device="cuda")
    out = module(x)
    ref64 = x.double() @ _dense_weight(codes, scales, group_size, dtype, zeros=zeros).double()
    _assert_rounded_close(out, ref64, dtype)
    assert module.qzeros.shape == (k // group_size, n // 4)
    assert module.scales_packed.shape == (k // group_size, 128)
    assert "scales_packed" not in module.state_dict()
    assert {"qweight", "qzeros", "scales"} <= set(module.state_dict())


@pytest.mark.parametrize("group_size", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_grouped_awq_pack_accepts_grouped_zeros(group_size, dtype):
    k, n = 256, 128
    linear = torch.nn.Linear(k, n, bias=False).to(dtype).cuda()
    scales = (torch.rand(n, k // group_size, device="cuda") * 0.01 + 0.001).to(dtype)
    zeros = torch.randint(1, 256, (n, k // group_size), device="cuda", dtype=torch.int32)
    module = AllSparkAwqLinear(
        bits=8,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=k,
        out_features=n,
        bias=False,
        register_buffers=True,
        dtype=dtype,
    ).cuda()
    module.pack(linear, scales, zeros)
    module.post_init()
    assert module.scales.shape == (k // group_size, n)
    assert module.qzeros.shape == (k // group_size, n // 4)
    x = torch.randn(4, k, dtype=dtype, device="cuda")
    out = module(x)
    assert out.shape == (4, n)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_single_group_k_alias_is_supported(dtype):
    k, n = 256, 128
    codes, scales = _gptq_inputs(k, n, k, dtype, seed=17)
    qweight = (
        (codes.view(k // 4, 4, n) << (torch.arange(4, device="cuda", dtype=torch.int32) * 8).view(1, 4, 1))
        .sum(1)
        .to(torch.int32)
    )
    module = AllSparkLinear(
        bits=8,
        group_size=k,
        desc_act=False,
        sym=True,
        in_features=k,
        out_features=n,
        bias=False,
        dtype=dtype,
    ).cuda()
    module.qweight.data.copy_(qweight)
    module.scales.data.copy_(scales.contiguous())
    module.post_init()
    assert module.requested_group_size == k
    assert module.scales.shape == (1, n)
    assert module.scales_packed.shape == (n,)
    x = torch.randn(4, k, dtype=dtype, device="cuda")
    ref64 = x.double() @ _dense_weight(codes, scales, k, dtype).double()
    _assert_rounded_close(module(x), ref64, dtype)


@pytest.mark.parametrize("group_size,k", [(16, 64), (48, 96)])
def test_grouped_rejects_non_tile_aligned_group_size(group_size, k):
    """Kernel metadata advances once per 32-K tile; smaller/misaligned groups
    would silently read the wrong scale row, so the repack entry points reject
    them before launching."""
    n = 128
    codes = torch.zeros(k, n, dtype=torch.uint8, device="cuda")
    scales = torch.ones(k // group_size, n, dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match="multiple of 32"):
        allspark_repack(codes, scales, n, k, group_size=group_size)

    qweight = torch.zeros(k, n // 4, dtype=torch.int32, device="cuda")
    qzeros = torch.zeros(k // group_size, n // 4, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="multiple of 32"):
        allspark_repack_awq(qweight, qzeros, scales, n, k, group_size)


def test_cuda_entry_point_rejects_non_tile_aligned_group_size():
    k, n = 64, 32
    groups = 4
    qweight = torch.zeros((n // 4, k * 4), dtype=torch.uint8, device="cuda")
    scales = torch.zeros((groups, n), dtype=torch.float16, device="cuda")
    scales_out = torch.empty((groups, n), dtype=torch.float16, device="cuda")
    with pytest.raises(RuntimeError, match="multiple of 32"):
        torch.ops.gptqmodel_allspark.rearrange_kn_weight_as_n32k16_order(
            torch.zeros((k, n), dtype=torch.uint8, device="cuda"),
            scales,
            None,
            False,
            qweight,
            scales_out,
            None,
            k,
            n,
            n,
            16,
        )
