# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded scratch for the native AWQ GEMV/GEMV_FAST fused bias epilogue.

The native AWQ GEMV and GEMV_FAST kernels accumulate in FP32.  A biased layer
used to ask the kernel for an FP32 output plane, add the stored bias on the
host and allocate a second activation-dtype plane for the cast.  The kernels
now accept a contiguous 1-D FP16/FP32 bias that joins the complete FP32
reduction before the single output rounding, so only the visible output plane
is materialized.  These tests pin the bounded peaks and compare the fused
epilogue bitwise with the host path and against an independent FP64 oracle.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import (
    AwqGEMVFastLinear,
    pack_intweight,
)
from gptqmodel.quantization.awq.utils.packing_utils import AWQ_ORDER, pack_awq_columns
from gptqmodel.utils.awq import (
    awq_fast_gemm_forward_prefill,
    awq_fast_gemv_forward_decode,
    awq_gemm_forward_fp32_reduce,
    awq_gemmv2_forward,
    awq_gemv_forward,
    awq_runtime_available,
)
from gptqmodel.utils.gemv import calculate_zeros_width


MIB = 1024 * 1024
GROUP_SIZE = 128
REL_TOL = 2e-3

CUDA_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="AWQ native kernels require CUDA"
)


def _require_runtime():
    if not awq_runtime_available():
        pytest.skip("AWQ CUDA JIT extension entrypoint unavailable")


def _peak_mib(fn, *, warmups=3):
    with torch.inference_mode():
        for _ in range(warmups):
            fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    return peak, out


def _rel_error(actual, oracle):
    actual64 = actual.detach().float().cpu().double()
    numerator = (actual64 - oracle).norm()
    denominator = oracle.norm()
    if denominator == 0:
        return numerator.item()
    return (numerator / denominator).item()


def _gemv_fast_buffers(in_features: int, out_features: int, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    codes = torch.randint(
        0, 16, (out_features, in_features), generator=generator, dtype=torch.int32
    )
    scales = (
        torch.rand(groups, out_features, generator=generator, dtype=torch.float32)
        * 0.5
        + 0.75
    ).half()
    zeros = torch.randint(
        0, 16, (groups, out_features), generator=generator, dtype=torch.int32
    )
    offsets = (-scales.float() * zeros.float()).half()
    qscales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qscales[:, :groups] = scales.T
    qzeros = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qzeros[:, :groups] = offsets.T
    qweight = pack_intweight(codes.contiguous(), interleave=4, kstride=64)
    return codes, scales, offsets, qweight, qscales.T.contiguous(), qzeros.T.contiguous()


def _gemv_buffers(in_features: int, out_features: int, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    codes = torch.randint(
        0, 16, (out_features, in_features), generator=generator, dtype=torch.int32
    )
    scales = (
        torch.rand(out_features, groups, generator=generator, dtype=torch.float32)
        * 0.5
        + 0.75
    ).half()
    zeros = torch.randint(
        0, 16, (out_features, groups), generator=generator, dtype=torch.int32
    )
    qweight = pack_awq_columns(codes, 4)
    qscales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qscales[:, :groups] = scales
    padded_zeros = torch.zeros((out_features, zeros_width * 8), dtype=torch.int32)
    padded_zeros[:, :groups] = zeros
    qzeros = pack_awq_columns(padded_zeros, 4)
    return codes, scales, zeros, qweight, qscales, qzeros


def _gemv_fast_oracle(x, codes, scales, offsets, bias):
    group_index = torch.arange(codes.shape[1]) // GROUP_SIZE
    weight = codes.double() * scales.double()[group_index].T + offsets.double()[group_index].T
    result = x.detach().float().cpu().double() @ weight.T
    return result + bias.detach().cpu().double()


def _gemm_buffers(in_features: int, out_features: int, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // GROUP_SIZE
    codes = torch.randint(
        0, 16, (in_features, out_features), generator=generator, dtype=torch.int32
    )
    zeros = torch.randint(
        0, 16, (groups, out_features), generator=generator, dtype=torch.int32
    )
    scales = (
        torch.rand(groups, out_features, generator=generator, dtype=torch.float32)
        * 0.5
        + 0.75
    ).half()
    return codes, zeros, scales


def _gemv_oracle(x, codes, scales, zeros, bias):
    group_index = torch.arange(codes.shape[1]) // GROUP_SIZE
    scale = scales.double()[:, group_index]
    weight = codes.double() * scale - zeros.double()[:, group_index] * scale
    result = x.detach().float().cpu().double() @ weight.T
    return result + bias.detach().cpu().double()


def _gemv_fast_module(in_features, out_features, bias_dtype, seed=0):
    codes, scales, offsets, qweight, qscales, qzeros = _gemv_fast_buffers(
        in_features, out_features, seed
    )
    module = AwqGEMVFastLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int16,
        register_buffers=True,
    ).cuda().eval()
    module.qweight.copy_(qweight)
    module.scales.copy_(qscales)
    module.qzeros.copy_(qzeros)
    generator = torch.Generator(device="cuda").manual_seed(seed + 7)
    module.bias = torch.randn(
        out_features, generator=generator, device="cuda", dtype=bias_dtype
    )
    return module, codes, scales, offsets


def _gemv_module(in_features, out_features, bias_dtype, seed=0):
    codes, scales, zeros, qweight, qscales, qzeros = _gemv_buffers(
        in_features, out_features, seed
    )
    module = AwqGEMVLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
    ).cuda().eval()
    module.qweight.copy_(qweight)
    module.scales.copy_(qscales)
    module.qzeros.copy_(qzeros)
    generator = torch.Generator(device="cuda").manual_seed(seed + 11)
    module.bias = torch.randn(
        out_features, generator=generator, device="cuda", dtype=bias_dtype
    )
    return module, codes, scales, zeros


def _gemm_module(in_features, out_features, bias_dtype, seed=0):
    codes, zeros, scales = _gemm_buffers(in_features, out_features, seed)
    qweight = pack_awq_columns(codes, 4, order=AWQ_ORDER)
    qzeros = pack_awq_columns(zeros, 4, order=AWQ_ORDER)
    module = AwqGEMMLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
    ).cuda().eval()
    module.qweight.copy_(qweight)
    module.qzeros.copy_(qzeros)
    module.scales.copy_(scales)
    generator = torch.Generator(device="cuda").manual_seed(seed + 13)
    module.bias = torch.randn(
        out_features, generator=generator, device="cuda", dtype=bias_dtype
    )
    return module, codes, zeros, scales


@CUDA_REQUIRED
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("rows", "limit_mib"),
    [
        # Base peaks: 32.25 MiB at 512 rows and 129.00 MiB at 2048 rows.
        (512, 16.0),
        (2048, 64.0),
    ],
)
def test_gemv_fast_prefill_bias_peak_is_bounded(rows, limit_mib, bias_dtype):
    _require_runtime()
    in_features, out_features = 4096, 11008
    module, codes, scales, offsets = _gemv_fast_module(
        in_features, out_features, bias_dtype, seed=rows
    )
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)

    peak, out = _peak_mib(lambda: module(x))
    assert peak <= limit_mib, (
        f"fused GEMV_FAST prefill peaked at {peak:.2f} MiB; budget is {limit_mib:.0f} MiB"
    )
    assert out.shape == (rows, out_features) and out.dtype == torch.float16
    assert torch.isfinite(out).all()

    oracle = _gemv_fast_oracle(x, codes, scales, offsets, module.bias)
    assert _rel_error(out, oracle) <= REL_TOL


@CUDA_REQUIRED
@pytest.mark.parametrize("rows", [4, 64, 512])
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
def test_gemv_fast_fused_bias_is_bitwise_equal_to_host_epilogue(rows, bias_dtype):
    _require_runtime()
    in_features, out_features = 4096, 11008
    module, _codes, _scales, _offsets = _gemv_fast_module(
        in_features, out_features, bias_dtype, seed=rows + 3
    )
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        fused = module(x)
        # The legacy epilogue: FP32 kernel output, host FP32 bias add, then cast.
        host = awq_fast_gemm_forward_prefill(
            x, module.qweight, module.scales, module.qzeros, fp32_output=True
        )
        host.add_(module.bias)
        host = host.to(torch.float16)

    assert torch.equal(fused, host)


@CUDA_REQUIRED
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
def test_gemv_fast_decode_bias_peak_is_bounded(bias_dtype):
    _require_runtime()
    in_features, out_features = 4096, 11008
    module, _codes, _scales, _offsets = _gemv_fast_module(
        in_features, out_features, bias_dtype, seed=17
    )
    batch = 4
    x = torch.randn(batch, 1, in_features, device="cuda", dtype=torch.float16)

    # Base peak: the FP32 output plane plus the FP16 cast plane (~0.25 MiB).
    peak, out = _peak_mib(lambda: module(x))
    assert peak <= 0.12, f"fused GEMV_FAST decode peaked at {peak:.3f} MiB"
    assert out.shape == (batch, 1, out_features) and out.dtype == torch.float16

    with torch.inference_mode():
        host = awq_fast_gemv_forward_decode(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            batch,
            out_features,
            in_features,
            GROUP_SIZE,
            fp32_output=True,
        )
        host.add_(module.bias)
        host = host.to(torch.float16)
    assert torch.equal(out, host)


@CUDA_REQUIRED
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("rows", "limit_mib"),
    [
        # Base peaks: 64.50 MiB at 512 rows and 129.00 MiB at 2048 rows.
        (512, 58.0),
        (2048, 100.0),
    ],
)
def test_gemv_bias_peak_is_bounded(rows, limit_mib, bias_dtype):
    _require_runtime()
    in_features, out_features = 4096, 11008
    module, codes, scales, zeros = _gemv_module(
        in_features, out_features, bias_dtype, seed=rows
    )
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)

    peak, out = _peak_mib(lambda: module(x))
    assert peak <= limit_mib, (
        f"fused GEMV peaked at {peak:.2f} MiB; budget is {limit_mib:.0f} MiB"
    )
    assert out.shape == (rows, out_features) and out.dtype == torch.float16
    assert torch.isfinite(out).all()

    oracle = _gemv_oracle(x, codes, scales, zeros, module.bias)
    assert _rel_error(out, oracle) <= REL_TOL


@CUDA_REQUIRED
@pytest.mark.parametrize(
    ("rows", "use_gemmv2"), [(4, False), (512, True)]
)
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
def test_gemv_fused_bias_is_bitwise_equal_to_host_epilogue(
    rows, use_gemmv2, bias_dtype
):
    _require_runtime()
    in_features, out_features = 4096, 11008
    module, _codes, _scales, _zeros = _gemv_module(
        in_features, out_features, bias_dtype, seed=rows + 5
    )
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        fused = module(x)
        if use_gemmv2:
            host = awq_gemmv2_forward(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.group_size,
                module.split_k_iters,
                fp32_output=True,
            )
        else:
            host = awq_gemv_forward(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.group_size,
                fp32_output=True,
            )
        host.add_(module.bias)
        host = host.to(torch.float16)

    assert torch.equal(fused, host)


@CUDA_REQUIRED
@pytest.mark.parametrize("batch", [1, 4, 7])
def test_gemv_decode_bias_peak_is_bounded(batch):
    _require_runtime()
    in_features, out_features = 4096, 11008
    module, _codes, _scales, _zeros = _gemv_module(
        in_features, out_features, torch.float16, seed=batch
    )
    x = torch.randn(batch, in_features, device="cuda", dtype=torch.float16)

    peak, out = _peak_mib(lambda: module(x))
    assert peak <= 0.20, f"fused GEMV decode peaked at {peak:.3f} MiB"
    assert out.shape == (batch, out_features)

    with torch.inference_mode():
        host = awq_gemv_forward(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.group_size,
            fp32_output=True,
        )
        host.add_(module.bias)
        host = host.to(torch.float16)
    assert torch.equal(out, host)


@CUDA_REQUIRED
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32, torch.float64])
def test_gemm_native_splitk_inplace_bias_matches_out_of_place_epilogue(bias_dtype):
    _require_runtime()
    in_features, out_features, rows = 4096, 11008, 512
    module, codes, zeros, scales = _gemm_module(
        in_features, out_features, bias_dtype, seed=31
    )
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        fused = module(x)
        # The pre-change host epilogue kept the out-of-place sum plane.
        host = awq_gemm_forward_fp32_reduce(
            x, module.qweight, module.scales, module.qzeros, 8, True, True
        )
        host = (host + module.bias).to(torch.float16)

    assert torch.equal(fused, host)

    codes64 = codes.double()
    zeros64 = zeros.double()
    group_index = torch.arange(in_features) // GROUP_SIZE
    weight = (codes64 - zeros64[group_index]) * scales.double()[group_index]
    oracle = x.detach().float().cpu().double() @ weight + module.bias.detach().cpu().double()
    assert _rel_error(fused, oracle) <= REL_TOL


@CUDA_REQUIRED
@pytest.mark.parametrize("kernel", ["gemv", "gemv_fast"])
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32])
def test_fused_bias_epilogue_is_cuda_graph_capturable(kernel, bias_dtype):
    _require_runtime()
    in_features, out_features = 1024, 1024
    if kernel == "gemv_fast":
        module, _codes, _scales, _offsets = _gemv_fast_module(
            in_features, out_features, bias_dtype, seed=29
        )
    else:
        module, _codes, _scales, _zeros = _gemv_module(
            in_features, out_features, bias_dtype, seed=29
        )
    x = torch.randn(2, in_features, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        module(x)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    static_x = x.clone()
    with torch.cuda.graph(graph):
        static_out = module(static_x)
    new_x = torch.randn_like(x)
    static_x.copy_(new_x)
    graph.replay()
    with torch.inference_mode():
        eager = module(new_x)
    torch.cuda.synchronize()
    assert torch.equal(static_out, eager)
