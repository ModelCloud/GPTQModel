# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Paro transient-allocation regressions.

import pytest
import torch

from gptqmodel.nn_modules.qlinear.paro import (
    _PARO_AWQ_SPLIT_K,
    ParoLinear,
    _awq_cuda_gemm_forward_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
from gptqmodel.quantization.awq.utils.packing_utils import (
    AWQ_ORDER,
    pack_awq_columns,
    reverse_awq_order,
    unpack_awq,
)
from gptqmodel.utils.paro import build_identity_rotation_buffers


requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA Paro path required",
)


def _packed_buffers(bits, in_features, out_features, group_size, *, seed=0):
    """Independent packed codes, zero points and FP32 scales."""
    torch.manual_seed(seed)
    groups = in_features // group_size
    codes = torch.randint(0, 1 << bits, (in_features, out_features), dtype=torch.int32)
    zeros = torch.randint(0, 1 << bits, (groups, out_features), dtype=torch.int32)
    qweight = pack_awq_columns(codes, bits, order=AWQ_ORDER)
    qzeros = pack_awq_columns(zeros, bits, order=AWQ_ORDER)
    scales = torch.rand(groups, out_features, dtype=torch.float32) * 0.5 + 0.25
    return qweight, qzeros, scales, codes, zeros


def _module(
    cls,
    in_features,
    out_features,
    *,
    group_size=128,
    dtype=torch.float16,
    scale_dtype=torch.float16,
    bias_dtype=None,
    seed=0,
    packed=True,
):
    module = cls(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        krot=8,
    ).to(device="cuda", dtype=dtype)
    if packed:
        qweight, qzeros, scales, _, _ = _packed_buffers(
            4, in_features, out_features, group_size, seed=seed
        )
    else:
        torch.manual_seed(seed)
        qweight = torch.randint(
            -2**31, 2**31 - 1, module.qweight.shape, dtype=torch.int32
        )
        qzeros = torch.randint(
            -2**31, 2**31 - 1, module.qzeros.shape, dtype=torch.int32
        )
        scales = torch.rand(module.scales.shape) * 2 + 0.25
    module.qweight.copy_(qweight.to(device="cuda"))
    module.qzeros.copy_(qzeros.to(device="cuda"))
    module.scales = scales.to(device="cuda", dtype=scale_dtype)
    module.bias.copy_(
        torch.randn(out_features, dtype=bias_dtype or dtype).to(device="cuda")
    )
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=in_features,
        group_size=group_size,
        krot=8,
        dtype=torch.float16,
        device="cuda",
    )
    module.pairs.copy_(pairs)
    module.theta.copy_(theta)
    module.channel_scales.copy_(channel_scales)
    module.post_init()
    module.eval()
    return module


def _peak_delta(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def _oracle_dense_weight(
    qweight, qzeros, scales, bits, group_size, dtype, compute_dtype=None
):
    compute_dtype = dtype if compute_dtype is None else compute_dtype
    iweight, izeros = unpack_awq(qweight, qzeros, bits)
    iweight, izeros = reverse_awq_order(iweight, izeros, bits)
    mask = (1 << bits) - 1
    iweight = torch.bitwise_and(iweight, mask).to(compute_dtype)
    izeros = torch.bitwise_and(izeros, mask).to(compute_dtype)
    group_index = torch.arange(iweight.shape[0], device=iweight.device) // group_size
    scales = scales.to(compute_dtype)[group_index]
    return ((iweight - izeros[group_index]) * scales).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_dequantize_direct_activation_dtype_matches_cast(dtype):
    from gptqmodel.quantization.paro.modules.dequant import paro_dequantize

    qweight, qzeros, scales, codes, zeros = _packed_buffers(4, 128, 128, 128)
    qweight = qweight.cuda()
    qzeros = qzeros.cuda()
    scales = scales.cuda()
    old = paro_dequantize(qweight, scales, qzeros).to(dtype)
    direct = paro_dequantize(qweight, scales, qzeros, dtype=dtype)

    assert direct.dtype is dtype
    assert torch.equal(direct, old)
    oracle = ((codes.cuda().float() - zeros.cuda().float()) * scales.float()).to(dtype)
    assert torch.equal(direct, oracle.cuda())


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_dequantize_empty_column_range_does_not_copy_packed_operands():
    """An empty column request must not stage contiguous copies of packed operands."""
    from gptqmodel.quantization.paro.modules.dequant import paro_dequantize

    in_features, out_features, group_size = 4096, 8192, 128
    groups = in_features // group_size
    # Build non-contiguous packed operands so a stray ``.contiguous()`` copy
    # would allocate a full K x N/8 int32 plane.
    qweight = torch.randint(
        -(2**31), 2**31 - 1, (out_features // 8, in_features), dtype=torch.int32, device="cuda"
    ).t()
    qzeros = torch.randint(
        -(2**31), 2**31 - 1, (out_features // 8, groups), dtype=torch.int32, device="cuda"
    ).t()
    scales = torch.rand((out_features, groups), dtype=torch.float32, device="cuda").t()
    assert not qweight.is_contiguous()
    assert not qzeros.is_contiguous()
    assert not scales.is_contiguous()

    empty = paro_dequantize(qweight, scales, qzeros, col_start=8, col_stop=8)
    assert empty.shape == (in_features, 0)
    peak = _peak_delta(lambda: paro_dequantize(qweight, scales, qzeros, col_start=8, col_stop=8))
    assert peak < 4 * 1024**2, f"empty-range dequantize peak {peak / 1024**2:.1f} MiB exceeded 4 MiB"

    tile = paro_dequantize(qweight, scales, qzeros, col_start=0, col_stop=8)
    oracle = _oracle_dense_weight(
        qweight.contiguous(), qzeros.contiguous(), scales.contiguous(), 4, group_size, torch.float32
    )
    assert torch.equal(tile, oracle[:, :8])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_triton_dense_writes_activation_dtype_without_wide_copy(
    dtype, monkeypatch
):
    pytest.importorskip("triton")
    from gptqmodel.nn_modules.qlinear import paro_triton as paro_triton_module

    module = _module(
        ParoTritonLinear,
        128,
        128,
        group_size=128,
        dtype=dtype,
        scale_dtype=torch.float32,
        seed=7,
    )
    x = torch.randn(4, 128, device="cuda", dtype=dtype)
    seen = []
    original = paro_triton_module.paro_dequantize

    def tracked(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append((kwargs.get("dtype"), result.dtype))
        return result

    monkeypatch.setattr(paro_triton_module, "paro_dequantize", tracked)
    with torch.inference_mode():
        actual = module._forward_triton_dense(x)

    weight = _oracle_dense_weight(
        module.qweight,
        module.qzeros,
        module.scales,
        4,
        128,
        dtype,
        compute_dtype=torch.float32,
    )
    expected = (torch.mm(x, weight, out_dtype=torch.float32) + module.bias.float()).to(dtype)
    assert seen[-1] == (dtype, dtype)
    old_weight = original(module.qweight, module.scales, module.qzeros).to(dtype)
    old_path = (torch.mm(x, old_weight, out_dtype=torch.float32) + module.bias.float()).to(dtype)
    assert torch.equal(actual, expected)
    assert torch.equal(actual, old_path)


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_triton_dense_peak_avoids_full_fp32_weight():
    pytest.importorskip("triton")
    module = _module(
        ParoTritonLinear,
        2048,
        8192,
        group_size=128,
        dtype=torch.float16,
        scale_dtype=torch.float32,
        seed=11,
    )
    x = torch.randn(1, 2048, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        module._forward_triton_dense(x)  # warm the Triton kernel
        peak = _peak_delta(lambda: module._forward_triton_dense(x))
    # The old path materialized the FP32 (64 MiB) weight and then an FP16
    # (32 MiB) copy.  Direct-dtype output stays near one FP16 weight.
    assert peak < 60 * 1024**2, f"dense peak {peak / 1024**2:.1f} MiB exceeded 60 MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_dense_batch_peak_avoids_second_fp32_output():
    module = _module(
        ParoLinear,
        2048,
        8192,
        group_size=128,
        dtype=torch.float16,
        seed=13,
        packed=False,
    )
    x = torch.randn(1024, 2048, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        module._forward_dense_batch(x)  # warm caches
        peak = _peak_delta(lambda: module._forward_dense_batch(x))
    # Old: 32 MiB weight + two 32 MiB FP32 outputs (96 MiB peak).  New: one
    # FP32 output (72 MiB peak).
    assert peak < 84 * 1024**2, f"dense batch peak {peak / 1024**2:.1f} MiB exceeded 84 MiB"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_dense_batch_matches_out_of_place_epilogue(dtype):
    module = _module(
        ParoLinear,
        256,
        512,
        group_size=64,
        dtype=dtype,
        seed=17,
    )
    x = torch.randn(16, 256, device="cuda", dtype=dtype)
    weight = _oracle_dense_weight(
        module.qweight, module.qzeros, module.scales, 4, 64, dtype
    )
    expected = (
        torch.mm(x, weight, out_dtype=torch.float32) + module.bias.float()
    ).to(dtype)
    with torch.inference_mode():
        actual = module._forward_dense_batch(x)
    assert torch.equal(actual, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_native_bias_peak_avoids_second_fp32_output():
    module = _module(
        ParoLinear,
        4096,
        14336,
        group_size=128,
        dtype=torch.float16,
        seed=19,
        packed=False,
    )
    x = torch.randn(1024, 4096, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        module._forward_cuda_awq_kernel(x)  # warm the native kernel
        peak = _peak_delta(lambda: module._forward_cuda_awq_kernel(x))
    # The old path allocated a second 56 MiB FP32 result for the bias add.
    assert peak < 130 * 1024**2, f"native bias peak {peak / 1024**2:.1f} MiB exceeded 130 MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_native_bias_epilogue_matches_out_of_place_add():
    module = _module(
        ParoLinear,
        512,
        1024,
        group_size=128,
        dtype=torch.float16,
        seed=23,
        packed=False,
    )
    x = torch.randn(64, 512, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        scales, _ = module._runtime_dtype_tensors(
            x.device, x.dtype, cache=False
        )
        raw = _awq_cuda_gemm_forward_fp32_reduce(
            x,
            module.qweight,
            scales,
            module.qzeros,
            _PARO_AWQ_SPLIT_K,
            kernel=module.kernel,
        )
        expected = (raw + module.bias.float()).to(dtype=x.dtype)
        actual = module._forward_cuda_awq_kernel(x)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_paro_dense_fallback_epilogue_matches_linear_wide_bias(dtype):
    from gptqmodel.nn_modules.qlinear._numerics import linear_wide_bias

    module = ParoLinear(
        bits=4,
        group_size=16,
        sym=True,
        desc_act=False,
        in_features=64,
        out_features=64,
        bias=True,
        register_buffers=True,
        krot=8,
    ).to(device="cpu", dtype=dtype)
    qweight, qzeros, scales, _, _ = _packed_buffers(4, 64, 64, 16, seed=29)
    module.qweight.copy_(qweight)
    module.qzeros.copy_(qzeros)
    module.scales = scales.to(dtype=dtype)
    module.bias.copy_(torch.randn(64, dtype=dtype))
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=64, group_size=16, krot=8, dtype=torch.float16, device="cpu"
    )
    module.pairs.copy_(pairs)
    module.theta.copy_(theta)
    module.channel_scales.copy_(channel_scales)
    module.post_init()
    module.eval()

    x = torch.randn(7, 64, dtype=dtype)
    with torch.inference_mode():
        weight = module._dequantize_weight_for_inference(x, dtype=torch.float32)
        expected = linear_wide_bias(x, weight.t(), module.bias)
        actual = module._dense_matmul_for_dtype(x, torch.float32)
    assert torch.equal(actual, expected)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_paro_cuda_dequantize_unaligned_scale_tile(scale_dtype, out_dtype):
    from gptqmodel.quantization.paro.modules import dequant

    if dequant.driver is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native Paro dequantization requires SM80+ and NVRTC")
    qweight, qzeros, scales, codes, zeros = _packed_buffers(4, 160, 280, 32)
    # A contiguous view with a misaligned base must not use 16-byte scale loads.
    with torch.cuda.stream(torch.cuda.Stream()):
        offset = torch.empty(scales.numel() + 1, dtype=scale_dtype, device="cuda")
        scales = offset[1:].view_as(scales).copy_(scales)
        result = dequant.paro_dequantize(
            qweight.cuda(), scales, qzeros.cuda(), dtype=out_dtype, col_start=8, col_stop=272,
        )
        delta = codes.cuda() - zeros.cuda().repeat_interleave(32, dim=0)
        expected = delta.float() * scales.float().repeat_interleave(32, dim=0)
        if scale_dtype == torch.float16:
            expected = expected.half()
        assert torch.equal(result, expected[:, 8:272].to(out_dtype))
