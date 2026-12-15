# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Narrow stored biases must not be copied to FP32 on every forward."""

import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear._numerics import (
    linear_fp32_reduce,
    linear_wide_bias,
    matmul_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.exllamav2 import ScratchSpace
from gptqmodel.utils.rocm import IS_ROCM


_CONVERSION_PACKETS = {torch.ops.aten._to_copy, torch.ops.aten.to}


class _ConversionCounter(TorchDispatchMode):
    """Count tensor copies caused by dtype/device conversions."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if getattr(func, "overloadpacket", None) in _CONVERSION_PACKETS:
            source = args[0]
            if (
                isinstance(source, torch.Tensor)
                and isinstance(result, torch.Tensor)
                and result is not source
                and result.data_ptr() != source.data_ptr()
            ):
                self.count += 1
        return result


def _measure_conversions(fn):
    """Run one warmup and return ``(result, conversion_count)`` for the next call."""

    with torch.inference_mode():
        fn()
        with _ConversionCounter() as counter:
            result = fn()
    return result, counter.count


def test_apply_fused_bias_avoids_fp32_bias_copy():
    out = torch.randn(4, 128, dtype=torch.float32)
    x = torch.randn(4, 512, dtype=torch.float16)
    bias16 = torch.randn(128, dtype=torch.float16)
    bias32 = bias16.float()
    module = types.SimpleNamespace(bias=bias16)

    narrow, narrow_copies = _measure_conversions(
        lambda: TorchLinear._apply_fused_bias(module, out, x, wide=True)
    )
    module.bias = bias32
    wide, wide_copies = _measure_conversions(
        lambda: TorchLinear._apply_fused_bias(module, out, x, wide=True)
    )

    assert narrow.dtype is torch.float16
    assert torch.equal(narrow, wide)
    assert narrow_copies == wide_copies


def test_linear_wide_bias_avoids_fp32_bias_copy():
    x = torch.randn(4, 512, dtype=torch.float16)
    weight = torch.randn(128, 512, dtype=torch.float32)
    bias16 = torch.randn(128, dtype=torch.float16)
    bias32 = bias16.float()

    narrow, narrow_copies = _measure_conversions(
        lambda: linear_wide_bias(x, weight, bias16)
    )
    wide, wide_copies = _measure_conversions(
        lambda: linear_wide_bias(x, weight, bias32)
    )

    assert narrow.dtype is torch.float16
    assert torch.equal(narrow, wide)
    assert narrow_copies == wide_copies


def _cuda_dtypes():
    if not torch.cuda.is_available() or IS_ROCM:
        return []
    dtypes = [torch.float16]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)
    return dtypes


@pytest.mark.parametrize("dtype", _cuda_dtypes())
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_matmul_fp32_reduce_avoids_fp32_bias_copy(dtype, bias_dtype):
    x = torch.randn(8, 256, device="cuda", dtype=dtype)
    weight = torch.randn(256, 128, device="cuda", dtype=dtype)
    bias = torch.randn(128, device="cuda", dtype=bias_dtype)
    reference = matmul_fp32_reduce(x, weight, bias.float())

    actual, copies = _measure_conversions(
        lambda: matmul_fp32_reduce(x, weight, bias)
    )
    assert actual.dtype is dtype
    assert torch.equal(actual, reference)

    # addmm keeps a bias whose dtype matches the activation or the FP32
    # output; a cross-width FP16/BF16 bias still needs its explicit cast.
    if bias_dtype in (dtype, torch.float32):
        fp32_bias = bias.float()
        _, fp32_copies = _measure_conversions(
            lambda: matmul_fp32_reduce(x, weight, fp32_bias)
        )
        assert copies == fp32_copies


@pytest.mark.parametrize("dtype", _cuda_dtypes())
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_linear_fp32_reduce_avoids_fp32_bias_copy(dtype, bias_dtype):
    x = torch.randn(8, 256, device="cuda", dtype=dtype)
    weight = torch.randn(128, 256, device="cuda", dtype=dtype)
    bias = torch.randn(128, device="cuda", dtype=bias_dtype)
    reference = linear_fp32_reduce(x, weight, bias.float())

    actual, copies = _measure_conversions(
        lambda: linear_fp32_reduce(x, weight, bias)
    )
    assert actual.dtype is dtype
    assert torch.equal(actual, reference)

    if bias_dtype in (torch.float16, torch.bfloat16, torch.float32):
        fp32_bias = bias.float()
        _, fp32_copies = _measure_conversions(
            lambda: linear_fp32_reduce(x, weight, fp32_bias)
        )
        assert copies == fp32_copies


def _fused_gptq_layer():
    k = n = 256
    group = 128
    layer = (
        TorchLinear(
            bits=4,
            group_size=group,
            sym=True,
            desc_act=False,
            in_features=k,
            out_features=n,
            bias=True,
            format=FORMAT.GPTQ_V2,
            register_buffers=True,
        )
        .to(device="cuda", dtype=torch.float16)
        .eval()
    )
    device = layer.scales.device
    codes = torch.randint(0, 16, (k, n), dtype=torch.int32, device=device)
    shifts = torch.arange(8, device=device, dtype=torch.int32) * 4
    layer.qweight.copy_(
        (codes.reshape(k // 8, 8, n) << shifts[:, None]).sum(dim=1).to(torch.int32)
    )
    layer.qzeros.fill_(-2004318072)
    layer.scales.copy_(
        (torch.rand(k // group, n, device=device) * 0.02 + 0.001).to(torch.float16)
    )
    layer.g_idx.copy_(torch.arange(k, device=device, dtype=torch.int32) // group)
    layer.bias.copy_(torch.randn(n, device=device, dtype=torch.float16) * 0.1)
    layer.qzero_format(format=2)
    layer.post_init()
    return layer


def test_torch_linear_fused_bias_avoids_fp32_copy():
    if not torch.cuda.is_available() or IS_ROCM:
        pytest.skip("fused CUDA GPTQ path required")
    layer = _fused_gptq_layer()
    x = torch.randn(1, 256, device="cuda", dtype=torch.float16)
    if not layer._can_use_rocm_gemv(x):
        pytest.skip("fused GPTQ GEMV not selected on this device")

    bias16 = layer.bias.detach().clone()
    bias32 = bias16.float()

    layer.bias = bias16
    out16, copies16 = _measure_conversions(lambda: layer(x))
    layer.bias = bias32
    out32, copies32 = _measure_conversions(lambda: layer(x))

    assert out16.dtype is torch.float16
    assert torch.equal(out16, out32)
    assert copies16 == copies32


def _awq_exllamav2_layer():
    k, n, group = 256, 128, 128
    layer = (
        AwqExllamaV2Linear(
            bits=4,
            group_size=group,
            desc_act=False,
            sym=False,
            in_features=k,
            out_features=n,
            bias=True,
            register_buffers=True,
        )
        .cuda()
        .eval()
    )
    device = layer.scales.device
    zeros = torch.full((k // group, n), 8, device=device, dtype=torch.int32)
    codes = torch.randint(0, 16, (k, n), device=device, dtype=torch.int32)
    qweight, qzeros = pack_awq(codes, zeros, 4)
    with torch.no_grad():
        layer.qweight.copy_(qweight)
        layer.qzeros.copy_(qzeros)
        layer.scales.copy_(
            (torch.rand(k // group, n, device=device) * 0.02 + 0.001).to(torch.float16)
        )
        layer.bias.copy_(torch.randn(n, device=device, dtype=torch.float16) * 0.1)
    layer.post_init(ScratchSpace(layer.scratch_space_fixed(), device))
    return layer


def test_awq_exllamav2_bias_avoids_fp32_copy():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("ExLlamaV2 AWQ requires NVIDIA CUDA")
    layer = _awq_exllamav2_layer()
    x = torch.randn(1, 256, device="cuda", dtype=torch.float16)

    bias16 = layer.bias.detach().clone()
    bias32 = bias16.float()

    layer.bias = bias16
    out16, copies16 = _measure_conversions(lambda: layer(x))
    layer.bias = bias32
    out32, copies32 = _measure_conversions(lambda: layer(x))

    assert out16.dtype is torch.float16
    assert torch.equal(out16, out32)
    assert copies16 == copies32
