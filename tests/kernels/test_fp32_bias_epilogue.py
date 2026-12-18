# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Narrow stored biases must not be copied to FP32 on every forward."""

import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear._numerics import (
    linear_fp32_reduce,
    linear_needs_wide_bias,
    linear_wide_bias,
    matmul_fp32_reduce,
    needs_wide_bias_epilogue,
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


def test_apply_fused_bias_preserves_fp64_bias():
    out = torch.tensor([[1.0]], dtype=torch.float32)
    x = torch.tensor([[1.0]], dtype=torch.float16)
    bias = torch.tensor([-(1.0 + 2.0**-24)], dtype=torch.float64)
    module = types.SimpleNamespace(bias=bias)

    actual = TorchLinear._apply_fused_bias(module, out, x, wide=True)

    assert actual.dtype is torch.float16
    torch.testing.assert_close(
        actual, torch.tensor([[-(2.0**-24)]], dtype=torch.float16), rtol=0, atol=0
    )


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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_linear_wide_bias_does_not_narrow_fp64_bias(dtype):
    x = torch.tensor([[1.0]], dtype=dtype)
    weight = torch.tensor([[1.0]], dtype=dtype)
    bias = torch.tensor([-(1.0 + 2.0**-24)], dtype=torch.float64)
    expected = (x.double() @ weight.double().t() + bias).to(dtype)

    actual = linear_wide_bias(x, weight, bias)

    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fp64_bias_needs_wide_epilogue_for_fp32_activation():
    bias = torch.tensor([-(1.0 + 2.0**-24)], dtype=torch.float64)
    x = torch.ones((1, 1), dtype=torch.float32)

    assert needs_wide_bias_epilogue(bias, torch.float32)
    assert linear_needs_wide_bias(x, bias)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_torch_linear_cpu_preserves_fp64_bias(dtype):
    in_features = out_features = 32
    linear = torch.nn.Linear(in_features, out_features, bias=True)
    linear.weight.data.fill_(1.0)
    linear.bias.data.zero_()
    module = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        format=FORMAT.GPTQ_V2,
    )
    module.pack_block(
        linear,
        torch.ones((out_features, 1)),
        torch.zeros((out_features, 1)),
        torch.zeros(in_features, dtype=torch.int32),
    )
    module = module.eval()
    module._rocm_gemv_enabled = False
    module._rocm_gemm_enabled = False
    bias = torch.full((out_features,), -(1.0 + 2.0**-24), dtype=torch.float64)
    module.register_buffer("bias", bias)
    x = torch.zeros((1, in_features), dtype=dtype)
    x[0, 0] = 1.0
    expected = (
        x.double() @ torch.ones((in_features, out_features), dtype=torch.float64) + bias
    ).to(dtype)

    with torch.inference_mode():
        actual = module(x)

    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "fn",
    [
        lambda x, weight, bias: linear_wide_bias(x, weight, bias),
        lambda x, weight, bias: linear_fp32_reduce(x, weight, bias),
        lambda x, weight, bias: matmul_fp32_reduce(x, weight.t(), bias),
    ],
    ids=["linear_wide_bias", "linear_fp32_reduce", "matmul_fp32_reduce"],
)
def test_fp64_bias_preserves_product_residue(dtype, fn):
    x = torch.tensor([[1.0, 2.0**-12]], dtype=dtype)
    weight = torch.tensor([[1.5, 2.0**-12]], dtype=dtype)
    bias = torch.tensor([-1.5], dtype=torch.float64)
    expected = (x.double() @ weight.double().t() + bias).to(dtype)

    actual = fn(x, weight, bias)

    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x, weight, bias: linear_wide_bias(x, weight, bias),
        lambda x, weight, bias: linear_fp32_reduce(x, weight, bias),
        lambda x, weight, bias: matmul_fp32_reduce(x, weight.t(), bias),
    ],
    ids=["linear_wide_bias", "linear_fp32_reduce", "matmul_fp32_reduce"],
)
def test_fp32_activation_fp64_bias_rounds_once_to_activation_dtype(fn):
    x = torch.tensor([[1.0, 2.0**-12]], dtype=torch.float32)
    weight = torch.tensor([[1.5, 2.0**-12]], dtype=torch.float32)
    bias = torch.tensor([-1.5], dtype=torch.float64)
    expected = (x.double() @ weight.double().t() + bias).to(torch.float32)

    actual = fn(x, weight, bias)

    assert actual.dtype is torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _cuda_dtypes():
    if not torch.cuda.is_available() or IS_ROCM:
        return []
    dtypes = [torch.float16]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)
    return dtypes


def _gpu_dtypes():
    if not torch.cuda.is_available():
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
    if bias_dtype == torch.float64:
        reference = (x.double() @ weight.double() + bias.double()).to(dtype)
    else:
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
    if bias_dtype == torch.float64:
        reference = (x.double() @ weight.double().t() + bias.double()).to(dtype)
    else:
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


@pytest.mark.parametrize("dtype", _gpu_dtypes())
@pytest.mark.parametrize(
    "fn",
    [linear_wide_bias, linear_fp32_reduce],
    ids=["linear_wide_bias", "linear_fp32_reduce"],
)
def test_gpu_linear_fp64_bias_preserves_product_residue(dtype, fn):
    x = torch.tensor([[1.0, 2.0**-12]], device="cuda", dtype=dtype)
    weight = torch.tensor([[1.5, 2.0**-12]], device="cuda", dtype=dtype)
    bias = torch.tensor([-1.5], device="cuda", dtype=torch.float64)
    expected = (x.double() @ weight.double().t() + bias).to(dtype)

    actual = fn(x, weight, bias)

    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", _cuda_dtypes())
@pytest.mark.parametrize("autograd", [False, True])
def test_cuda_matmul_fp32_reduce_fp64_bias_preserves_product_residue(dtype, autograd):
    x_values = torch.tensor([[1.0, 2.0**-12]], device="cuda", dtype=dtype)
    weight_values = torch.tensor([[1.5], [2.0**-12]], device="cuda", dtype=dtype)
    bias_values = torch.tensor([-1.5], device="cuda", dtype=torch.float64)
    expected = (x_values.double() @ weight_values.double() + bias_values).to(dtype)

    if not autograd:
        with torch.inference_mode():
            actual = matmul_fp32_reduce(x_values, weight_values, bias_values)
        assert actual.dtype is dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return

    x = x_values.clone().requires_grad_()
    weight = weight_values.clone().requires_grad_()
    bias = bias_values.clone().requires_grad_()
    actual = matmul_fp32_reduce(x, weight, bias)
    actual.float().sum().backward()

    ref_x = x_values.clone().requires_grad_()
    ref_weight = weight_values.clone().requires_grad_()
    ref_bias = bias_values.clone().requires_grad_()
    expected_tensor = (ref_x.double() @ ref_weight.double() + ref_bias).to(dtype)
    expected_tensor.float().sum().backward()

    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)
    torch.testing.assert_close(weight.grad, ref_weight.grad, rtol=0, atol=0)
    torch.testing.assert_close(bias.grad, ref_bias.grad, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", _cuda_dtypes())
@pytest.mark.parametrize("autograd", [False, True])
def test_cuda_matmul_fp32_reduce_fp64_broadcast_bias(dtype, autograd):
    x_values = torch.ones((2, 3, 32), device="cuda", dtype=dtype)
    weight_values = torch.ones((32, 48), device="cuda", dtype=dtype)
    bias_values = torch.full(
        (2, 1, 48), -(32.0 + 2.0**-24), device="cuda", dtype=torch.float64
    )
    expected = (x_values.double() @ weight_values.double() + bias_values).to(dtype)

    if not autograd:
        with torch.inference_mode():
            actual = matmul_fp32_reduce(x_values, weight_values, bias_values)
        assert actual.dtype is dtype
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return

    x = x_values.clone().requires_grad_()
    weight = weight_values.clone().requires_grad_()
    bias = bias_values.clone().requires_grad_()
    actual = matmul_fp32_reduce(x, weight, bias)
    actual.float().sum().backward()

    ref_x = x_values.clone().requires_grad_()
    ref_weight = weight_values.clone().requires_grad_()
    ref_bias = bias_values.clone().requires_grad_()
    expected_tensor = (ref_x.double() @ ref_weight.double() + ref_bias).to(dtype)
    expected_tensor.float().sum().backward()

    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)
    torch.testing.assert_close(weight.grad, ref_weight.grad, rtol=0, atol=0)
    torch.testing.assert_close(bias.grad, ref_bias.grad, rtol=0, atol=0)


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
