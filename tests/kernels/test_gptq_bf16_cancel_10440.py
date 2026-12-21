# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Finite BF16 dot products that overflow FP32 before cancelling to 1 (#10440).

The row has ``2**126`` at one input channel, ``-2**126`` at another, and
``0.25`` at a third.  With decoded weights of 4 the exact result is
``4 * (2**126 - 2**126 + 0.25) = 1``.  An FP32 reduction overflows on the two
large products (``4 * 2**126 = 2**128``) and returns ``inf``/``NaN`` instead.
"""

import sys

import pytest
import torch


pytest.importorskip("triton")

import gptqmodel.nn_modules.triton_utils.gptq_gemm as gptq_gemm_module  # noqa: E402
from gptqmodel.nn_modules.qlinear import _numeric_triton as numeric_triton  # noqa: E402
from gptqmodel.nn_modules.qlinear import _numeric_triton_fallback as numeric_fallback  # noqa: E402
from gptqmodel.nn_modules.qlinear._numerics import (  # noqa: E402
    linear_fp32_reduce,
    linear_wide_bias,
    matmul_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.torch import TorchLinear  # noqa: E402
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear  # noqa: E402
from gptqmodel.nn_modules.triton_utils.gptq_gemm import gptq_gemm  # noqa: E402
from gptqmodel.nn_modules.triton_utils.gptq_gemv import gptq_gemv  # noqa: E402
from gptqmodel.quantization import FORMAT  # noqa: E402
from gptqmodel.utils.rocm import IS_ROCM  # noqa: E402


N = 1024
GROUP = 128
requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)
requires_cuda_wide_reduce = pytest.mark.skipif(
    not torch.cuda.is_available() or IS_ROCM,
    reason="CUDA wide FP32 reduction required",
)


def _row(rows, positions=(0, 1, 511), dtype=torch.bfloat16, residual=0.25):
    x = torch.zeros((rows, N), dtype=dtype, device="cuda")
    x[:, positions[0]] = 2.0**126
    x[:, positions[1]] = -(2.0**126)
    x[:, positions[2]] = residual
    return x


def _source(out_features, mixed=False, bias=False, weight_value=4.0):
    linear = torch.nn.Linear(N, out_features, bias=bias)
    with torch.no_grad():
        if mixed:
            linear.weight[: out_features // 2].fill_(4.0)
            linear.weight[out_features // 2 :].fill_(1.0)
        else:
            linear.weight.fill_(weight_value)
        if bias:
            linear.bias.zero_()
    return linear


def _g_idx(desc_act):
    g_idx = torch.arange(N, dtype=torch.int32) // GROUP
    if desc_act:
        order = torch.randperm(N, generator=torch.Generator().manual_seed(10440))
        g_idx = g_idx[order].contiguous()
    return g_idx


def _gptq_module(
    *,
    bits=4,
    scale=1.0,
    zero=8.0,
    desc_act=False,
    mixed=False,
    bias=None,
    weight_value=4.0,
    out_features=N,
    g_idx_transform=None,
):
    module = TorchLinear(
        bits=bits,
        group_size=GROUP,
        sym=True,
        desc_act=desc_act,
        in_features=N,
        out_features=out_features,
        bias=bias is not None,
        pack_dtype=torch.int32,
        compile=False,
        format=FORMAT.GPTQ_V2,
    )
    linear = _source(
        out_features,
        mixed=mixed,
        bias=bias is not None,
        weight_value=weight_value,
    )
    if bias is not None:
        with torch.no_grad():
            linear.bias.fill_(bias)
    scales = torch.full(
        (out_features, N // GROUP), scale, dtype=torch.float16
    )
    zeros = torch.full_like(scales, zero).float()
    module.pack(linear, scales, zeros, _g_idx(desc_act))
    module.cuda().eval()
    if g_idx_transform is not None:
        module.g_idx = g_idx_transform(module.g_idx)
    module.post_init()
    return module, linear.weight.detach()


def _awq_module(*, mixed=False, out_features=N):
    module = AwqTorchLinear(
        bits=4,
        group_size=GROUP,
        sym=True,
        desc_act=False,
        in_features=N,
        out_features=out_features,
        bias=False,
        pack_dtype=torch.int32,
        compile=False,
    )
    linear = _source(out_features, mixed=mixed)
    scales = torch.full(
        (out_features, N // GROUP), 1.0, dtype=torch.float16
    )
    zeros = torch.full_like(scales, 8.0).float()
    module.pack(linear, scales, zeros)
    module.cuda().eval()
    module.post_init()
    return module, linear.weight.detach()


def _expected_columns(source_weight, rows, dtype=torch.bfloat16):
    """Exact dot for the fixture row: ``weight * (2**126 - 2**126 + 0.25)``.

    The huge products cancel exactly in real arithmetic, leaving
    ``weight / 4``.  Deriving the answer analytically avoids depending on the
    summation order of a floating-point matmul oracle.
    """

    column = source_weight[:, 0].to(device="cuda", dtype=torch.float64) * 0.25
    return column.to(dtype).unsqueeze(0).expand(rows, -1).contiguous()


def _expected_uniform(rows, value, dtype=torch.bfloat16):
    return torch.full((rows, N), value, device="cuda", dtype=dtype)


def _strided_g_idx(g_idx, stride=2, offset=0):
    storage = g_idx.repeat_interleave(stride)
    return storage[offset:offset + g_idx.numel() * stride:stride]


def _strided_cancel_module(stride=2, offset=0):
    """Module with per-group scales and a non-contiguous ``g_idx`` view."""

    module = TorchLinear(
        bits=4,
        group_size=GROUP,
        sym=True,
        desc_act=True,
        in_features=N,
        out_features=N,
        bias=False,
        pack_dtype=torch.int32,
        compile=False,
        format=FORMAT.GPTQ_V2,
    )
    column = (torch.arange(N, dtype=torch.float32) % 8 + 1).unsqueeze(1)
    group = torch.arange(1, 9, dtype=torch.float32).unsqueeze(0)
    scales = ((column * group) / 64).to(torch.float16).contiguous()
    groups = torch.arange(N, dtype=torch.int32) // GROUP
    linear = torch.nn.Linear(N, N, bias=False)
    with torch.no_grad():
        linear.weight.copy_((4.0 * scales[:, groups.long()]).float())
    module.pack(linear, scales, torch.full_like(scales, 8.0), groups)
    module.cuda().eval()
    module.g_idx = _strided_g_idx(module.g_idx, stride, offset)
    module.post_init()
    return module, scales[:, 3].to(device="cuda", dtype=torch.bfloat16)


# --------------------------------------------------------------------------- #
# Fused GPTQ GEMV (M=1)
# --------------------------------------------------------------------------- #


@requires_gpu
@pytest.mark.parametrize(
    "positions",
    [(0, 1, 511), (0, 512, 511)],
    ids=["same-mma-chunk", "across-mma-chunks"],
)
@pytest.mark.parametrize("desc_act", [False, True])
@pytest.mark.parametrize("out_dtype", [None, torch.float32], ids=["visible", "fp32"])
def test_gptq_fused_gemv_repairs_cancelled_bf16_row(
    positions, desc_act, out_dtype
):
    module, source_weight = _gptq_module(desc_act=desc_act)
    x = _row(1, positions)
    if not module._can_use_rocm_gemv(x):
        pytest.skip("fused GPTQ GEMV is not enabled for this device")
    with torch.inference_mode():
        visible = module(x)
        raw = gptq_gemv(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=out_dtype,
            bits=4,
        )
    expected_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    expected_visible = _expected_columns(source_weight, 1)
    expected_raw = _expected_columns(source_weight, 1, expected_dtype)
    assert visible.dtype == torch.bfloat16
    assert raw.dtype == expected_dtype
    assert torch.isfinite(visible).all()
    assert torch.isfinite(raw).all()
    torch.testing.assert_close(visible, expected_visible, rtol=0, atol=0)
    torch.testing.assert_close(raw, expected_raw, rtol=0, atol=0)


@requires_gpu
def test_gptq_fused_gemv_keeps_finite_columns_bitwise():
    module, source_weight = _gptq_module(mixed=True)
    x = _row(1)
    if not module._can_use_rocm_gemv(x):
        pytest.skip("fused GPTQ GEMV is not enabled for this device")
    with torch.inference_mode():
        out = module(x)
    expected = _expected_columns(source_weight, 1)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_gpu
@pytest.mark.parametrize("out_dtype", [None, torch.float32], ids=["visible", "fp32"])
def test_gptq_fused_gemv_input_scale_retry_keeps_folded_fp32_weight(out_dtype):
    module, source_weight = _gptq_module()
    input_scale = torch.full((N,), 1.00325, device="cuda", dtype=torch.float32)
    x = _row(1, residual=0.3)
    if not module._can_use_rocm_gemv(x):
        pytest.skip("fused GPTQ GEMV is not enabled for this device")
    with torch.inference_mode():
        raw = gptq_gemv(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=out_dtype,
            bits=4,
            input_scale=input_scale,
        )
    expected_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    folded = source_weight[:, 0].to(device="cuda", dtype=torch.float32) * input_scale[0]
    residual = x[0, 511].to(torch.float64)
    expected = (
        (folded.to(torch.float64) * residual)
        .to(expected_dtype)
        .unsqueeze(0)
        .expand(1, N)
        .contiguous()
    )
    assert raw.dtype == expected_dtype
    assert torch.isfinite(raw).all()
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# Fused GPTQ small-M GEMM
# --------------------------------------------------------------------------- #


@requires_gpu
@pytest.mark.parametrize("rows", [4, 16])
@pytest.mark.parametrize(
    "positions",
    [(0, 1, 511), (0, 512, 511)],
    ids=["same-mma-chunk", "across-mma-chunks"],
)
@pytest.mark.parametrize("desc_act", [False, True])
@pytest.mark.parametrize("split_k", [1, 2])
def test_gptq_fused_gemm_repairs_cancelled_bf16_row(
    rows, positions, desc_act, split_k
):
    module, source_weight = _gptq_module(desc_act=desc_act)
    x = _row(rows, positions)
    with torch.inference_mode():
        raw = gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            bits=4,
            uniform_group=module._gptq_gemm_uniform_group_for_current_g_idx(),
            split_k=split_k,
        )
    expected = _expected_columns(source_weight, rows)
    assert raw.dtype == torch.bfloat16
    assert torch.isfinite(raw).all()
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


@requires_gpu
@pytest.mark.parametrize("split_k", [1, 2])
def test_gptq_fused_gemm_input_scale_retry_matches_narrowed_weight(split_k):
    module, source_weight = _gptq_module()
    input_scale = torch.full((N,), 1.00325, device="cuda", dtype=torch.float32)
    x = _row(4, residual=0.3)
    with torch.inference_mode():
        raw = gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            bits=4,
            uniform_group=module._gptq_gemm_uniform_group_for_current_g_idx(),
            split_k=split_k,
            input_scale=input_scale,
        )
    folded = (
        source_weight[:, 0].to(device="cuda", dtype=torch.float32)
        * input_scale[0]
    ).to(torch.bfloat16)
    residual = x[0, 511].to(torch.float64)
    expected = (
        (folded.to(torch.float64) * residual)
        .to(torch.bfloat16)
        .unsqueeze(0)
        .expand(4, N)
        .contiguous()
    )
    assert raw.dtype == torch.bfloat16
    assert torch.isfinite(raw).all()
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


@requires_gpu
@pytest.mark.parametrize("rows", [1, 4])
def test_gptq_fused_repair_handles_out_feature_tail(rows):
    module, source_weight = _gptq_module(out_features=1056)
    x = _row(rows, (0, 512, 511))
    with torch.inference_mode():
        if rows == 1:
            raw = gptq_gemv(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                bits=4,
            )
        else:
            raw = gptq_gemm(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                bits=4,
                uniform_group=module._gptq_gemm_uniform_group_for_current_g_idx(),
                split_k=2,
            )
    expected = _expected_columns(source_weight, rows)
    assert raw.dtype == torch.bfloat16
    assert torch.isfinite(raw).all()
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


@requires_gpu
@pytest.mark.parametrize(
    "positions",
    [(0, 1, 511), (0, 512, 511)],
    ids=["same-mma-chunk", "across-mma-chunks"],
)
def test_gptq_module_uses_fused_gemm_when_enabled(positions):
    module, source_weight = _gptq_module()
    x = _row(4, positions)
    if not module._can_use_rocm_gemm(x):
        pytest.skip("fused GPTQ GEMM is not enabled for this device")
    with torch.inference_mode():
        out = module(x)
    expected = _expected_columns(source_weight, 4)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_gpu
@pytest.mark.parametrize("rows", [1, 4])
def test_gptq_fused_bias_repairs_cancelled_bf16_row(rows):
    module, _ = _gptq_module(bias=-torch.finfo(torch.float32).max)
    x = torch.zeros((rows, N), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 2.0**126
    x[:, 1] = -(2.0**126)
    x[:, 2] = 2.0**126
    x[:, 511] = 0.25
    if rows == 1:
        if not module._can_use_rocm_gemv(x):
            pytest.skip("fused GPTQ GEMV is not enabled for this device")
    elif not module._can_use_rocm_gemm(x):
        pytest.skip("fused GPTQ GEMM is not enabled for this device")
    with torch.inference_mode():
        out = module(x)
    # The exact result is 2**104 + 1; BF16 rounds it to 2**104.
    expected = torch.full(
        (rows, N), 2.0**104, device="cuda", dtype=torch.bfloat16
    )
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_gpu
@pytest.mark.parametrize("rows", [1, 4])
def test_gptq_fused_bias_keeps_finite_output_bitwise(rows):
    module, _ = _gptq_module(bias=0.5, mixed=True)
    torch.manual_seed(10440)
    x = torch.randn((rows, N), device="cuda", dtype=torch.bfloat16) * 0.5
    if rows == 1:
        if not module._can_use_rocm_gemv(x):
            pytest.skip("fused GPTQ GEMV is not enabled for this device")
        with torch.inference_mode():
            out = module(x)
            raw = gptq_gemv(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                out_dtype=torch.float32,
                bits=4,
            )
    else:
        if not module._can_use_rocm_gemm(x):
            pytest.skip("fused GPTQ GEMM is not enabled for this device")
        with torch.inference_mode():
            out = module(x)
            raw = gptq_gemm(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                out_dtype=torch.float32,
                bits=4,
                uniform_group=module._gptq_gemm_uniform_group_for_current_g_idx(),
            )
    expected = (raw + module.bias).to(torch.bfloat16)
    assert torch.equal(out, expected)


@requires_gpu
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "rows,split_k",
    [(1, 1), (4, 1), (4, 2)],
    ids=["gemv", "gemm", "gemm-splitk"],
)
@pytest.mark.parametrize("out_dtype", [None, torch.float32], ids=["visible", "fp32"])
@pytest.mark.parametrize(
    "use_input_scale", [False, True], ids=["no-input-scale", "input-scale"]
)
def test_gptq_fused_kernel_bias_repairs_cancelled_dot(
    bias_dtype, rows, split_k, out_dtype, use_input_scale
):
    module, source_weight = _gptq_module()
    x = _row(rows, (0, 512, 511), residual=0.3)
    input_scale = (
        torch.full((N,), 1.00325, device="cuda", dtype=torch.float32)
        if use_input_scale
        else None
    )
    bias = torch.full((N,), -10.0, device="cuda", dtype=bias_dtype)
    with torch.inference_mode():
        if rows == 1:
            out = gptq_gemv(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                out_dtype=out_dtype,
                bits=4,
                input_scale=input_scale,
                bias=bias,
            )
        else:
            out = gptq_gemm(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                out_dtype=out_dtype,
                bits=4,
                uniform_group=module._gptq_gemm_uniform_group_for_current_g_idx(),
                split_k=split_k,
                input_scale=input_scale,
                bias=bias,
            )
    expected_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    weight = source_weight[:, 0].to(device="cuda", dtype=torch.float32)
    if input_scale is not None:
        weight = weight * input_scale[0]
    # gptq_gemm narrows the folded weight to the activation dtype; gptq_gemv
    # keeps an FP32 folded weight only when input_scale is present.
    if rows > 1 or input_scale is None:
        weight = weight.to(torch.bfloat16)
    expected = (
        weight.to(torch.float64) * x[0, 511].to(torch.float64)
        + bias.to(torch.float64)
    ).to(expected_dtype)
    expected = expected.unsqueeze(0).expand(rows, -1)
    assert out.dtype == expected_dtype
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_gpu
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.float64])
def test_gptq_fused_gemm_fp16_splitk_bias_preserves_reduction_order(bias_dtype):
    module, _ = _gptq_module()
    torch.manual_seed(10440)
    x = torch.randn((4, N), device="cuda", dtype=torch.float16)
    bias = torch.randn((N,), device="cuda", dtype=bias_dtype)
    cfg = gptq_gemm_module.launch_config(x.device)
    split_k = 8 if N % (cfg.block_k * 8) == 0 else 2
    uniform_group = module._gptq_gemm_uniform_group_for_current_g_idx()
    with torch.inference_mode():
        raw = gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=torch.float32,
            bits=4,
            uniform_group=uniform_group,
            split_k=split_k,
        )
        out = gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            bits=4,
            uniform_group=uniform_group,
            split_k=split_k,
            bias=bias,
        )
    if bias.dtype == torch.float64:
        expected = (raw.to(torch.float64) + bias).to(torch.float16)
    else:
        expected = (raw + bias.to(torch.float32)).to(torch.float16)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_gpu
def test_gptq_fused_bias_repair_replays_inside_cuda_graph():
    module, _ = _gptq_module(bias=-torch.finfo(torch.float32).max)
    x = torch.zeros((1, N), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 2.0**126
    x[:, 1] = -(2.0**126)
    x[:, 2] = 2.0**126
    x[:, 511] = 0.25
    if not module._can_use_rocm_gemv(x):
        pytest.skip("fused GPTQ GEMV is not enabled for this device")
    with torch.inference_mode():
        module(x)
    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode():
        with torch.cuda.graph(graph):
            captured = module(x)
    graph.replay()
    torch.cuda.synchronize()
    expected = torch.full((1, N), 2.0**104, device="cuda", dtype=torch.bfloat16)
    assert torch.isfinite(captured).all()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)

    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()
    with torch.inference_mode():
        eager = module(x)
    assert torch.equal(captured, eager)


# --------------------------------------------------------------------------- #
# Dense CUDA reduction and the AWQ / 3-bit GPTQ fallbacks
# --------------------------------------------------------------------------- #


@requires_cuda_wide_reduce
@pytest.mark.parametrize("rows", [1, 4, 256])
@pytest.mark.parametrize(
    "positions",
    [(0, 1, 511), (0, 512, 511)],
    ids=["same-mma-chunk", "across-mma-chunks"],
)
@pytest.mark.parametrize("bias", [False, True])
def test_dense_cuda_matmul_fp32_reduce_repairs_cancelled_bf16_row(
    rows, positions, bias
):
    x = _row(rows, positions)
    weight = torch.full((N, N), 4.0, device="cuda", dtype=torch.bfloat16)
    bias_t = (
        torch.full((N,), 2.0, device="cuda", dtype=torch.bfloat16)
        if bias
        else None
    )
    with torch.inference_mode():
        raw = torch.mm(x, weight, out_dtype=torch.float32)
        if bias:
            raw = torch.addmm(bias_t, x, weight, out_dtype=torch.float32)
        out = matmul_fp32_reduce(x, weight, bias=bias_t)
    if rows == 1 or positions == (0, 512, 511):
        assert not torch.isfinite(raw).all(), (
            "the fixture must overflow the pre-repair FP32 reduction"
        )
    expected = _expected_uniform(rows, 3.0 if bias else 1.0)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_cuda_wide_reduce
def test_dense_cuda_finite_output_is_bitwise_unchanged():
    torch.manual_seed(10440)
    x = torch.randn(4, N, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
    expected = torch.mm(x, weight, out_dtype=torch.float32).to(torch.bfloat16)
    out = matmul_fp32_reduce(x, weight)
    assert torch.equal(out, expected)


@requires_cuda_wide_reduce
def test_dense_cuda_repair_handles_out_feature_tail():
    x = _row(4, (0, 512, 511))
    weight = torch.full((N, 1056), 4.0, device="cuda", dtype=torch.bfloat16)
    bias = torch.full((1056,), 2.0, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        out = matmul_fp32_reduce(x, weight, bias=bias)
    expected = torch.full((4, 1056), 3.0, device="cuda", dtype=torch.bfloat16)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_gpu
@pytest.mark.parametrize("rows", [1, 4, 256])
@pytest.mark.parametrize(
    "positions",
    [(0, 1, 511), (0, 512, 511)],
    ids=["same-mma-chunk", "across-mma-chunks"],
)
def test_linear_wide_bias_repairs_cancelled_bf16_row(rows, positions):
    x = _row(rows, positions)
    weight = torch.full((N, N), 4.0, device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        out = linear_wide_bias(x, weight)
    expected = _expected_uniform(rows, 1.0)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_cuda_wide_reduce
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize(
    "positions",
    [(0, 1, 511), (0, 512, 511)],
    ids=["same-mma-chunk", "across-mma-chunks"],
)
def test_linear_fp32_reduce_repairs_cancelled_bf16_row(rows, positions):
    x = _row(rows, positions)
    weight = torch.full((N, N), 4.0, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        out = linear_fp32_reduce(x, weight)
    expected = _expected_uniform(rows, 1.0)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_cuda_wide_reduce
@pytest.mark.parametrize("rows", [1, 4, 256])
@pytest.mark.parametrize(
    "positions",
    [(0, 1, 511), (0, 512, 511)],
    ids=["same-mma-chunk", "across-mma-chunks"],
)
def test_cuda_awq_dense_repairs_cancelled_bf16_row(rows, positions):
    module, source_weight = _awq_module()
    x = _row(rows, positions)
    with torch.inference_mode():
        out = module(x)
    expected = _expected_columns(source_weight, rows)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_cuda_wide_reduce
@pytest.mark.parametrize("rows", [1, 4, 256])
@pytest.mark.parametrize(
    "positions",
    [(0, 1, 511), (0, 512, 511)],
    ids=["same-mma-chunk", "across-mma-chunks"],
)
def test_cuda_gptq3_dense_repairs_cancelled_bf16_row(rows, positions):
    module, source_weight = _gptq_module(bits=3, scale=2.0, zero=4.0)
    x = _row(rows, positions)
    assert not module._can_use_rocm_gemv(x)
    with torch.inference_mode():
        out = module(x)
    expected = _expected_columns(source_weight, rows)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_gpu
def test_repair_does_not_hide_nonfinite_inputs():
    module, _ = _gptq_module()
    x = _row(1)
    x[0, 0] = float("inf")
    if module._can_use_rocm_gemv(x):
        with torch.inference_mode():
            out = module(x)
        assert not torch.isfinite(out).all()

    if not IS_ROCM:
        weight = torch.full((N, N), 4.0, device="cuda", dtype=torch.bfloat16)
        x = _row(4)
        x[0, 0] = float("nan")
        with torch.inference_mode():
            out = matmul_fp32_reduce(x, weight)
        assert not torch.isfinite(out[0]).all()
        assert torch.isfinite(out[1:]).all()


@requires_gpu
@pytest.mark.parametrize("stride,offset", [(2, 0), (2, 1), (3, 0)])
def test_gptq_gemv_repair_honors_strided_g_idx(stride, offset):
    module, expected_columns = _strided_cancel_module(stride, offset)
    x = _row(1, (0, 1, 511))
    if not module._can_use_rocm_gemv(x):
        pytest.skip("fused GPTQ GEMV is not enabled for this device")
    with torch.inference_mode():
        out = module(x)
    expected = expected_columns.unsqueeze(0).expand(1, -1)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@requires_gpu
@pytest.mark.parametrize("stride,offset", [(2, 0), (2, 1)])
@pytest.mark.parametrize("split_k", [1, 2])
def test_gptq_gemm_repair_honors_strided_g_idx(stride, offset, split_k):
    module, expected_columns = _strided_cancel_module(stride, offset)
    x = _row(4, (0, 1, 511))
    with torch.inference_mode():
        raw = gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            bits=4,
            uniform_group=module._gptq_gemm_uniform_group_for_current_g_idx(),
            split_k=split_k,
        )
    expected = expected_columns.unsqueeze(0).expand(4, -1)
    assert torch.isfinite(raw).all()
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


@requires_gpu
def test_gptq_gemm_splitk_repair_preserves_fp32_output():
    module, source_weight = _gptq_module()
    x = _row(4, (0, 512, 511))
    with torch.inference_mode():
        raw = gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=torch.float32,
            bits=4,
            uniform_group=module._gptq_gemm_uniform_group_for_current_g_idx(),
            split_k=2,
        )
    expected = _expected_columns(source_weight, 4, torch.float32)
    assert raw.dtype == torch.float32
    assert torch.isfinite(raw).all()
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


@requires_gpu
def test_gptq_gemm_splitk_launcher_cache_distinguishes_operand_dtypes():
    saved = dict(gptq_gemm_module._SPLITK_LAUNCHERS)
    gptq_gemm_module._SPLITK_LAUNCHERS.clear()
    try:
        # Same scale value and packed codes, but the stored scale dtype differs.
        module_fp16, source_weight = _gptq_module(scale=1.5, weight_value=6.0)
        module_bf16, _ = _gptq_module(scale=1.5, weight_value=6.0)
        module_bf16 = module_bf16.to(torch.bfloat16)
        assert module_fp16.scales.dtype == torch.float16
        assert module_bf16.scales.dtype == torch.bfloat16
        x = _row(4, (0, 512, 511))
        with torch.inference_mode():
            out_fp16 = gptq_gemm(
                x,
                module_fp16.qweight,
                module_fp16.scales,
                module_fp16.qzeros,
                module_fp16.g_idx,
                bits=4,
                uniform_group=module_fp16._gptq_gemm_uniform_group_for_current_g_idx(),
                split_k=2,
            )
            out_bf16 = gptq_gemm(
                x,
                module_bf16.qweight,
                module_bf16.scales,
                module_bf16.qzeros,
                module_bf16.g_idx,
                bits=4,
                uniform_group=module_bf16._gptq_gemm_uniform_group_for_current_g_idx(),
                split_k=2,
            )
        expected = _expected_columns(source_weight, 4)
        torch.testing.assert_close(out_fp16, expected, rtol=0, atol=0)
        torch.testing.assert_close(out_bf16, expected, rtol=0, atol=0)

        gptq_gemm_module._SPLITK_LAUNCHERS.clear()
        module, source_weight = _gptq_module()
        x = _row(4, (0, 512, 511), residual=0.3)
        for input_scale_dtype, scale_value in (
            (torch.float16, 1.0),
            (torch.float32, 1.5),
        ):
            input_scale = torch.full(
                (N,), scale_value, device="cuda", dtype=input_scale_dtype
            )
            with torch.inference_mode():
                raw = gptq_gemm(
                    x,
                    module.qweight,
                    module.scales,
                    module.qzeros,
                    module.g_idx,
                    bits=4,
                    uniform_group=module._gptq_gemm_uniform_group_for_current_g_idx(),
                    split_k=2,
                    input_scale=input_scale,
                )
            folded = (
                source_weight[:, 0].to(device="cuda", dtype=torch.float32)
                * input_scale[0].to(torch.float32)
            ).to(torch.bfloat16)
            residual = x[0, 511].to(torch.float64)
            expected = (
                (folded.to(torch.float64) * residual)
                .to(torch.bfloat16)
                .unsqueeze(0)
                .expand(4, -1)
                .contiguous()
            )
            torch.testing.assert_close(raw, expected, rtol=0, atol=0)
    finally:
        gptq_gemm_module._SPLITK_LAUNCHERS.clear()
        gptq_gemm_module._SPLITK_LAUNCHERS.update(saved)


@requires_gpu
def test_gptq_gemm_splitk_launcher_cache_distinguishes_bias_dtype_and_alignment():
    saved = dict(gptq_gemm_module._SPLITK_LAUNCHERS)
    gptq_gemm_module._SPLITK_LAUNCHERS.clear()
    try:
        module, _ = _gptq_module()
        x = _row(4, (0, 512, 511), residual=0.3)
        uniform_group = module._gptq_gemm_uniform_group_for_current_g_idx()
        bias_fp32 = torch.full(
            (N,), -1.0, device="cuda", dtype=torch.float32
        )
        bias_fp64 = torch.full(
            (N,), -2.0, device="cuda", dtype=torch.float64
        )
        misaligned_storage = torch.full(
            (N + 1,), -1.0, device="cuda", dtype=torch.float32
        )
        misaligned_fp32 = misaligned_storage[1:]
        assert bias_fp32.data_ptr() & 15 == 0
        assert misaligned_fp32.data_ptr() & 15 != 0
        with torch.inference_mode():
            out_fp32 = gptq_gemm(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                bits=4,
                uniform_group=uniform_group,
                split_k=2,
                bias=bias_fp32,
            )
            out_fp64 = gptq_gemm(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                bits=4,
                uniform_group=uniform_group,
                split_k=2,
                bias=bias_fp64,
            )
            out_misaligned = gptq_gemm(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                bits=4,
                uniform_group=uniform_group,
                split_k=2,
                bias=misaligned_fp32,
            )
        residual = x[0, 511].to(torch.float64)
        expected_fp32 = torch.full(
            (4, N),
            (4.0 * residual - 1.0).to(torch.bfloat16).item(),
            device="cuda",
            dtype=torch.bfloat16,
        )
        expected_fp64 = torch.full(
            (4, N),
            (4.0 * residual - 2.0).to(torch.bfloat16).item(),
            device="cuda",
            dtype=torch.bfloat16,
        )
        torch.testing.assert_close(out_fp32, expected_fp32, rtol=0, atol=0)
        torch.testing.assert_close(out_fp64, expected_fp64, rtol=0, atol=0)
        torch.testing.assert_close(out_misaligned, out_fp32, rtol=0, atol=0)
    finally:
        gptq_gemm_module._SPLITK_LAUNCHERS.clear()
        gptq_gemm_module._SPLITK_LAUNCHERS.update(saved)


@requires_gpu
def test_dense_triton_fallback_and_launcher_cache_distinguish_layouts():
    x = _row(4, (0, 512, 511))
    weight = torch.full((N, N), 4.0, device="cuda", dtype=torch.bfloat16)
    expected = _expected_uniform(4, 1.0)

    saved_native = (numeric_triton._NATIVE_CHECKED, numeric_triton._NATIVE_OP)
    saved_launchers = dict(numeric_fallback._LAUNCHERS)
    numeric_triton._NATIVE_CHECKED = True
    numeric_triton._NATIVE_OP = None
    numeric_fallback._LAUNCHERS.clear()
    try:
        src = torch.full((4, N), float("inf"), device="cuda", dtype=torch.float32)
        with torch.inference_mode():
            contiguous = numeric_triton.cast_repair_linear_output(
                src, x, weight, None, torch.bfloat16
            )
            # Same shape and dtypes, but strided operands must not reuse the
            # contiguous kernel's compiled launcher.
            src_strided_full = torch.full(
                (4, N * 2), float("inf"), device="cuda", dtype=torch.float32
            )
            src_strided = src_strided_full[:, :N]
            x_strided = x.t().contiguous().t()
            weight_strided = weight.t()
            strided = numeric_triton.cast_repair_linear_output(
                src_strided, x_strided, weight_strided, None, torch.bfloat16
            )
        assert len(numeric_fallback._LAUNCHERS) == 2
        torch.testing.assert_close(contiguous, expected, rtol=0, atol=0)
        torch.testing.assert_close(strided, expected, rtol=0, atol=0)
    finally:
        numeric_triton._NATIVE_CHECKED, numeric_triton._NATIVE_OP = saved_native
        numeric_fallback._LAUNCHERS.clear()
        numeric_fallback._LAUNCHERS.update(saved_launchers)


@requires_gpu
def test_dense_repair_without_native_or_triton_keeps_plain_cast(monkeypatch):
    x = _row(4)
    weight = torch.full((N, N), 4.0, device="cuda", dtype=torch.bfloat16)
    src = torch.full((4, N), float("inf"), device="cuda", dtype=torch.float32)
    saved = (
        numeric_triton._NATIVE_CHECKED,
        numeric_triton._NATIVE_OP,
        numeric_triton._FALLBACK_WARNED,
    )
    numeric_triton._NATIVE_CHECKED = True
    numeric_triton._NATIVE_OP = None
    monkeypatch.setitem(
        sys.modules,
        "gptqmodel.nn_modules.qlinear._numeric_triton_fallback",
        None,
    )
    try:
        out = numeric_triton.cast_repair_linear_output(
            src, x, weight, None, torch.bfloat16
        )
    finally:
        (
            numeric_triton._NATIVE_CHECKED,
            numeric_triton._NATIVE_OP,
            numeric_triton._FALLBACK_WARNED,
        ) = saved
    assert out.dtype == torch.bfloat16
    assert torch.isinf(out).all()


@requires_cuda_wide_reduce
def test_dense_cuda_noncontiguous_operands_and_2d_bias():
    x = _row(4, (0, 512, 511))
    weight = torch.full((N, N), 4.0, device="cuda", dtype=torch.bfloat16)
    bias = torch.full((4, N), 2.0, device="cuda", dtype=torch.bfloat16)
    x_strided = x.t().contiguous().t()
    weight_strided = weight.t()
    with torch.inference_mode():
        out = matmul_fp32_reduce(x_strided, weight_strided, bias)
    expected = _expected_uniform(4, 3.0)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# Capture / compile contracts
# --------------------------------------------------------------------------- #


@requires_gpu
def test_bf16_cancel_repair_replays_inside_cuda_graph():
    module, source_weight = _gptq_module()
    x = _row(1)
    if module._can_use_rocm_gemv(x):
        with torch.inference_mode():
            module(x)
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            with torch.inference_mode():
                module(x)
        torch.cuda.current_stream().wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            with torch.cuda.graph(graph):
                captured = module(x)
        graph.replay()
        torch.cuda.synchronize()
        expected = _expected_columns(source_weight, 1)
        assert torch.isfinite(captured).all()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)

        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        with torch.inference_mode():
            eager = module(x)
        assert torch.equal(captured, eager)


@requires_gpu
@pytest.mark.parametrize("split_k", [1, 2])
def test_gptq_gemm_bf16_cancel_repair_replays_inside_cuda_graph(split_k):
    module, source_weight = _gptq_module()
    x = _row(4, (0, 512, 511))
    uniform_group = module._gptq_gemm_uniform_group_for_current_g_idx()

    def run(inputs):
        return gptq_gemm(
            inputs,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            bits=4,
            uniform_group=uniform_group,
            split_k=split_k,
        )

    with torch.inference_mode():
        run(x)
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        with torch.inference_mode():
            run(x)
    torch.cuda.current_stream().wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode():
        with torch.cuda.graph(graph):
            captured = run(x)
    graph.replay()
    torch.cuda.synchronize()
    expected = _expected_columns(source_weight, 4)
    assert torch.isfinite(captured).all()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)

    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()
    with torch.inference_mode():
        eager = run(x)
    assert torch.equal(captured, eager)

    if not IS_ROCM:
        weight = torch.full((N, N), 4.0, device="cuda", dtype=torch.bfloat16)
        x = _row(1)
        with torch.inference_mode():
            matmul_fp32_reduce(x, weight)
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            with torch.inference_mode():
                matmul_fp32_reduce(x, weight)
        torch.cuda.current_stream().wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            with torch.cuda.graph(graph):
                captured = matmul_fp32_reduce(x, weight)
        graph.replay()
        torch.cuda.synchronize()
        expected = _expected_uniform(1, 1.0)
        assert torch.isfinite(captured).all()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)

        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        with torch.inference_mode():
            eager = matmul_fp32_reduce(x, weight)
        assert torch.equal(captured, eager)


@requires_cuda_wide_reduce
def test_compiled_dense_cancel_repair_matches_eager():
    x = _row(4, (0, 512, 511))
    weight = torch.full((N, N), 4.0, device="cuda", dtype=torch.bfloat16)
    bias = torch.full((N,), 2.0, device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(
        lambda a, b, c: matmul_fp32_reduce(a, b, c),
        backend="inductor",
        fullgraph=True,
    )
    with torch.inference_mode():
        out = compiled(x, weight, bias)
    expected = _expected_uniform(4, 3.0)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
