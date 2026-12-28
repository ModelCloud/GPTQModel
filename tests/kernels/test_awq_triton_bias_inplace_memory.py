# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The AWQ Triton bias epilogue must not allocate a second product buffer.

``AwqGemmTritonFn`` already keeps the GEMM result in a wide product buffer
(FP32 for FP16 scales, FP64 for wide scales) and rounds once at the end.  Adding
the bias out of place used to keep a full second product-sized tensor alive
through that rounding.  The in-place epilogue removes that transient allocation
without changing any bit of the result.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear._numerics import fp32_bias_operand
from gptqmodel.nn_modules.qlinear.gemm_awq_triton import AwqGemmTritonFn
from gptqmodel.quantization.awq.modules.triton.gemm import awq_gemm_triton
from gptqmodel.quantization.awq.modules.triton.scheduler import AwqTritonPlan


MIB = 1024 * 1024
GROUP_SIZE = 128


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


def _buffers(rows: int, in_features: int, out_features: int, *,
             activation_dtype: torch.dtype, scale_dtype: torch.dtype,
             bias_dtype: torch.dtype, seed: int = 7):
    torch.manual_seed(seed)
    qweight = torch.randint(
        -2**31, 2**31 - 1, (in_features, out_features // 8),
        dtype=torch.int32, device="cuda",
    )
    qzeros = torch.randint(
        -2**31, 2**31 - 1,
        (in_features // GROUP_SIZE, out_features // 8),
        dtype=torch.int32, device="cuda",
    )
    scales = (
        torch.rand(
            (in_features // GROUP_SIZE, out_features),
            device="cuda",
            dtype=torch.float32,
        )
        * 0.02
        + 0.001
    ).to(scale_dtype)
    x = torch.randn(rows, in_features, device="cuda", dtype=activation_dtype)
    bias = (torch.randn(out_features, device="cuda") * 2).to(bias_dtype)
    return x, qweight, qzeros, scales, bias


@requires_cuda
@pytest.mark.cuda
def test_awq_triton_biased_prefill_reuses_the_product_buffer():
    pytest.importorskip("triton")

    rows, in_features, out_features = 128, 4096, 4096
    x, qweight, qzeros, scales, bias = _buffers(
        rows, in_features, out_features,
        activation_dtype=torch.bfloat16,
        scale_dtype=torch.float16,
        bias_dtype=torch.bfloat16,
    )
    # A fixed single-split plan keeps the measurement deterministic and avoids
    # split-K atomic workspace; it is still the fused biased path under test.
    request = {
        "schedule_mode": "legacy",
        "schedule": AwqTritonPlan(path="fused", split_k_iters=1),
    }
    with torch.inference_mode():
        for _ in range(2):
            AwqGemmTritonFn.apply(
                x, qweight, qzeros, scales, 4, GROUP_SIZE, bias,
                out_features, request,
            )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = AwqGemmTritonFn.apply(
            x, qweight, qzeros, scales, 4, GROUP_SIZE, bias,
            out_features, request,
        )
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - baseline

    assert output.shape == (rows, out_features)
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()

    # BF16 activations use the wide-scale FP64 product buffer; the final
    # BF16 output is the only other full-sized allocation the epilogue needs.
    product_bytes = rows * out_features * torch.float64.itemsize
    output_bytes = rows * out_features * torch.bfloat16.itemsize
    # The pre-change out-of-place add held product + product_copy + output
    # (8 MiB measured); the in-place add holds product + output (5 MiB).
    limit = product_bytes + output_bytes + MIB
    assert peak_delta <= limit, (
        f"AWQ biased prefill peaked {peak_delta / MIB:.2f} MiB; "
        f"the bias epilogue duplicated the {product_bytes / MIB:.0f} MiB "
        "product buffer"
    )


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("activation_dtype", "scale_dtype"),
    [
        (torch.float16, torch.float16),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float16),
        (torch.bfloat16, torch.float32),
    ],
)
@pytest.mark.parametrize(
    "bias_dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
def test_awq_triton_inplace_bias_is_bitwise_identical(
    activation_dtype, scale_dtype, bias_dtype
):
    pytest.importorskip("triton")

    rows, in_features, out_features = 16, 1024, 1024
    x, qweight, qzeros, scales, bias = _buffers(
        rows, in_features, out_features,
        activation_dtype=activation_dtype,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
    )
    plan = AwqTritonPlan(path="fused", split_k_iters=1)
    wide_scales = scale_dtype != torch.float16 or activation_dtype == torch.bfloat16
    product_dtype = torch.float64 if wide_scales else torch.float32

    with torch.inference_mode():
        kernel_out = awq_gemm_triton(
            x, qweight, scales, qzeros,
            fp32_accum=True, output_dtype=product_dtype,
            **plan.as_kwargs(),
        )
        if product_dtype == torch.float32:
            bias_operand = fp32_bias_operand(bias, kernel_out.device)
            expected = kernel_out + bias_operand
        else:
            expected = kernel_out + bias.to(device=kernel_out.device)
        expected = expected.to(x.dtype)
        actual = AwqGemmTritonFn.apply(
            x, qweight, qzeros, scales, 4, GROUP_SIZE, bias,
            out_features,
            {"schedule_mode": "legacy", "schedule": plan},
        )

    assert torch.equal(actual, expected), (
        "in-place bias epilogue changed the rounded result"
    )
