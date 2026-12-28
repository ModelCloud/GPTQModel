# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TritonV2 dense prefill must release the dequantized weight before casting.

The Triton dequantizer materializes the whole ``[K, N]`` weight for the
dense fallback.  Keeping that buffer alive while the FP32 matmul result is
rounded to the activation dtype adds a second full-output allocation to the
peak.  The forward is numerically unchanged; this test pins both the peak
allocation and bitwise output parity with the pre-existing formula.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear
from gptqmodel.nn_modules.triton_utils.dequant import dequant
from gptqmodel.quantization import FORMAT


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


def _module(
    in_features: int,
    out_features: int,
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.float16,
) -> TritonV2Linear:
    module = TritonV2Linear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
    ).to(device="cuda", dtype=dtype).eval()
    module.qzero_format(format=2)
    with torch.no_grad():
        module.qweight.copy_(
            torch.randint(
                -2**31, 2**31, module.qweight.shape, device="cuda", dtype=torch.int32
            )
        )
        module.qzeros.copy_(
            torch.randint(
                -2**31, 2**31, module.qzeros.shape, device="cuda", dtype=torch.int32
            )
        )
        module.scales.uniform_(0.001, 0.02)
    module.post_init()
    # Force the dense dequantize + matmul path even on small-M fused hosts.
    module._rocm_gemv_enabled = False
    module._rocm_gemm_enabled = False
    return module


@requires_cuda
@pytest.mark.cuda
def test_tritonv2_prefill_releases_dequant_weight_before_output_cast():
    pytest.importorskip("triton")

    in_features = out_features = 4096
    rows = 8192
    module = _module(in_features, out_features)
    inputs = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        for _ in range(2):
            module(inputs)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    with torch.inference_mode():
        output = module(inputs)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - baseline

    assert output.shape == (rows, out_features)
    assert output.dtype == torch.float16

    fp32_result_bytes = rows * out_features * torch.float32.itemsize
    output_bytes = rows * out_features * torch.float16.itemsize
    # Old peak: FP32 result + activation output + still-live dequantized weight.
    # New peak: only the FP32 result and final output coexist; the weight is
    # released before the cast.  Allow room for the cuBLAS workspace.
    limit = fp32_result_bytes + output_bytes + 16 * 1024 * 1024
    assert peak_delta <= limit, (
        f"dense prefill peaked {peak_delta / 2**20:.2f} MiB; "
        f"the dequantized weight was retained through the output cast"
    )


@requires_cuda
@pytest.mark.cuda
def test_tritonv2_dense_output_matches_pre_change_formula_bitwise():
    pytest.importorskip("triton")

    in_features = out_features = 512
    rows = 128
    module = _module(in_features, out_features)
    inputs = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        actual = module(inputs)
        weight = dequant(
            torch.float16,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            module.bits,
            module.pack_dtype_bits,
            module.maxq,
        )
        expected = torch.mm(
            inputs.reshape(-1, in_features), weight, out_dtype=torch.float32
        ).to(inputs.dtype)

    assert torch.equal(actual, expected)
