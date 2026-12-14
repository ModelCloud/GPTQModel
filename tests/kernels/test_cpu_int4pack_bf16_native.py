# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BF16 int4pack metadata must reach the native BF16 kernel, not FP32.

The ATen CPU int4pack op has a BF16 kernel that accumulates in FP32. When the
packed scales and zero offsets are already BF16, widening both the activation
and the metadata to FP32 selects the scalar FP32 kernel instead. On an
AVX512-BF16 host that path is about two orders of magnitude slower, while the
values it produces are identical: widening BF16 to FP32 is exact and both
kernels accumulate in FP32. The dispatcher must therefore keep matching
operands in their native dtype.

The biased case is different: it requests an FP32 product for the epilogue, so
the FP32 kernel stays required there.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear import torch_fused


pytestmark = pytest.mark.skipif(
    not (
        hasattr(torch.ops.aten, "_convert_weight_to_int4pack_for_cpu")
        and hasattr(torch.ops.aten, "_weight_int4pack_mm_for_cpu")
    ),
    reason="the CPU int4pack ops are not available in this build",
)


IN_FEATURES = 256
OUT_FEATURES = 128
GROUP_SIZE = 32


def _operands(dtype: torch.dtype):
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(
        0, 16, (OUT_FEATURES, IN_FEATURES), generator=generator, dtype=torch.int32
    )
    qweight = torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes, 1)
    groups = IN_FEATURES // GROUP_SIZE
    scales = (
        torch.rand(groups, OUT_FEATURES, generator=generator, dtype=torch.float32)
        * 0.02
        + 1e-4
    )
    zeros = (
        torch.rand(groups, OUT_FEATURES, generator=generator, dtype=torch.float32)
        * 0.02
    )
    # ``[groups, out, 2]``: scale then affine zero offset, as the op expects.
    scales_and_zeros = torch.stack((scales, zeros), dim=2).to(dtype).contiguous()
    x = torch.randn(4, IN_FEATURES, generator=generator).to(dtype)
    return x, qweight, scales_and_zeros


def test_bf16_operands_use_the_native_kernel(monkeypatch):
    x, qweight, scales_and_zeros = _operands(torch.bfloat16)
    expected = torch.ops.aten._weight_int4pack_mm_for_cpu(
        x.float(), qweight, GROUP_SIZE, scales_and_zeros.float()
    ).to(torch.bfloat16)

    def fail(*_args, **_kwargs):
        raise AssertionError("BF16 int4pack operands were widened to FP32")

    monkeypatch.setattr(torch_fused, "_int4pack_mm_cast_op", fail)
    actual = torch_fused._cpu_int4pack_mm(x, qweight, GROUP_SIZE, scales_and_zeros)

    assert actual.dtype is torch.bfloat16
    assert torch.equal(actual, expected)


def test_bf16_biased_output_keeps_the_fp32_epilogue():
    x, qweight, scales_and_zeros = _operands(torch.bfloat16)
    expected = torch.ops.aten._weight_int4pack_mm_for_cpu(
        x.float(), qweight, GROUP_SIZE, scales_and_zeros.float()
    )

    actual = torch_fused._cpu_int4pack_mm(
        x, qweight, GROUP_SIZE, scales_and_zeros, out_dtype=torch.float32
    )

    assert actual.dtype is torch.float32
    assert torch.equal(actual, expected)


def test_fp16_and_fp32_operands_keep_their_existing_dtype():
    for dtype in (torch.float16, torch.float32):
        x, qweight, scales_and_zeros = _operands(dtype)
        expected = torch.ops.aten._weight_int4pack_mm_for_cpu(
            x, qweight, GROUP_SIZE, scales_and_zeros
        )
        actual = torch_fused._cpu_int4pack_mm(x, qweight, GROUP_SIZE, scales_and_zeros)
        assert actual.dtype is dtype
        assert torch.equal(actual, expected)
