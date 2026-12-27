# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Native FloatX CPU dequantization accepts negative axes."""

import pytest
import torch

from gptqmodel.quantization.dtype import (
    _load_floatx_cpu_ops,
    dequantize_f4_e2m1,
    dequantize_f8_e4m3,
)
from gptqmodel.utils.kernel import KernelConfig, configure_kernel, get_kernel_config


def _require_floatx_cpu_extension():
    if _load_floatx_cpu_ops() is None:
        pytest.skip("floatx CPU extension is not built")


@pytest.mark.parametrize(
    ("axis", "expected"),
    [
        (
            -2,
            torch.tensor(
                [[0.5, 1.0, 1.5, 2.0], [6.0, 8.0, 2.0, 3.0]],
                dtype=torch.bfloat16,
            ),
        ),
        (
            -1,
            torch.tensor(
                [[0.5, 1.0, 3.0, 4.0], [3.0, 4.0, 2.0, 3.0]],
                dtype=torch.bfloat16,
            ),
        ),
    ],
)
def test_floatx_cpu_fp4_normalizes_negative_axis(axis, expected):
    _require_floatx_cpu_extension()
    packed = torch.tensor([[0x21, 0x43], [0x65, 0x32]], dtype=torch.uint8)
    scale = torch.tensor([1.0, 2.0], dtype=torch.float32)

    got = dequantize_f4_e2m1(packed, scale=scale, axis=axis, target_dtype=torch.bfloat16)

    assert torch.equal(got, expected)


@pytest.mark.parametrize("axis", [2, -3])
def test_floatx_cpu_fp4_rejects_out_of_range_axis(axis):
    _require_floatx_cpu_extension()
    packed = torch.zeros((2, 2), dtype=torch.uint8)
    scale = torch.ones(2, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="axis must be 0 or 1"):
        dequantize_f4_e2m1(packed, scale=scale, axis=axis, target_dtype=torch.bfloat16)


@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="float8 dtype not available")
def test_floatx_cpu_fp8_normalizes_negative_axis():
    _require_floatx_cpu_extension()
    values = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
        dtype=torch.float32,
    )
    fp8 = values.to(torch.float8_e4m3fn)
    scale = torch.tensor([1.0, 2.0], dtype=torch.float32)
    expected = torch.tensor(
        [[1.0, 2.0, 6.0, 8.0], [5.0, 6.0, 14.0, 16.0]],
        dtype=torch.bfloat16,
    )
    previous = get_kernel_config()
    configure_kernel(KernelConfig(floatx_cpu_native_fp8=True))
    try:
        got = dequantize_f8_e4m3(
            fp8,
            scale=scale,
            axis=-1,
            target_dtype=torch.bfloat16,
        )
    finally:
        configure_kernel(previous)

    assert torch.equal(got, expected)
