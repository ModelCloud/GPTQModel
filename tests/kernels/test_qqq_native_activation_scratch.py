# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound the native QQQ activation quantizer's strided-input scratch.

The native kernel used to materialize a contiguous copy of any strided input
before launching.  That copy is an input-sized transient buffer (2 or 4 bytes
per element) even though the output INT8 codes are already one byte per element.
The kernel now reads the caller's row and column strides directly for 1-D and
2-D views, while higher-rank views still take one input-dtype copy.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear import qqq_cuda
from gptqmodel.quantization.qqq_activation import qqq_activation_quantize


MIB = 1024 * 1024


def _native_available() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and qqq_cuda.driver is not None
        and torch.cuda.get_device_capability()[0] >= 8
    )


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not _native_available(),
        reason="QQQ native activation kernel needs an SM80+ NVIDIA GPU and CUDA bindings",
    ),
]


def _bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if not actual.is_floating_point():
        return torch.equal(actual, expected)
    int_dtype = torch.int16 if actual.element_size() == 2 else torch.int32
    return torch.equal(
        actual.contiguous().reshape(-1).view(int_dtype),
        expected.contiguous().reshape(-1).view(int_dtype),
    )


def _full_plane_oracle(x: torch.Tensor):
    wide = x.float()
    row_max = wide.abs().amax(dim=-1, keepdim=True)
    scale = row_max / 127.0
    scale = torch.where(row_max == 0, torch.ones_like(scale), scale)
    scale = torch.where(
        (row_max != 0) & (scale == 0),
        torch.full_like(scale, 2.0**-149),
        scale,
    )
    codes = (wide / scale).round().clamp(-128, 127).to(torch.int8)
    return codes.contiguous(), scale


def _peak_bytes(fn, x):
    with torch.inference_mode():
        fn(x)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = fn(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del out
    return peak


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["padded_rows", "column_stride"])
def test_qqq_native_strided_views_avoid_input_copy(dtype, layout):
    rows, width = 2048, 4096
    storage_width = width + 4 if layout == "padded_rows" else width * 2
    storage = torch.randn(
        rows, storage_width, dtype=dtype, device="cuda", generator=torch.Generator(
            device="cuda"
        ).manual_seed(937)
    )
    x = storage[:, :width] if layout == "padded_rows" else storage[:, ::2]
    assert not x.is_contiguous()

    # Special rows exercise the reduction and clamp paths in the strided kernel.
    x[0, :] = 0
    x[1, 0] = 2.0**-20
    x[2, :16] = torch.arange(-8, 8, device="cuda", dtype=dtype) + 0.5

    expected_codes, expected_scales = qqq_activation_quantize(x)
    peak = _peak_bytes(qqq_cuda.dynamic_quant, x)
    codes, scales = qqq_cuda.dynamic_quant(x)
    torch.cuda.synchronize()

    assert codes.shape == x.shape and codes.dtype is torch.int8
    assert codes.is_contiguous(), "native codes must be packed row-major"
    assert torch.equal(codes, expected_codes)
    assert _bit_equal(scales, expected_scales)
    # Before the change this allocated an input-sized copy plus the codes:
    # 24 MiB for 16-bit input and 40 MiB for FP32 input.  Reading the strides
    # directly leaves only the 8 MiB INT8 output and 16 KiB scale plane.
    assert peak < 12 * MIB, f"peak {peak / MIB:.1f} MiB"


def test_qqq_native_strided_views_propagate_nan():
    storage = torch.randn(4, 256, dtype=torch.float16, device="cuda")
    x = storage[:, ::2]
    x[0, 5] = float("nan")
    codes, scales = qqq_cuda.dynamic_quant(x)
    assert torch.isnan(scales[0, 0])
    assert torch.isnan((codes.float() * scales)[0, 5])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_qqq_native_1d_and_3d_strided_views_match_oracle(dtype):
    # 1-D slice with stride 2.
    base = torch.randn(4096, dtype=dtype, device="cuda")
    x1 = base[::2]
    assert not x1.is_contiguous()
    expected = qqq_activation_quantize(x1)
    codes, scales = qqq_cuda.dynamic_quant(x1)
    assert codes.is_contiguous()
    assert torch.equal(codes, expected[0])
    assert _bit_equal(scales, expected[1])

    # 3-D non-contiguous permute: the kernel takes one input-dtype copy.
    base3 = torch.randn(37, 5, 128, dtype=dtype, device="cuda")
    x3 = base3.permute(2, 0, 1)
    assert x3.ndim == 3 and not x3.is_contiguous()
    expected3 = qqq_activation_quantize(x3)
    codes3, scales3 = qqq_cuda.dynamic_quant(x3)
    assert codes3.shape == x3.shape and codes3.is_contiguous()
    assert torch.equal(codes3, expected3[0])
    assert _bit_equal(scales3, expected3[1])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["permuted_3d", "transposed_3d", "permuted_4d"])
def test_qqq_native_higher_rank_strided_views_avoid_input_copy(dtype, layout):
    if layout == "permuted_3d":
        base = torch.randn(1025, 2, 4096, dtype=dtype, device="cuda")
        x = base.permute(1, 0, 2)
    elif layout == "transposed_3d":
        base = torch.randn(2, 1025, 4096, dtype=dtype, device="cuda")
        x = base.transpose(0, 1)
    else:
        base = torch.randn(1025, 2, 2, 2048, dtype=dtype, device="cuda")
        x = base.permute(1, 2, 0, 3)
    assert not x.is_contiguous()
    if x.ndim == 3:
        x[0, 0, :16] = torch.arange(-8, 8, device="cuda", dtype=dtype) + 0.5
    else:
        x[0, 0, 0, :16] = torch.arange(-8, 8, device="cuda", dtype=dtype) + 0.5
    expected_codes, expected_scales = _full_plane_oracle(x)

    peak = _peak_bytes(qqq_cuda.dynamic_quant, x)
    codes, scales = qqq_cuda.dynamic_quant(x)
    torch.cuda.synchronize()

    assert torch.equal(codes, expected_codes)
    assert _bit_equal(scales, expected_scales)
    # Before the change the full input copy plus codes peaked at 24 MiB here;
    # reading the strides directly leaves only the 8 MiB INT8 codes.
    assert peak < 14 * MIB, f"peak {peak / MIB:.1f} MiB"


@pytest.mark.parametrize("rows", [1, 1024])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_qqq_native_reads_logical_negative_activations(rows, dtype):
    values = torch.arange(128, device="cuda", dtype=dtype).expand(rows, -1).contiguous()
    if dtype == torch.float32:
        x = torch.complex(torch.zeros_like(values), values).conj().imag
    else:
        x = torch._neg_view(values)
    assert x.is_neg()
    codes, scales = qqq_cuda.dynamic_quant(x)
    expected_codes, expected_scales = _full_plane_oracle(-values)
    assert torch.equal(codes, expected_codes)
    assert _bit_equal(scales, expected_scales)
