# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound the portable QQQ activation-quantization FP32 scratch.

``qqq_activation_quantize`` widens the activation to FP32 before taking each
row's scale.  The whole-plane implementation kept several full-size FP32
temporaries live at once on CPU and on the non-contiguous CUDA fallback.
These tests pin the row-chunked working set and its bitwise parity with the
direct full-plane formula.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.qqq_activation import qqq_activation_quantize


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _full_plane_oracle(x: torch.Tensor):
    """Independent full-plane formula the chunked path must match bit for bit."""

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


def _bit_equal(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    if not actual.is_floating_point():
        return torch.equal(actual, expected)
    int_dtype = torch.int16 if actual.element_size() == 2 else torch.int32
    return torch.equal(
        actual.contiguous().reshape(-1).view(int_dtype),
        expected.contiguous().reshape(-1).view(int_dtype),
    )


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _peak_bytes(fn, x, device):
    with torch.inference_mode():
        fn(x)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            out = fn(x)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - baseline
            del out
        else:
            probe = _LiveBytesProbe(ignore=(x,))
            with probe:
                out = fn(x)
            peak = probe.peak
            del out
    return peak


@pytest.mark.parametrize("device", _devices())
def test_qqq_activation_fallback_bounds_fp32_scratch(device):
    """A 4096x4096 BF16 prefill must not pin a full FP32 activation plane."""

    rows, width = 4096, 4096
    x = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        # Warm the allocator before the measured call.
        qqq_activation_quantize(x)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            codes, scale = qqq_activation_quantize(x)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - baseline
        else:
            probe = _LiveBytesProbe(ignore=(x,))
            with probe:
                codes, scale = qqq_activation_quantize(x)
            peak = probe.peak

    assert codes.dtype is torch.int8 and codes.is_contiguous()
    assert scale.dtype is torch.float32 and scale.shape == (rows, 1)
    # Before the fix this shape peaked at 192 MiB on both CPU and CUDA; the
    # row-chunked path needs about 48 MiB.  Keep a wide margin for allocator
    # rounding while still failing the full-plane implementation.
    assert peak < 96 * MIB, f"peak {peak / MIB:.1f} MiB"


@pytest.mark.parametrize("device", _devices())
def test_qqq_activation_direct_work_plane_bounds_scratch(device):
    """The direct path reuses one FP32 work plane instead of full-size temporaries."""

    # 1024 x 4096 is exactly the 4M-element direct-path boundary.
    rows, width = 1024, 4096
    x = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        peak = _peak_bytes(qqq_activation_quantize, x, device)

    # The pre-fix direct expression peaked at 48 MiB on both CPU and CUDA.
    assert peak < 32 * MIB, f"peak {peak / MIB:.1f} MiB"


@pytest.mark.parametrize("device", _devices())
def test_qqq_activation_noncontiguous_leading_shape_bounds_scratch(device):
    """A large strided N-D activation must not pin full FP32 planes."""

    base = torch.randn(1025, 2, 4096, dtype=torch.bfloat16, device=device)
    x = base.permute(1, 0, 2)  # [2, 1025, 4096], non-contiguous, 8.4M elements
    with torch.inference_mode():
        peak = _peak_bytes(qqq_activation_quantize, x, device)

    # The pre-fix direct path held several full 33.6 MiB FP32 planes (96 MiB
    # peak).  Chunking the leading dimension reads the strided storage
    # directly, so only the 16 MiB FP32 work chunk and 8 MiB INT8 output stay
    # live (~24 MiB).  The old input-dtype copy pushed this case to ~40 MiB.
    assert peak < 32 * MIB, f"peak {peak / MIB:.1f} MiB"


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32]
)
def test_qqq_activation_chunked_matches_full_plane_oracle(device, dtype):
    # 1025 rows crosses the 1024-row chunk boundary for a 4096-wide row.
    x = torch.randn(1025, 4096, dtype=dtype, device=device)
    x[0, :8] = 0
    x[1, 0] = 2.0**-20
    x[2, 0] = 2.0**-149 if dtype is torch.float32 else 2.0**-20
    expected_codes, expected_scale = _full_plane_oracle(x)
    before = x.clone()

    codes, scale = qqq_activation_quantize(x)

    assert torch.equal(x, before), "input activation was mutated"
    assert codes.dtype is torch.int8 and codes.is_contiguous()
    assert scale.dtype is torch.float32 and scale.shape == (1025, 1)
    assert _bit_equal(codes, expected_codes)
    assert _bit_equal(scale, expected_scale)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32]
)
def test_qqq_activation_small_noncontiguous_matches_full_plane_oracle(device, dtype):
    # 2 x 513 x 2048 = 2.1M elements, inside the direct path.
    base = torch.randn(513, 2, 2048, dtype=dtype, device=device)
    x = base.permute(1, 0, 2)
    assert not x.is_contiguous()
    expected_codes, expected_scale = _full_plane_oracle(x)
    before = x.clone()

    codes, scale = qqq_activation_quantize(x)

    assert torch.equal(x, before), "input activation was mutated"
    assert codes.dtype is torch.int8 and codes.is_contiguous()
    assert _bit_equal(codes, expected_codes)
    assert _bit_equal(scale, expected_scale)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_qqq_activation_chunked_matches_full_plane_for_strided_input(device, dtype):
    # 1025 x 4096 is above the chunk threshold, so the row-chunked path runs
    # on a column-strided operand.
    base = torch.randn(1025, 4096, dtype=dtype, device=device)
    x = base.t()  # [4096, 1025], non-contiguous
    assert not x.is_contiguous()
    expected_codes, expected_scale = _full_plane_oracle(x)

    codes, scale = qqq_activation_quantize(x)

    assert _bit_equal(codes, expected_codes)
    assert _bit_equal(scale, expected_scale)


def test_qqq_activation_chunked_preserves_fp32_input():
    # Above the chunk threshold, so the in-place normalization path runs.
    x = torch.randn(1025, 4096, dtype=torch.float32)
    before = x.clone()
    codes, scale = qqq_activation_quantize(x)
    expected_codes, expected_scale = _full_plane_oracle(before)
    assert torch.equal(x, before)
    assert _bit_equal(codes, expected_codes)
    assert _bit_equal(scale, expected_scale)


@pytest.mark.parametrize("device", _devices())
def test_qqq_activation_chunked_preserves_leading_shape(device):
    # 2 x 1025 x 2048 = 4,198,400 elements, just above the chunk threshold.
    x = torch.randn(2, 1025, 2048, dtype=torch.bfloat16, device=device)
    expected_codes, expected_scale = _full_plane_oracle(x)

    codes, scale = qqq_activation_quantize(x)

    assert codes.shape == x.shape
    assert scale.shape == (2, 1025, 1)
    assert _bit_equal(codes, expected_codes)
    assert _bit_equal(scale, expected_scale)


@pytest.mark.parametrize("device", _devices())
def test_qqq_activation_noncontiguous_leading_shape_matches_oracle(device):
    # A non-contiguous 3-D activation cannot be row-chunked without a full copy.
    base = torch.randn(1025, 2, 4096, dtype=torch.bfloat16, device=device)
    x = base.permute(1, 0, 2)
    assert not x.is_contiguous()
    expected_codes, expected_scale = _full_plane_oracle(x)

    codes, scale = qqq_activation_quantize(x)

    assert codes.shape == x.shape
    assert scale.shape == (2, 1025, 1)
    assert _bit_equal(codes, expected_codes)
    assert _bit_equal(scale, expected_scale)


def test_qqq_activation_empty_rows_and_zero_width():
    empty = torch.empty((0, 4096), dtype=torch.bfloat16)
    codes, scale = qqq_activation_quantize(empty)
    assert codes.shape == (0, 4096) and codes.dtype is torch.int8
    assert scale.shape == (0, 1) and scale.dtype is torch.float32
    with pytest.raises(ValueError, match="nonempty last axis"):
        qqq_activation_quantize(torch.empty((2, 0), dtype=torch.float16))
