# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MACaQ Triton-path activation scratch bounds and numerical parity.

The Triton activation path used to materialize a full BF16 activation copy for
untransformed W4A4 inputs and several full FP32 planes for the non-32-block
rotation fallback.  These tests pin the bounded scratch and compare the
packed activations/outputs with independent Torch references.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import macaq as macaq_core
from gptqmodel.utils import macaq_triton
from gptqmodel.utils.macaq_triton import (
    mxfp4_w4a4_linear,
    mxfp4_w4a16_linear,
    triton_mxfp4_available,
)
from gptqmodel.utils.rocm import IS_ROCM


MIB = 1024 * 1024

pytestmark = pytest.mark.skipif(
    not triton_mxfp4_available(),
    reason="MACaQ Triton kernels require NVIDIA CUDA or ROCm gfx1201",
)


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops in the measured call."""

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

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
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
        self.peak = max(self.peak, self.live_bytes())
        return result


def _peak_mib(fn, *inputs):
    probe = _LiveBytesProbe(inputs)
    with probe:
        result = fn()
    return probe.peak / MIB, result


def _make_weights(device, out_features=256, in_features=4096, seed=20261229):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    packed = torch.randint(
        0,
        256,
        (out_features, in_features // 2),
        dtype=torch.uint8,
        generator=generator,
    ).to(device)
    scales = torch.full(
        (out_features, in_features // 32), 122, dtype=torch.uint8, device=device
    )
    return packed, scales


def _oracle_linear(x, pre_scale, bh, w_packed, w_scales):
    """Independent Torch activation quantization and dense weight product."""

    activation = macaq_core.macaq_quantize_activations(x, pre_scale, bh)
    weight = macaq_core.dequantize_mxfp4(
        w_packed, w_scales, x.shape[-1], dtype=torch.float32
    )
    return (activation.float() @ weight.T).to(x.dtype)


def _oracle_w4a16(x, bias, w_packed, w_scales):
    """Independent Torch weight decode and full-precision product."""

    weight = macaq_core.dequantize_mxfp4(
        w_packed, w_scales, x.shape[-1], dtype=torch.float32
    )
    result = x.float() @ weight.T
    if bias is not None:
        result = result + bias.float()
    return result.to(x.dtype)


def _assert_parity(actual, expected):
    torch.testing.assert_close(
        actual.float(), expected.float(), atol=2e-3, rtol=2e-3
    )


def _bit_equal(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    if actual.element_size() == 1:
        return torch.equal(actual, expected)
    int_dtype = torch.int16 if actual.element_size() == 2 else torch.int32
    return torch.equal(
        actual.contiguous().view(int_dtype),
        expected.contiguous().view(int_dtype),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_untransformed_w4a4_avoids_full_bf16_copy(dtype):
    device = torch.device("cuda")
    rows, in_features, out_features = 2048, 4096, 256
    x = torch.randn(rows, in_features, device=device, dtype=dtype)
    w_packed, w_scales = _make_weights(device, out_features, in_features)

    with torch.inference_mode():
        peak, actual = _peak_mib(
            lambda: mxfp4_w4a4_linear(x, w_packed, w_scales),
            x,
            w_packed,
            w_scales,
        )

    assert peak <= 8.0, f"untransformed W4A4 peak {peak:.2f} MiB exceeds 8 MiB"
    expected = _oracle_linear(x, None, None, w_packed, w_scales)
    _assert_parity(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_row_strided_w4a4_avoids_full_contiguous_copy(dtype):
    device = torch.device("cuda")
    rows, in_features, out_features = 2048, 4096, 256
    storage = torch.randn(rows * 2, in_features, device=device, dtype=dtype)
    x = storage[::2]
    w_packed, w_scales = _make_weights(device, out_features, in_features)

    with torch.inference_mode():
        peak, actual = _peak_mib(
            lambda: mxfp4_w4a4_linear(x, w_packed, w_scales),
            storage,
            w_packed,
            w_scales,
        )
        contiguous = mxfp4_w4a4_linear(
            x.contiguous(), w_packed, w_scales
        )

    assert peak <= 8.0, f"row-strided W4A4 peak {peak:.2f} MiB exceeds 8 MiB"
    assert torch.equal(actual, contiguous)
    expected = _oracle_linear(x.contiguous(), None, None, w_packed, w_scales)
    _assert_parity(actual, expected)


def test_fallback_pre_scale_bounds_scratch_and_matches_oracle():
    device = torch.device("cuda")
    rows, in_features, out_features = 2048, 4096, 256
    x = torch.randn(rows, in_features, device=device, dtype=torch.bfloat16)
    pre_scale = (
        torch.rand(in_features, device=device, dtype=torch.bfloat16) + 0.5
    )
    w_packed, w_scales = _make_weights(device, out_features, in_features)

    with torch.inference_mode():
        peak, actual = _peak_mib(
            lambda: mxfp4_w4a4_linear(
                x, w_packed, w_scales, pre_scale=pre_scale, bh=None
            ),
            x,
            w_packed,
            w_scales,
            pre_scale,
        )

    assert peak <= 20.0, f"pre-scale fallback peak {peak:.2f} MiB exceeds 20 MiB"
    expected = _oracle_linear(x, pre_scale, None, w_packed, w_scales)
    _assert_parity(actual, expected)


def test_fallback_rotation_bounds_scratch_and_matches_oracle():
    device = torch.device("cuda")
    rows, in_features, out_features = 2048, 4096, 256
    x = torch.randn(rows, in_features, device=device, dtype=torch.bfloat16)
    pre_scale = (
        torch.rand(in_features, device=device, dtype=torch.bfloat16) + 0.5
    )
    bh = macaq_core.make_hadamard(64, device=device, dtype=torch.bfloat16)
    w_packed, w_scales = _make_weights(device, out_features, in_features)

    with torch.inference_mode():
        peak, actual = _peak_mib(
            lambda: mxfp4_w4a4_linear(
                x, w_packed, w_scales, pre_scale=pre_scale, bh=bh
            ),
            x,
            w_packed,
            w_scales,
            pre_scale,
            bh,
        )

    assert peak <= 58.0, f"rotation fallback peak {peak:.2f} MiB exceeds 58 MiB"
    expected = _oracle_linear(x, pre_scale, bh, w_packed, w_scales)
    _assert_parity(actual, expected)


@pytest.mark.skipif(
    IS_ROCM, reason="W4A16 prefill weight tiling is enabled on NVIDIA CUDA only"
)
def test_w4a16_prefill_bounds_weight_scratch_and_matches_oracle():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    rows, in_features, out_features = 2048, 4096, 3073
    x = torch.randn(rows, in_features, device=device, dtype=dtype)
    bias = torch.randn(out_features, device=device, dtype=dtype) * 0.1
    w_packed, w_scales = _make_weights(device, out_features, in_features)

    with torch.inference_mode():
        peak, actual = _peak_mib(
            lambda: mxfp4_w4a16_linear(
                x, w_packed, w_scales, bias=bias, compute_dtype=dtype
            ),
            x,
            w_packed,
            w_scales,
            bias,
        )

    assert peak <= 44.0, f"W4A16 prefill peak {peak:.2f} MiB exceeds 44 MiB"
    expected = _oracle_w4a16(x, bias, w_packed, w_scales)
    # BF16 output itself quantizes at one ULP (2**-7), so allow one BF16 ULP
    # around the independent FP32 oracle while keeping a 2e-3 absolute gate.
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        atol=2e-3,
        rtol=2 * torch.finfo(dtype).eps,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_pre_scale_only_packer_matches_legacy_formula(dtype):
    device = torch.device("cuda")
    rows, k = 129, 1024
    x = torch.randn(rows, k, device=device, dtype=dtype)
    original = x.clone()
    pre_scale = torch.rand(k, device=device, dtype=dtype) + 0.5

    work = (x.float() * pre_scale.float()).to(torch.bfloat16).float()
    expected_packed, expected_scales = macaq_triton.quantize_mxfp4(
        work.contiguous(), rounding="reference"
    )

    packed, scales = macaq_triton._quantize_transformed_mxfp4(
        x, pre_scale, None, rounding="reference"
    )

    assert _bit_equal(packed, expected_packed)
    assert _bit_equal(scales, expected_scales)
    assert torch.equal(x, original), "pre-scale packer mutated its input"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_direct_packer_bf16_rounding_matches_torch_cast(dtype):
    device = torch.device("cuda")
    rows, k = 7, 128
    x = torch.randn(rows, k, device=device, dtype=dtype)
    x[0, 0] = float("nan")
    x[0, 1] = float("inf")
    x[0, 2] = -float("inf")
    x[0, 3] = 0.0
    expected_packed, expected_scales = macaq_triton.quantize_mxfp4(
        x.to(torch.bfloat16)
    )
    packed = torch.empty(rows, k // 2, dtype=torch.uint8, device=device)
    e8m0 = torch.empty(rows, k // 32, dtype=torch.uint8, device=device)
    macaq_triton._quantize_mxfp4_rows(
        x, packed, e8m0, rounding="reference", round_bf16=True
    )
    assert _bit_equal(packed, expected_packed)
    assert _bit_equal(e8m0, expected_scales)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("had_block", [64, 128])
@pytest.mark.parametrize("with_scale", [True, False])
def test_transformed_packer_matches_legacy_formula(dtype, had_block, with_scale):
    device = torch.device("cuda")
    rows, k = 64, 1024
    x = torch.randn(rows, k, device=device, dtype=dtype)
    original = x.clone()
    pre_scale = (
        torch.rand(k, device=device, dtype=dtype) + 0.5
    ) if with_scale else None
    bh = macaq_core.make_hadamard(had_block, device=device, dtype=dtype)

    work = x.float()
    if pre_scale is not None:
        work = work * pre_scale.float()
    work = work.to(torch.bfloat16).float()
    work = macaq_triton.rotate_blocks(work, bh.float()).to(
        torch.bfloat16
    ).float()
    expected_packed, expected_scales = macaq_triton.quantize_mxfp4(
        work.contiguous(), rounding="reference"
    )

    packed, scales = macaq_triton._quantize_transformed_mxfp4(
        x, pre_scale, bh, rounding="reference"
    )

    assert _bit_equal(packed, expected_packed)
    assert _bit_equal(scales, expected_scales)
    assert torch.equal(x, original), "transformed packer mutated its input"
