# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native fast Hadamard launcher staging bounds and parity regressions."""

import math

import pytest
import torch
import torch.nn.functional as F

from tests.accelerator_gates import requires_nvidia_cuda


# Symmetric order-12 Hadamard matrix implemented by fast_hadamard_transform_12N.
_HADAMARD_12 = torch.tensor(
    [
        [1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [-1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1],
        [1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1],
        [1, -1, -1, -1, 1, -1, -1, 1, -1, 1, 1, -1],
        [1, 1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1],
        [1, -1, 1, -1, -1, -1, 1, -1, -1, 1, -1, 1],
        [1, 1, -1, -1, 1, 1, 1, -1, 1, 1, -1, -1],
        [1, -1, -1, 1, 1, -1, -1, -1, 1, -1, -1, 1],
        [1, 1, -1, -1, -1, -1, 1, 1, 1, -1, 1, 1],
        [1, -1, -1, 1, -1, 1, 1, -1, -1, -1, 1, -1],
        [1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, -1],
        [1, -1, 1, -1, -1, 1, -1, 1, 1, -1, -1, -1],
    ],
    dtype=torch.float64,
)


def _native_op(name):
    from gptqmodel.utils.hadamard import hadamard_available, hadamard_op

    assert hadamard_available(), "native gptqmodel_hadamard extension must build"
    return hadamard_op(name)


def _plain_width(dim):
    return 1 << max(3, (dim - 1).bit_length())


def _walsh_fp64(values):
    rows, width = values.shape
    step = 1
    while step < width:
        values = values.reshape(rows, width // (2 * step), 2, step)
        left = values[:, :, 0, :]
        right = values[:, :, 1, :]
        values = torch.stack((left + right, left - right), dim=2).reshape(rows, width)
        step *= 2
    return values


def _plain_oracle(x, scale):
    rows, dim = x.shape
    width = _plain_width(dim)
    padded = torch.zeros(rows, width, dtype=torch.float64, device=x.device)
    padded[:, :dim] = x.double()
    return (_walsh_fp64(padded)[:, :dim] * scale).to(x.dtype)


def _special_12n_oracle(x, scale):
    rows, dim = x.shape
    order = 0
    while 12 * (1 << order) < dim:
        order += 1
    inner = 1 << max(2, order)
    width = 12 * inner
    padded = torch.zeros(rows, width, dtype=torch.float64, device=x.device)
    padded[:, :dim] = x.double()
    matrix = _HADAMARD_12.to(x.device)
    blocks = padded.reshape(rows, 12, inner)
    transformed = torch.einsum("kc,rcn->rkn", matrix, blocks)
    flat = transformed.reshape(rows * 12, inner)
    transformed = _walsh_fp64(flat).reshape(rows, width)
    return (transformed[:, :dim] * scale).to(x.dtype)


def _cuda_peak_extra_mib(fn):
    with torch.inference_mode():
        fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    return (peak - baseline) / 2**20, out


def _padded_reference(op, x, scale, pad_to):
    width = x.shape[-1]
    pad = (-width) % pad_to
    padded = F.pad(x, (0, pad)) if pad else x
    return op(padded, scale)[..., :width]


def _needs_bf16(dtype):
    return dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported()


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [1, 2, 3, 4, 7, 8, 9, 13, 24, 49, 100, 172, 344, 1001])
def test_native_hadamard_plain_matches_fp64_oracle(dtype, width):
    if _needs_bf16(dtype):
        pytest.skip("requires BF16 support")
    op = _native_op("fast_hadamard_transform")
    torch.manual_seed(1234 + width)
    x = torch.randn(3, width, dtype=torch.float32).to(device="cuda", dtype=dtype)
    scale = 1.0 / math.sqrt(width)
    actual = op(x, scale)
    expected = _plain_oracle(x, scale)
    tolerance = 2e-3 if dtype == torch.float32 else 2e-2
    assert actual.dtype == x.dtype and actual.shape == x.shape
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [12, 13, 24, 48, 49, 60, 100])
def test_native_hadamard_12n_matches_fp64_oracle(dtype, width):
    if _needs_bf16(dtype):
        pytest.skip("requires BF16 support")
    op = _native_op("fast_hadamard_transform_12N")
    torch.manual_seed(4321 + width)
    x = torch.randn(3, width, dtype=torch.float32).to(device="cuda", dtype=dtype)
    scale = 1.0 / math.sqrt(width)
    actual = op(x, scale)
    expected = _special_12n_oracle(x, scale)
    tolerance = 2e-3 if dtype == torch.float32 else 2e-2
    assert actual.dtype == x.dtype and actual.shape == x.shape
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize(
    ("op_name", "width", "dtype", "base_pad_to"),
    [
        ("fast_hadamard_transform", 100, torch.float32, 8),
        ("fast_hadamard_transform_12N", 60, torch.float16, 48),
        ("fast_hadamard_transform_12N", 100, torch.float16, 48),
        ("fast_hadamard_transform_20N", 100, torch.float16, 80),
        ("fast_hadamard_transform_28N", 140, torch.float16, 112),
        ("fast_hadamard_transform_40N", 200, torch.float16, 160),
    ],
)
def test_native_hadamard_unpadded_storage_and_parity(op_name, width, dtype, base_pad_to):
    op = _native_op(op_name)
    torch.manual_seed(99 + width)
    x = torch.randn(8, width, dtype=torch.float32).to(device="cuda", dtype=dtype)
    scale = 1.0 / math.sqrt(width)
    actual = op(x, scale)
    reference = _padded_reference(op, x, scale, base_pad_to)
    assert actual.shape == x.shape and actual.dtype == x.dtype
    assert actual.is_contiguous()
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()
    assert torch.equal(actual, reference)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize(
    ("op_name", "pad_to", "width"),
    [
        ("fast_hadamard_transform", 8, 13),
        ("fast_hadamard_transform", 8, 1001),
        ("fast_hadamard_transform_12N", 48, 49),
        ("fast_hadamard_transform_20N", 80, 81),
        ("fast_hadamard_transform_28N", 112, 113),
        ("fast_hadamard_transform_40N", 160, 161),
    ],
)
def test_native_hadamard_masked_tail_matches_padded_reference(op_name, pad_to, width):
    op = _native_op(op_name)
    torch.manual_seed(321 + width)
    x = torch.randn(5, width, dtype=torch.float32).to(device="cuda", dtype=torch.float16)
    scale = 1.0 / math.sqrt(width)
    actual = op(x, scale)
    reference = _padded_reference(op, x, scale, pad_to)
    assert torch.equal(actual, reference)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_native_hadamard_strided_input_matches_contiguous():
    op = _native_op("fast_hadamard_transform")
    torch.manual_seed(17)
    rows, dim = 4, 8
    backing = torch.randn(rows, dim + 1, dtype=torch.float32).to(device="cuda", dtype=torch.float16)
    strided = backing[:, :dim]
    assert strided.stride(1) == 1 and strided.stride(0) != dim
    scale = 1.0 / math.sqrt(dim)
    actual = op(strided, scale)
    expected = op(strided.contiguous(), scale)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize(
    ("op_name", "width", "rows", "align"),
    [
        ("fast_hadamard_transform", 4097, 1024, 8),
        ("fast_hadamard_transform_12N", 100, 4096, 4),
        ("fast_hadamard_transform_20N", 100, 4096, 4),
        ("fast_hadamard_transform_40N", 200, 2048, 4),
    ],
)
def test_native_hadamard_staging_peak_is_bounded(op_name, width, rows, align):
    op = _native_op(op_name)
    torch.manual_seed(5)
    x = torch.randn(rows, width, dtype=torch.float32).to(device="cuda", dtype=torch.float16)
    scale = 1.0 / math.sqrt(width)
    padded_width = ((width + align - 1) // align) * align
    bound = rows * padded_width * x.element_size() / 2**20 + 1.0
    peak, out = _cuda_peak_extra_mib(lambda: op(x, scale))
    assert out.shape == x.shape and out.dtype == x.dtype
    assert peak <= bound, f"native Hadamard peak {peak:.2f} MiB exceeds {bound:.2f} MiB"
