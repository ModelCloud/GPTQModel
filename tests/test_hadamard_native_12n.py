# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the native CUDA fast_hadamard_transform_12N kernel."""

import math

import pytest
import torch

from tests.accelerator_gates import requires_nvidia_cuda


# Symmetric order-12 Hadamard matrix implemented by
# fast_hadamard_transform_12N (see fast_hadamard_transform_special.h).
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


def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Unnormalized Sylvester Walsh-Hadamard transform along the last axis."""
    width = x.shape[-1]
    assert width > 0 and width & (width - 1) == 0
    values = x.reshape(-1, width).clone()
    step = 1
    while step < width:
        values = values.reshape(-1, width // (2 * step), 2, step)
        even = values[:, :, 0, :]
        odd = values[:, :, 1, :]
        values = torch.stack((even + odd, even - odd), dim=2).reshape(-1, width)
        step *= 2
    return values.reshape(x.shape)


def _walsh_12n_reference(x: torch.Tensor, scale: float) -> torch.Tensor:
    batch, width = x.shape
    assert width % 12 == 0
    inner = width // 12
    values = x.detach().cpu().double().reshape(batch, 12, inner)
    transformed = torch.einsum("kc,bcn->bkn", _HADAMARD_12, values)
    transformed = _fwht(transformed)
    return (transformed.reshape(batch, width) * float(scale)).to(x.dtype)


@pytest.mark.cuda
@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_native_hadamard_12n_bf16_matches_walsh_reference(batch):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16 support")

    from gptqmodel.utils.hadamard import hadamard_available, hadamard_op

    assert hadamard_available(), "native Hadamard kernel must build for this CUDA test"

    width = 12 * 1024
    scale = 1.0 / math.sqrt(width)
    torch.manual_seed(20261215)
    x = torch.randn(batch, width, dtype=torch.float32).to(device="cuda", dtype=torch.bfloat16)

    actual = hadamard_op("fast_hadamard_transform_12N")(x, scale)
    expected = _walsh_12n_reference(x, scale)

    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.cpu().float(), expected.float(), rtol=2e-2, atol=2e-2)
