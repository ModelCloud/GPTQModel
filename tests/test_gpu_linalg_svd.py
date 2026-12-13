# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_svd
from gptqmodel_torch.linalg._gpu_bridge import supported_device


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("Needs an RTX 4090 or Radeon AI PRO R9700")
    current = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty(0, device=current)):
        pytest.skip("Needs an RTX 4090 or Radeon AI PRO R9700")
    return current


def _check_factors(matrix, result):
    u, s, vh = (tensor.cpu().double() for tensor in result)
    matrix = matrix.cpu().double()
    _, expected_s, _ = torch.linalg.svd(matrix, full_matrices=False)
    eye = torch.eye(s.size(-1), dtype=torch.float64).expand_as(vh @ vh.mT)
    torch.testing.assert_close(u.mT @ u, eye, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(vh @ vh.mT, eye, atol=1e-6, rtol=1e-6)
    denom = max(torch.linalg.vector_norm(matrix), torch.finfo(torch.float64).tiny)
    assert torch.linalg.vector_norm((u * s.unsqueeze(-2)) @ vh - matrix) / denom <= 1e-6
    assert torch.linalg.vector_norm(s - expected_s) / denom <= 1e-6
    assert (s[..., 1:] <= s[..., :-1]).all()
    assert (s >= 0).all()


@pytest.mark.parametrize("shape", [(4, 3), (4, 8), (7, 8), (8, 8), (2, 6, 16, 48), (16, 32, 64), (32, 64, 32), (8, 64, 64), (16, 96, 96), (32, 128, 128)])
def test_svd_factors(device, shape):
    generator = torch.Generator().manual_seed(71)
    matrix = torch.randn(shape, generator=generator).to(device)
    _check_factors(matrix, _gpu_svd.svd(matrix, full_matrices=False))


def test_svd_nullspace_and_nondefault_stream(device):
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        matrix = torch.zeros((2, 3, 8, 8), device=device)
        matrix[0, 0, :3, :3] = torch.tensor([[1, 2, 3], [4, 8, 9], [1, 2, 3]], device=device)
        matrix[0, 1, 0, 4] = 1e-35
        matrix[1, 1, 3, 7] = 1e32
        result = _gpu_svd.svd(matrix)
    stream.synchronize()
    _check_factors(matrix, result)


def test_svd_nonfinite_raises(device):
    matrix = torch.eye(4, device=device)
    matrix[0, 0] = float("nan")
    with pytest.raises(torch.linalg.LinAlgError, match="non-finite"):
        _gpu_svd.svd(matrix)


def test_svd_rejects_unsupported_and_keeps_empty_batch_shape(device):
    for matrix in (
        torch.eye(4),
        torch.eye(4, device=device, dtype=torch.float64),
        torch.eye(4, device=device, requires_grad=True),
        torch.eye(4, device=device).mT,
        torch.empty((0, 8), device=device),
        torch.empty((8, 4), device=device),  # full rectangular factors
    ):
        assert not _gpu_svd.svd_supported(matrix)
        with pytest.raises(ValueError, match="Unsupported"):
            _gpu_svd.svd(matrix)

    matrix = torch.empty((0, 8, 4), device=device)
    result = _gpu_svd.svd(matrix, full_matrices=False)
    torch.testing.assert_close(result, torch.linalg.svd(matrix, full_matrices=False))
