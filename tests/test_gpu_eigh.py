# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg._gpu_bridge import supported_device
from gptqmodel_torch.linalg._gpu_eigh import eigh, eigh_supported


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    device = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty((), device=device)):
        pytest.skip("requires an RTX 4090 or Radeon AI PRO R9700")
    return device


def _shape_limit(dtype):
    return 32 if torch.version.hip else 16 if dtype == torch.float64 else 4


def test_eigh_cpu_stays_on_torch():
    matrix = torch.eye(4)
    assert not eigh_supported(matrix)
    with pytest.raises(ValueError):
        eigh(matrix)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_eigh_envelope(gpu, dtype):
    limit = _shape_limit(dtype)
    assert eigh_supported(torch.empty((limit, limit), dtype=dtype, device=gpu))
    assert not eigh_supported(torch.empty((limit + 1, limit + 1), dtype=dtype, device=gpu))
    assert not eigh_supported(torch.empty((0, 0), dtype=dtype, device=gpu))
    assert not eigh_supported(torch.empty((1, 4, 4), dtype=dtype, device=gpu))
    assert not eigh_supported(torch.empty((4, 4), dtype=torch.complex64, device=gpu))
    assert not eigh_supported(torch.empty((4, 4), dtype=dtype, device=gpu), UPLO="X")
    matrix = torch.empty((4, 4), dtype=dtype, device=gpu, requires_grad=True)
    assert not eigh_supported(matrix)
    with torch.no_grad():
        assert eigh_supported(matrix)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("uplo", ["L", "U"])
@pytest.mark.parametrize("edge", ["odd", "maximum"])
def test_eigh_triangle_reconstruction(gpu, dtype, uplo, edge, monkeypatch):
    rows = _shape_limit(dtype) - (edge == "odd")
    generator = torch.Generator().manual_seed(91)
    orthogonal, _ = torch.linalg.qr(torch.randn(rows, rows, dtype=torch.float64, generator=generator))
    # Include a repeated eigenvalue and a small positive eigenvalue.
    spectrum = torch.linspace(-1, 1, rows, dtype=torch.float64)
    spectrum[:2] = -1
    spectrum[2] = 1e-8
    symmetric = ((orthogonal * spectrum) @ orthogonal.T).to(dtype)
    if uplo == "L":
        triangle = symmetric.tril() + torch.full_like(symmetric, float("nan")).triu(1)
    else:
        triangle = symmetric.triu() + torch.full_like(symmetric, float("nan")).tril(-1)
    expected_values = torch.linalg.eigh(triangle.double(), UPLO=uplo).eigenvalues
    stream = torch.cuda.Stream(device=gpu)
    with torch.cuda.stream(stream):
        input_view = torch.empty((rows * 2, rows * 3), dtype=dtype, device=gpu)[::2, ::3]
        input_view.copy_(triangle)

        def unexpected_fallback(*args, **kwargs):
            pytest.fail("eigh left the native path for a finite supported input")

        monkeypatch.setattr(torch.linalg, "eigh", unexpected_fallback)
        result = eigh(input_view, UPLO=uplo)
        values = result.eigenvalues.cpu().double()
        vectors = result.eigenvectors.cpu().double()
        torch.testing.assert_close(input_view.cpu(), triangle, rtol=0, atol=0, equal_nan=True)

    assert result.eigenvalues.dtype == result.eigenvectors.dtype == dtype
    assert result.eigenvalues.device == result.eigenvectors.device == gpu
    assert result.eigenvectors.stride() == (1, rows)
    assert torch.all(values[1:] >= values[:-1])
    atol = 3e-7 if dtype == torch.float32 else 1e-12
    assert (values - expected_values).norm() <= atol * expected_values.norm()
    assert ((vectors * values) @ vectors.T - symmetric).norm() <= atol * symmetric.norm()
    assert (vectors.T @ vectors - torch.eye(rows)).norm() <= atol * rows**0.5


def test_eigh_stably_orders_tied_diagonal(gpu):
    matrix = torch.diag(torch.tensor([2, -1, -1, 0], dtype=torch.float64, device=gpu))
    values, vectors = eigh(matrix)
    assert torch.equal(values.cpu(), torch.tensor([-1, -1, 0, 2], dtype=matrix.dtype))
    assert torch.equal(vectors.cpu(), torch.eye(4, dtype=matrix.dtype)[:, [1, 2, 3, 0]])


def test_eigh_nonfinite_status_uses_torch(gpu, monkeypatch):
    matrix = torch.tensor([[1.0, 0.0], [float("nan"), 1.0]], device=gpu)
    expected = object()

    def torch_eigh(operand, *, UPLO):
        assert operand is matrix
        assert UPLO == "L"
        return expected

    monkeypatch.setattr(torch.linalg, "eigh", torch_eigh)
    assert eigh(matrix) is expected


@pytest.mark.parametrize("scale", [2.0**-510, 2.0**510])
def test_eigh_scales_the_rotation_without_rescaling_the_spectrum(gpu, scale, monkeypatch):
    source = torch.tensor([[1, 1], [1, -1]], dtype=torch.float64)
    expected = torch.linalg.eigvalsh(source)

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("extreme finite values should converge in the native solver")

    monkeypatch.setattr(torch.linalg, "eigh", unexpected_fallback)
    values, vectors = eigh(source.to(gpu) * scale)
    scaled_values = values.cpu() / scale
    vectors = vectors.cpu()
    torch.testing.assert_close(scaled_values, expected, rtol=1e-14, atol=0)
    torch.testing.assert_close((vectors * scaled_values) @ vectors.T, source, rtol=1e-14, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("diagonal", [256.0, 1024.0, 2048.0])
def test_eigh_keeps_small_eigenvalue_of_unbalanced_pair(gpu, dtype, diagonal, monkeypatch):
    source = torch.tensor([[2.0**120, 2.0**65], [2.0**65, diagonal]], dtype=torch.float64)
    # det(A) / lambda_max rounds to diagonal - 1024 in FP64.
    expected = torch.linalg.eigvalsh(source)
    assert expected[0].item() == diagonal - 1024.0

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("the ill-scaled finite input must stay on the native path")

    monkeypatch.setattr(torch.linalg, "eigh", unexpected_fallback)
    values, vectors = eigh(source.to(device=gpu, dtype=dtype))
    torch.testing.assert_close(values.cpu().double(), expected, rtol=0, atol=0)
    # The diagonal-dominant matrix makes the valid rotation tiny but exact;
    # even a small sine is significant for the off-diagonal residual.
    assert vectors[0, 0].abs().item() == 2.0**-55
