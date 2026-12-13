# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg._gpu_bridge import load_kernel, supported_device
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu
from gptqmodel_torch.linalg._gpu_qr import qr, qr_supported


@pytest.fixture
def gpu_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm is required")
    device = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty(0, device=device)):
        pytest.skip("native QR requires a validated RTX 4090 or Radeon AI PRO R9700")
    return device


def _relative_error(actual, reference):
    return (actual - reference).norm() / reference.norm()


def _canonicalize(q, r):
    diagonal = r.diagonal(dim1=-2, dim2=-1)
    signs = torch.where(diagonal < 0, -1.0, 1.0)
    return q * signs.unsqueeze(-2), r * signs.unsqueeze(-1)


def _check_factors(matrix, q, r, tolerance):
    assert q.device == r.device == matrix.device
    assert q.dtype == r.dtype == matrix.dtype
    assert q.shape == matrix.shape
    assert r.shape == (*matrix.shape[:-2], matrix.shape[-1], matrix.shape[-1])
    assert torch.count_nonzero(torch.tril(r, diagonal=-1)) == 0

    # Widen on CPU before computing residuals so the oracle does not use the
    # target device's lower-precision matrix-multiply settings.
    q_wide, r_wide, original = (value.double().cpu() for value in (q, r, matrix))
    identity = torch.eye(matrix.shape[-1], dtype=torch.float64).expand_as(r_wide)
    assert _relative_error(q_wide @ r_wide, original) < tolerance
    assert _relative_error(q_wide.mT @ q_wide, identity) < tolerance


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize(
    "shape",
    [(4, 4), (2, 3, 31, 19), (48, 16), (8, 64, 64), (64, 48),
     (2, 96, 48), (8, 128, 128), (4, 191, 64), (8, 256, 256),
     (257, 7), (3, 336, 32), (4, 479, 48), (8, 512, 64)],
)
def test_qr_reconstructs_and_matches_torch(gpu_device, dtype, tolerance, shape):
    generator = torch.Generator().manual_seed(42)
    matrix = torch.randn(shape, generator=generator, dtype=dtype).to(gpu_device)
    original = matrix.clone()
    assert qr_supported(matrix)
    factors = qr(matrix)
    q, r = factors.Q, factors.R
    torch.testing.assert_close(matrix, original, rtol=0, atol=0)
    _check_factors(matrix, q, r, tolerance)

    reference_q, reference_r = torch.linalg.qr(original.double().cpu())
    q, r = _canonicalize(q.double().cpu(), r.double().cpu())
    reference_q, reference_r = _canonicalize(reference_q, reference_r)
    # Near singular inputs can rotate the basis inside the null space. The
    # unbiased Gaussian fixtures here are full rank, so compare both factors.
    assert _relative_error(q, reference_q) < tolerance * 10
    assert _relative_error(r, reference_r) < tolerance * 10


@pytest.mark.parametrize("scale", [1e-26, 1e26])
def test_qr_scaled_rank_deficient_input(gpu_device, scale):
    generator = torch.Generator().manual_seed(35)
    matrix = torch.randn((40, 24), generator=generator)
    matrix[:, 0] = 0
    matrix[:, 1] = matrix[:, 2]
    matrix = (matrix * scale).to(gpu_device)
    _check_factors(matrix, *qr(matrix), 1e-6)


def test_qr_preserves_triangular_identity_reflectors(gpu_device):
    matrix = torch.tensor([[-2.0, 3.0, -4.0], [0.0, 0.0, 8.0], [0.0, 0.0, -9.0]], device=gpu_device)
    q, r = qr(matrix)
    torch.testing.assert_close(q, torch.eye(3, device=gpu_device), rtol=0, atol=0)
    torch.testing.assert_close(r, matrix, rtol=0, atol=0)


def test_qr_rejects_unsupported_metadata(gpu_device):
    matrix = torch.empty(16, 16, device=gpu_device)
    for unsupported in (matrix.cpu(), matrix.to(torch.float16), matrix.mT, matrix[:0], matrix[:8],
                        matrix.unsqueeze(0)[:0], torch.empty(513, 16, device=gpu_device),
                        torch.empty(257, 65, device=gpu_device), torch._neg_view(matrix)):
        assert not qr_supported(unsupported)
        with pytest.raises(ValueError, match="Native QR"):
            qr(unsupported)
    for mode in ("complete", "r", "invalid"):
        assert not qr_supported(matrix, mode=mode)

    matrix.requires_grad_()
    assert not qr_supported(matrix)
    with torch.no_grad():
        assert qr_supported(matrix)
    matrix = matrix.detach()
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(matrix, torch.ones_like(matrix))
        assert not qr_supported(dual)


@pytest.mark.parametrize("shape,dtype", [((8, 64, 64), torch.float32), ((224, 224), torch.float64)])
def test_qr_replays_with_changed_input(gpu_device, shape, dtype):
    stream = torch.cuda.Stream(device=gpu_device)
    with torch.cuda.stream(stream):
        matrix = torch.randn(shape, dtype=dtype, device=gpu_device)
        qr(matrix)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            q, r = qr(matrix)
        matrix.normal_()
        graph.replay()
        _check_factors(matrix, q, r, 1e-6 if dtype == torch.float32 else 1e-13)


@pytest.mark.parametrize("size", [224, 320, 1024, 1280, 1792, 2048, 2304])
def test_blocked_qr_gpu_dispatch(gpu_device, size):
    generator = torch.Generator().manual_seed(91)
    matrix = torch.randn((size, size), generator=generator, dtype=torch.float64).to(gpu_device)
    eligible = torch.version.hip is not None or size <= 1280
    assert qr_supported(matrix) is eligible
    assert (try_gpu("qr", matrix) is not None) is eligible
    q, r = linalg_dispatch("qr", matrix)
    _check_factors(matrix, q, r, 1e-13)


@pytest.mark.parametrize("rank_deficient", [False, True])
def test_blocked_qr_ill_conditioned(gpu_device, rank_deficient):
    generator = torch.Generator().manual_seed(21)
    left, _ = torch.linalg.qr(torch.randn((256, 256), generator=generator, dtype=torch.float64))
    right, _ = torch.linalg.qr(torch.randn((256, 256), generator=generator, dtype=torch.float64))
    singular_values = torch.logspace(0, -12, 256, dtype=torch.float64)
    if rank_deficient:
        singular_values[192:] = 0
    matrix = ((left * singular_values) @ right.T).to(gpu_device)
    original = matrix.clone()
    assert qr_supported(matrix)
    _check_factors(matrix, *qr(matrix), 1e-13)
    torch.testing.assert_close(matrix, original, rtol=0, atol=0)



@pytest.mark.parametrize("size", [203, 333])
def test_blocked_qr_handles_a_partial_last_panel(gpu_device, size):
    generator = torch.Generator().manual_seed(198)
    matrix = torch.randn((size, size), generator=generator, dtype=torch.float64).to(gpu_device)
    factor, triangular = load_kernel("qr").qr_blocked(matrix)
    _check_factors(matrix, factor, triangular, 1e-13)
