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
    if not supported_device(torch.empty(0, device=device), kernel="qr"):
        pytest.skip("native QR requires RTX 4090, RTX 5090, or Radeon AI PRO R9700")
    return device


def _relative_error(actual, reference):
    return (actual - reference).norm() / reference.norm()


def _canonicalize(q, r):
    diagonal = r.diagonal(dim1=-2, dim2=-1)
    signs = torch.where(diagonal < 0, -1.0, 1.0)
    return q * signs.unsqueeze(-2), r * signs.unsqueeze(-1)


def _check_factors(matrix, q, r, tolerance, *, mode="reduced"):
    assert q.device == r.device == matrix.device
    assert q.dtype == r.dtype == matrix.dtype
    rows, columns = matrix.shape[-2:]
    q_columns = rows if mode == "complete" else min(rows, columns)
    assert q.shape == (*matrix.shape[:-2], rows, q_columns)
    assert r.shape == (*matrix.shape[:-2], q_columns, columns)
    assert torch.count_nonzero(torch.tril(r, diagonal=-1)) == 0

    # Widen on CPU before computing residuals so the oracle does not use the
    # target device's lower-precision matrix-multiply settings.
    q_wide, r_wide, original = (value.double().cpu() for value in (q, r, matrix))
    identity = torch.eye(q_columns, dtype=torch.float64).expand(*matrix.shape[:-2], q_columns, q_columns)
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


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize(
    "shape,mode",
    [
        ((8, 2, 32), "reduced"),
        ((2, 4, 31, 63), "complete"),
        ((16, 33, 127), "reduced"),
        ((32, 64, 128), "complete"),
        ((8, 33, 16), "complete"),
        ((32, 128, 64), "complete"),
    ],
)
def test_qr_rectangular_dispatch_and_torch_factors(gpu_device, shape, mode, dtype, tolerance):
    generator = torch.Generator().manual_seed(562)
    matrix = torch.randn(shape, generator=generator, dtype=dtype)
    source = matrix.to(gpu_device)
    native = try_gpu("qr", source, mode)
    assert native is not None
    factors = linalg_dispatch("qr", source, mode)
    _check_factors(source, *factors, tolerance, mode=mode)
    torch.testing.assert_close(source.cpu(), matrix, rtol=0, atol=0)

    # The leading basis has a unique sign-normalized QR for these full-rank
    # inputs. The extra complete-Q columns can be a different valid basis.
    reference = torch.linalg.qr(matrix.double(), mode="reduced")
    k = min(matrix.shape[-2:])
    q, r = _canonicalize(factors.Q[..., :k].double().cpu(), factors.R[..., :k, :].double().cpu())
    q_ref, r_ref = _canonicalize(*reference)
    assert _relative_error(q, q_ref) < tolerance * 10
    assert _relative_error(r, r_ref) < tolerance * 10


@pytest.mark.parametrize(
    "shape,mode",
    [
        ((0, 32, 64), "complete"),
        ((8, 0, 64), "reduced"),
        ((8, 32, 0), "complete"),
        ((7, 32, 64), "reduced"),
        ((33, 32, 64), "complete"),
        ((8, 30, 31), "reduced"),
        ((8, 32, 129), "complete"),
        ((8, 65, 128), "reduced"),
        ((8, 129, 32), "complete"),
        ((8, 32, 64), "r"),
    ],
)
def test_qr_rectangular_fallback_bounds(gpu_device, shape, mode):
    source = torch.randn(shape, device=gpu_device)
    assert try_gpu("qr", source, mode) is None
    torch.testing.assert_close(linalg_dispatch("qr", source, mode), torch.linalg.qr(source, mode))


def test_qr_rectangular_layouts(gpu_device):
    offset = torch.randn(8 * 31 * 64 + 1, device=gpu_device)[1:].view(8, 31, 64)
    factors = try_gpu("qr", offset)
    assert factors is not None
    _check_factors(offset, *factors, 1e-6)

    for source in (
        torch.randn(8, 64, 31, device=gpu_device).mT,
        torch.randn(8, 31, 65, device=gpu_device)[..., :64],
        torch.randn(1, 31, 64, device=gpu_device).expand(8, -1, -1),
    ):
        assert try_gpu("qr", source, "complete") is None
        torch.testing.assert_close(
            linalg_dispatch("qr", source, "complete"), torch.linalg.qr(source, "complete"),
        )


@pytest.mark.parametrize("shape", [(8, 31, 64), (8, 64, 128), (8, 65, 17)])
def test_qr_rectangular_complete_replays(gpu_device, shape):
    stream = torch.cuda.Stream(device=gpu_device)
    with torch.cuda.stream(stream):
        matrix = torch.randn(shape, device=gpu_device, dtype=torch.float64)
        assert try_gpu("qr", matrix, "complete") is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            factors = linalg_dispatch("qr", matrix, "complete")
        matrix.normal_()
        graph.replay()
        _check_factors(matrix, *factors, 1e-13, mode="complete")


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


@pytest.mark.parametrize("size", [160, 224, 320, 1024, 1280, 1792, 2048, 2304])
def test_blocked_qr_gpu_dispatch(gpu_device, size):
    generator = torch.Generator().manual_seed(91)
    matrix = torch.randn((size, size), generator=generator, dtype=torch.float64).to(gpu_device)
    eligible = torch.version.hip is not None or size <= 2048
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
    factor, triangular = load_kernel("qr", matrix.device).qr_blocked(matrix)
    _check_factors(matrix, factor, triangular, 1e-13)


def test_blocked_qr_peak_allocation(gpu_device):
    generator = torch.Generator().manual_seed(318)
    warmup = torch.randn((160, 160), generator=generator, dtype=torch.float64).to(gpu_device)
    qr(warmup)
    del warmup

    size = 1024
    matrix = torch.randn((size, size), generator=generator, dtype=torch.float64).to(gpu_device)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    q, r = qr(matrix)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del q, r, matrix
    torch.cuda.empty_cache()

    # The previous blocked solver held V and W for every panel plus a separate
    # copy of R (four full-size FP64 matrices). The panel reflectors now live in
    # work, work becomes R in place, and only one panel's WY update is resident
    # beside the Q and R outputs (two matrices plus a small panel scratch).
    assert peak < 2 * size * size * 8 + 2 * 1024 * 1024


@pytest.mark.parametrize("shape,mode", [((17, 9), "reduced"), ((8, 31, 64), "complete")])
def test_qr_out_and_positional_mode(gpu_device, shape, mode):
    matrix = torch.randn(shape, generator=torch.Generator().manual_seed(246), dtype=torch.float64).to(gpu_device)
    rows, columns = shape[-2:]
    q_columns = rows if mode == "complete" else min(rows, columns)
    q_out = matrix.new_empty((*shape[:-1], q_columns))
    r_out = matrix.new_empty((*shape[:-2], q_columns, columns))
    assert try_gpu("qr", matrix, mode, out=(q_out, r_out)) is None
    factors = linalg_dispatch("qr", matrix, mode=mode, out=(q_out, r_out))
    assert factors.Q is q_out and factors.R is r_out
    _check_factors(matrix, q_out, r_out, 1e-13, mode=mode)

    native = try_gpu("qr", matrix, mode, out=None)
    assert native is not None
    _check_factors(matrix, *native, 1e-13, mode=mode)


def test_qr_uses_input_device_in_mixed_cuda_process(gpu_device):
    if torch.version.hip:
        pytest.skip("requires both CUDA targets")
    devices = {torch.cuda.get_device_capability(index): index for index in range(torch.cuda.device_count())}
    if (8, 9) not in devices or (12, 0) not in devices:
        pytest.skip("requires an RTX 4090 and RTX 5090")
    generator = torch.Generator().manual_seed(974)
    for shape, mode in (((3, 384, 32), "reduced"), ((192, 192), "reduced"), ((8, 31, 64), "complete")):
        source = torch.randn(shape, generator=generator, dtype=torch.float64)
        for target, current in [((12, 0), (8, 9)), ((8, 9), (12, 0))]:
            matrix = source.to(torch.device("cuda", devices[target]))
            with torch.cuda.device(devices[current]):
                result = try_gpu("qr", matrix, mode)
                assert result is not None
                assert torch.cuda.current_device() == devices[current]
            _check_factors(matrix, *result, 1e-13, mode=mode)


def _check_normalized_factors(matrix, q, r, tolerance):
    assert q.device == r.device == matrix.device
    assert q.dtype == r.dtype == matrix.dtype
    assert torch.isfinite(q).all() and torch.isfinite(r).all()
    assert torch.count_nonzero(torch.tril(r, diagonal=-1)) == 0

    q_wide, r_wide, original = (value.double().cpu() for value in (q, r, matrix))
    col_scales = original.abs().amax(dim=-2, keepdim=True).clamp_min(1.0)
    identity = torch.eye(matrix.shape[-1], dtype=torch.float64).expand_as(r_wide)
    assert _relative_error(q_wide @ (r_wide / col_scales), original / col_scales) < tolerance
    assert _relative_error(q_wide.mT @ q_wide, identity) < tolerance


@pytest.mark.parametrize("dtype,exponent,tolerance", [
    (torch.float32, 127, 1e-6),
    (torch.float64, 1023, 1e-13),
])
def test_qr_extreme_householder_update(gpu_device, dtype, exponent, tolerance):
    large = 2.0 ** exponent
    matrix = torch.tensor([[0.0, large], [1.0, large]], dtype=dtype, device=gpu_device)
    assert qr_supported(matrix)
    q, r = qr(matrix)
    _check_normalized_factors(matrix, q, r, tolerance)

    ref_q, ref_r = torch.linalg.qr(torch.tensor([[0.0, 1.0], [1.0, 1.0]], dtype=torch.float64))
    q_canon, r_canon = _canonicalize(q.double().cpu(), r.double().cpu())
    ref_q, ref_r = _canonicalize(ref_q, ref_r)
    col_scales = torch.tensor([[1.0, large]], dtype=torch.float64)
    assert _relative_error(q_canon, ref_q) < tolerance * 10
    assert _relative_error(r_canon / col_scales, ref_r) < tolerance * 10

    # Also verify a 3x3 case where dot is finite but tau * dot overflows.
    triple = torch.tensor([
        [0.0, large, large],
        [1.0, large, 0.0],
        [0.0, large, large],
    ], dtype=dtype, device=gpu_device)
    assert qr_supported(triple)
    _check_normalized_factors(triple, *qr(triple), tolerance)


@pytest.mark.parametrize("order", [160, 224])
def test_blocked_qr_extreme_householder_update(gpu_device, order):
    large = 2.0 ** 1023
    matrix = torch.eye(order, dtype=torch.float64, device=gpu_device)
    matrix[0, 0], matrix[1, 0] = 0.0, 1.0
    matrix[0, 1], matrix[1, 1] = large, large
    matrix[0, 16], matrix[1, 16] = large, large
    matrix[16, 16], matrix[17, 16] = 0.0, 1.0
    matrix[16, 17], matrix[17, 17] = large, large
    matrix[16, 40], matrix[17, 40] = large, large
    assert qr_supported(matrix)
    _check_normalized_factors(matrix, *qr(matrix), 1e-13)
