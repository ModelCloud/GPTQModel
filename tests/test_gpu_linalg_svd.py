# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_svd
from gptqmodel_torch.linalg._gpu_bridge import _device_target
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("Needs a GPU with native SVD support")
    current = torch.device("cuda", torch.cuda.current_device())
    if _device_target(current) is None:
        pytest.skip("Needs an RTX 4090, RTX 5090, or Radeon AI PRO R9700")
    return current


def _check_factors(matrix, result, tolerance=1e-6):
    u, s, vh = (tensor.cpu().double() for tensor in result)
    matrix = matrix.cpu().double()
    _, expected_s, _ = torch.linalg.svd(matrix, full_matrices=False)
    eye = torch.eye(s.size(-1), dtype=torch.float64).expand_as(vh @ vh.mT)
    torch.testing.assert_close(u.mT @ u, eye, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(vh @ vh.mT, eye, atol=tolerance, rtol=tolerance)
    denom = max(torch.linalg.vector_norm(matrix), torch.finfo(torch.float64).tiny)
    assert torch.linalg.vector_norm((u * s.unsqueeze(-2)) @ vh - matrix) / denom <= tolerance
    assert torch.linalg.vector_norm(s - expected_s) / denom <= tolerance
    assert (s[..., 1:] <= s[..., :-1]).all()
    assert (s >= 0).all()


def _peak_allocated_delta(call):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return peak, result


def _svd_peak(device, shape):
    matrix = torch.randn(shape, device=device)
    assert _gpu_svd.svd_supported(matrix, full_matrices=False)

    def call():
        return _gpu_svd.svd(matrix, full_matrices=False)

    peak, result = _peak_allocated_delta(call)
    assert result[0].device == device
    return peak


def test_large_batch_jacobi_workspace_is_bounded(device):
    _gpu_svd.svd(torch.randn((12, 64, 64), device=device), full_matrices=False)
    small = _svd_peak(device, (1024, 128, 64))
    large = _svd_peak(device, (2048, 128, 64))

    # Per-matrix outputs for 128x64 are u: 128x64, s: 64 and vh: 64x64.
    output_growth = 1024 * (128 * 64 + 64 + 64 * 64) * torch.finfo(torch.float32).bits // 8
    assert large - small <= output_growth + 8 * 1024 * 1024, (
        f"Jacobi SVD workspace grew by {(large - small) / 1024 / 1024:.2f} MiB "
        f"when only {output_growth / 1024 / 1024:.2f} MiB of outputs were added"
    )


def test_shared_column_workspace_bounds_large_square_batches(device):
    if torch.version.hip is not None:
        pytest.skip("CUDA opt-in shared placement only")
    shape = (512, 128, 128)
    matrix = torch.randn(shape, device=device, generator=torch.Generator(device=device).manual_seed(347))
    assert _gpu_svd.svd_supported(matrix, full_matrices=False)

    peak, result = _peak_allocated_delta(lambda: _gpu_svd.svd(matrix, full_matrices=False))
    returned = sum(tensor.untyped_storage().nbytes() for tensor in result)
    allowance = 30 * 1024 * 1024
    assert peak <= returned + allowance, (
        f"Jacobi SVD peak {peak / 1024 / 1024:.2f} MiB exceeded outputs "
        f"{returned / 1024 / 1024:.2f} MiB plus {allowance / 1024 / 1024:.2f} MiB"
    )


def test_large_batch_pinv_matches_fp64_oracle(device):
    generator = torch.Generator(device=device).manual_seed(223)
    matrix = torch.randn((1024, 128, 64), device=device, generator=generator)
    assert _gpu_svd.pinv_supported(matrix)
    actual = _gpu_svd.pinv(matrix)
    cutoff = max(matrix.shape[-2:]) * torch.finfo(matrix.dtype).eps
    reference = torch.linalg.pinv(matrix[:8].double(), rtol=cutoff)
    error = torch.linalg.vector_norm(actual[:8].double() - reference)
    assert error <= 1e-6 * torch.linalg.vector_norm(reference)


@pytest.mark.parametrize("shape", [(4, 3), (4, 8), (7, 8), (8, 8), (2, 6, 16, 48), (16, 32, 64), (32, 64, 32), (12, 64, 64), (16, 96, 96), (32, 128, 128)])
def test_svd_factors(device, shape):
    generator = torch.Generator().manual_seed(71)
    matrix = torch.randn(shape, generator=generator).to(device)
    _check_factors(matrix, _gpu_svd.svd(matrix, full_matrices=False))


@pytest.mark.parametrize(
    "shape", [(8, 8), (4, 64, 32), (12, 64, 64), (16, 96, 96), (8, 128, 64), (32, 64, 32)]
)
def test_svd_fp64_factors(device, shape):
    generator = torch.Generator().manual_seed(193)
    matrix = torch.randn(shape, generator=generator, dtype=torch.float64).to(device)
    assert try_gpu("svd", matrix, full_matrices=False) is not None
    result = _gpu_svd.svd(matrix, full_matrices=False)
    assert result[0].dtype == torch.float64
    _check_factors(matrix, result, tolerance=1e-10)


@pytest.mark.parametrize("shape", [(8, 8), (4, 64, 32), (16, 48, 48)])
def test_pinv_fp64_factors(device, shape):
    generator = torch.Generator().manual_seed(197)
    matrix = torch.randn(shape, generator=generator, dtype=torch.float64).to(device)
    assert try_gpu("pinv", matrix) is not None
    result = _gpu_svd.pinv(matrix)
    assert result.dtype == torch.float64
    torch.testing.assert_close(result, torch.linalg.pinv(matrix), rtol=1e-10, atol=1e-10)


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


@pytest.mark.parametrize("batch", [128, 129])
@pytest.mark.parametrize("op", ["svd", "pinv"])
def test_jacobi_status_checks_the_last_batch_entry(device, batch, op):
    matrix = torch.eye(8, device=device).repeat(batch, 1, 1)
    native = getattr(_gpu_svd, op)
    assert torch.isfinite(native(matrix)[0]).all()
    matrix[-1, 0, 0] = float("inf")
    with pytest.raises(torch.linalg.LinAlgError, match="non-finite"):
        native(matrix)


def test_svd_rejects_unsupported_and_keeps_empty_batch_shape(device):
    for matrix in (
        torch.eye(4),
        torch.eye(4, device=device, dtype=torch.float16),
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


@pytest.mark.parametrize("shape", [(8, 8), (4, 8), (8, 4), (12, 64, 64), (16, 64, 32)])
@pytest.mark.parametrize("rank_deficient", [False, True])
def test_pinv_factors(device, shape, rank_deficient):
    generator = torch.Generator().manual_seed(81)
    matrix = torch.randn(shape, generator=generator)
    if rank_deficient:
        matrix[..., :, -1] = matrix[..., :, 0] * 2.0
        if shape[-1] > shape[-2]:
            matrix[..., :-1, :] = matrix[..., -1:, :]
    actual = _gpu_svd.pinv(matrix.to(device)).cpu().double()
    source = matrix.double()
    cutoff = max(matrix.shape[-2:]) * torch.finfo(matrix.dtype).eps
    reference = torch.linalg.pinv(source, rtol=cutoff)
    assert torch.linalg.vector_norm(actual - reference) / torch.linalg.vector_norm(reference) < 1e-6
    # Ill-conditioned matrices can amplify the final FP32 rounding of A+.
    rounded_reference = reference.to(matrix.dtype).double()
    rounded_error = torch.linalg.vector_norm(source @ rounded_reference @ source - source)
    actual_error = torch.linalg.vector_norm(source @ actual @ source - source)
    assert actual_error <= rounded_error + 1e-6 * torch.linalg.vector_norm(source)


@pytest.mark.parametrize("tolerances", [{}, {"rtol": 0.01}, {"atol": 0.002}, {"atol": 0.002, "rtol": 0.1}])
def test_pinv_scalar_tolerances(device, tolerances):
    matrix = torch.diag(torch.tensor([1.0, 0.2, 0.001, 2.0**-22, 0.0], device=device))
    expected = torch.linalg.pinv(matrix, **tolerances)
    torch.testing.assert_close(_gpu_svd.pinv(matrix, **tolerances), expected, atol=1e-6, rtol=1e-6)


def test_pinv_positive_atol_disables_default_rtol(device):
    matrix = torch.diag(torch.tensor([1.0, 2.0**-23, 0.0, 0.0, 0.0], device=device))
    # Use a positive absolute tolerance far enough below the active reciprocal.
    # Near the rank boundary the dispatcher must obtain torch's own rank result.
    assert _gpu_svd.pinv_supported(matrix, atol=1e-10)
    with pytest.raises(torch.linalg.LinAlgError):
        _gpu_svd.pinv(matrix, atol=1e-10)
    expected = torch.linalg.pinv(matrix, atol=1e-10)
    assert expected[1, 1] > 0
    torch.testing.assert_close(linalg_dispatch("pinv", matrix, atol=1e-10), expected)


def test_pinv_unsupported_and_empty_batch(device):
    matrix = torch.eye(4, device=device)
    for options in ({"hermitian": True}, {"atol": torch.tensor(0.1)}, {"rtol": -1.0}):
        assert not _gpu_svd.pinv_supported(matrix, **options)
        with pytest.raises(ValueError, match="Unsupported"):
            _gpu_svd.pinv(matrix, **options)
    empty = torch.empty((0, 8, 4), device=device)
    torch.testing.assert_close(_gpu_svd.pinv(empty), torch.linalg.pinv(empty))


@pytest.mark.parametrize(
    "shape", [(33, 3), (3, 13, 67), (2, 2, 111, 16), (7, 11, 128), (48, 16), (3, 24, 56), (4, 32, 96), (7, 128, 32)],
)
def test_small_batch_rectangular_dispatch_matches_wide_oracles(device, shape):
    generator = torch.Generator().manual_seed(625)
    matrix = torch.randn(shape, generator=generator)
    # Duplicating a row or column makes the smaller dimension rank deficient.
    if shape[-1] < shape[-2]:
        matrix[..., :, -1] = 2 * matrix[..., :, 0]
    else:
        matrix[..., -1, :] = 2 * matrix[..., 0, :]
    source = matrix.to(device)
    assert try_gpu("svd", source, full_matrices=False) is not None
    factors = linalg_dispatch("svd", source, full_matrices=False)
    _check_factors(matrix, factors)
    assert try_gpu("pinv", source) is not None
    inverse = linalg_dispatch("pinv", source)
    expected = torch.linalg.pinv(matrix.double(), rtol=max(shape[-2:]) * torch.finfo(matrix.dtype).eps)
    torch.testing.assert_close(inverse.cpu().double(), expected, rtol=1e-6, atol=1e-7)


def test_small_batch_rectangular_floor_and_full_matrix_fallback(device):
    matrix = torch.zeros((2, 128, 32), device=device)
    assert _gpu_svd.svd_supported(matrix, full_matrices=False) is bool(torch.version.hip)
    assert not _gpu_svd.svd_supported(matrix, full_matrices=True)
    assert not _gpu_svd.pinv_supported(matrix, hermitian=True)


@pytest.mark.parametrize("shape", [(18, 17), (4, 23, 12), (2, 4, 32, 32), (34, 17), (3, 22, 75), (7, 31, 127)])
def test_small_rocm_batches_dispatch_with_wide_oracles(device, shape):
    rng = torch.Generator().manual_seed(159)
    matrix = torch.randn(shape, generator=rng)
    matrix[..., -1] = 2 * matrix[..., 0]
    source = matrix.to(device)
    factors = try_gpu("svd", source, False)
    inverse = try_gpu("pinv", source)
    if torch.version.hip is None:
        assert factors is None and inverse is None
        return
    assert factors is not None and inverse is not None
    _check_factors(matrix, factors)
    threshold = max(shape[-2:]) * torch.finfo(matrix.dtype).eps
    expected = torch.linalg.pinv(matrix.double(), rtol=threshold)
    torch.testing.assert_close(inverse.cpu().double(), expected, atol=1e-7, rtol=1e-6)


def test_narrow_rectangular_dispatch_keeps_layout_and_batch_boundaries(device):
    generator = torch.Generator().manual_seed(177)
    contiguous = torch.randn((8, 33, 16), generator=generator).to(device)
    for source in (contiguous[:1], contiguous[:7], contiguous):
        assert try_gpu("svd", source, full_matrices=False) is not None
        assert try_gpu("pinv", source) is not None

    for source in (contiguous[:0], contiguous[:1].mT, contiguous[:1, :, ::2]):
        assert try_gpu("svd", source, full_matrices=False) is None
        assert try_gpu("pinv", source) is None
        torch.testing.assert_close(
            linalg_dispatch("svd", source, full_matrices=False),
            torch.linalg.svd(source, full_matrices=False),
        )
        torch.testing.assert_close(linalg_dispatch("pinv", source), torch.linalg.pinv(source))


def test_narrow_rectangular_pinv_uses_torch_near_the_cutoff(device):
    atol = 0.125
    just_above = torch.nextafter(torch.tensor(atol), torch.tensor(1.0))
    matrix = torch.zeros((33, 8))
    matrix[:8] = torch.diag(torch.tensor([1.0, 0.75, 0.5, 0.25, just_above.item(), atol, 0.0625, 0.0]))
    matrix = matrix.to(device)

    assert _gpu_svd.pinv_supported(matrix, atol=atol)
    with pytest.raises(torch.linalg.LinAlgError):
        _gpu_svd.pinv(matrix, atol=atol)
    assert try_gpu("pinv", matrix, atol=atol) is None
    expected = torch.linalg.pinv(matrix, atol=atol)
    assert expected[4, 4] > 0 and expected[5, 5] == 0
    torch.testing.assert_close(linalg_dispatch("pinv", matrix, atol=atol), expected, atol=0, rtol=0)


@pytest.mark.parametrize("shape", [(137, 12), (3, 16, 207), (7, 239, 24), (8, 32, 256)])
def test_long_rectangular_dispatch_with_rank_deficiency(device, shape):
    rng = torch.Generator().manual_seed(149)
    matrix = torch.randn(shape, generator=rng)
    oriented = matrix if matrix.shape[-2] > matrix.shape[-1] else matrix.mT
    oriented[..., :, -1] = 2 * oriented[..., :, 0]
    source = matrix.to(device)
    result = try_gpu("svd", source, full_matrices=False)
    assert result is not None
    _check_factors(matrix, result)
    inverse = try_gpu("pinv", source)
    assert inverse is not None
    threshold = max(shape[-2:]) * torch.finfo(matrix.dtype).eps
    expected = torch.linalg.pinv(matrix.double(), rtol=threshold)
    torch.testing.assert_close(inverse.cpu().double(), expected, atol=1e-7, rtol=1e-6)
    assert not _gpu_svd.svd_supported(source, full_matrices=True)


def test_blackwell_long_rectangular_batch_floors(device):
    if _device_target(device) != "sm_120":
        pytest.skip("RTX 5090 batch floors")
    wide = torch.empty((8, 32, 255), device=device)
    narrow = torch.empty((2, 224, 16), device=device)
    for below, eligible in ((wide[:7], wide), (narrow[0], narrow)):
        assert not _gpu_svd.svd_supported(below, full_matrices=False)
        assert _gpu_svd.svd_supported(eligible, full_matrices=False)


@pytest.mark.parametrize("order", [49, 56, 63, 64])
def test_square_jacobi_batch_floor(device, order):
    matrix = torch.empty((12, order, order), device=device)
    assert _gpu_svd.svd_supported(matrix, full_matrices=False)
    assert _gpu_svd.svd_supported(matrix[:11], full_matrices=False) is (torch.version.hip is not None)


@pytest.mark.parametrize("shape", [(3, 4, 64, 64), (2, 51, 16)])
def test_native_svd_and_pinv_on_noncurrent_device(device, shape):
    other = next((
        torch.device("cuda", index) for index in range(torch.cuda.device_count())
        if index != device.index
        and _device_target(torch.device("cuda", index)) is not None
    ), None)
    if other is None:
        pytest.skip("Needs a second GPU with native SVD support")

    stream = torch.cuda.Stream(device=other)
    generator = torch.Generator().manual_seed(687)
    matrix = torch.randn(shape, generator=generator)
    matrix += 16 * torch.eye(*shape[-2:])
    with torch.cuda.stream(stream):
        source = matrix.to(other)
        with torch.cuda.device(device):
            factors = try_gpu("svd", source, full_matrices=False)
            inverse = try_gpu("pinv", source)
            assert torch.cuda.current_device() == device.index
    stream.synchronize()

    assert factors is not None and all(factor.device == other for factor in factors)
    assert inverse is not None and inverse.device == other
    _check_factors(matrix, factors)
    threshold = max(shape[-2:]) * torch.finfo(matrix.dtype).eps
    torch.testing.assert_close(
        inverse.cpu().double(), torch.linalg.pinv(matrix.double(), rtol=threshold), rtol=1e-6, atol=1e-7,
    )


def test_native_svd_and_pinv_keep_torch_output_and_driver_options(device):
    matrix = torch.randn(8, 8, device=device)
    factors = try_gpu("svd", matrix, out=None, driver=None)
    assert factors is not None
    _check_factors(matrix, factors)
    assert try_gpu("pinv", matrix, out=None) is not None

    svd_out = tuple(torch.empty_like(factor) for factor in factors)
    assert try_gpu("svd", matrix, out=svd_out) is None
    actual = linalg_dispatch("svd", matrix, out=svd_out)
    assert all(factor is dest for factor, dest in zip(actual, svd_out))
    torch.testing.assert_close(tuple(actual), tuple(torch.linalg.svd(matrix)), rtol=0, atol=0)

    pinv_out = torch.empty_like(matrix)
    assert try_gpu("pinv", matrix, out=pinv_out) is None
    assert linalg_dispatch("pinv", matrix, out=pinv_out) is pinv_out
    torch.testing.assert_close(pinv_out, torch.linalg.pinv(matrix), atol=0, rtol=0)

    assert try_gpu("pinv", matrix, 0.2) is None
    assert try_gpu("pinv", matrix, rcond=0.2) is None
    torch.testing.assert_close(linalg_dispatch("pinv", matrix, rcond=0.2), torch.linalg.pinv(matrix, rtol=0.2))

    if torch.version.hip is None:
        assert try_gpu("svd", matrix, driver="gesvd") is None
        torch.testing.assert_close(
            linalg_dispatch("svd", matrix, driver="gesvd"), torch.linalg.svd(matrix, driver="gesvd"), rtol=0, atol=0,
        )
