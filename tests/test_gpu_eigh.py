# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_eigh as native_eigh
from gptqmodel_torch.linalg._gpu_bridge import supported_device
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu
from gptqmodel_torch.linalg._gpu_eigh import eigh, eigh_supported


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    device = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty((), device=device), kernel="eigh"):
        pytest.skip("requires an RTX 4090, RTX 5090, or Radeon AI PRO R9700")
    return device


def _shape_limit(dtype, batch=1):
    if dtype == torch.float64:
        if torch.version.hip:
            return 48
        if batch == 1:
            return 45 if torch.cuda.get_device_capability() == (12, 0) else 44
        return 38 if torch.cuda.get_device_capability() == (12, 0) else 36
    if torch.version.hip:
        return 48
    if torch.cuda.get_device_capability() == (12, 0):
        return 6 if batch == 1 else 2
    return 6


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
    for batch in (8, 15, 16, 31, 32):
        batched_limit = _shape_limit(dtype, batch=batch)
        assert eigh_supported(torch.empty((batch, batched_limit, batched_limit), dtype=dtype, device=gpu))
        assert not eigh_supported(torch.empty((batch, batched_limit + 1, batched_limit + 1), dtype=dtype, device=gpu))
    assert not eigh_supported(torch.empty((0, 0), dtype=dtype, device=gpu))
    assert eigh_supported(torch.empty((1, 4, 4), dtype=dtype, device=gpu))
    assert eigh_supported(torch.empty((64, 2, 2), dtype=dtype, device=gpu))
    assert eigh_supported(torch.empty((8, 1, 1), dtype=dtype, device=gpu)) == (torch.version.hip is None)
    assert not eigh_supported(torch.empty((0, 4, 4), dtype=dtype, device=gpu))
    assert eigh_supported(torch.empty((65, 2, 2), dtype=dtype, device=gpu))
    assert not eigh_supported(torch.empty((32769, 2, 2), dtype=dtype, device=gpu))
    assert not eigh_supported(torch.empty((4, 4), dtype=torch.complex64, device=gpu))
    assert not eigh_supported(torch.empty((4, 4), dtype=dtype, device=gpu), UPLO="X")
    matrix = torch.empty((4, 4), dtype=dtype, device=gpu, requires_grad=True)
    assert not eigh_supported(matrix)
    with torch.no_grad():
        assert eigh_supported(matrix)


def test_eigh_fp64_bands_skip_the_slow_template_orders(gpu):
    if torch.version.hip:
        for rows in (1, 48):
            assert eigh_supported(torch.empty(rows, rows, dtype=torch.float64, device=gpu))
        assert not eigh_supported(torch.empty(49, 49, dtype=torch.float64, device=gpu))
        return
    blackwell = torch.cuda.get_device_capability() == (12, 0)
    low = 30 if blackwell else 28
    high = 38 if blackwell else 36
    for rows in (1, low):
        assert eigh_supported(torch.empty(2, rows, rows, dtype=torch.float64, device=gpu))
    for rows in range(low + 1, 33):
        assert not eigh_supported(torch.empty(2, rows, rows, dtype=torch.float64, device=gpu))
    for rows in (33, high):
        assert eigh_supported(torch.empty(2, rows, rows, dtype=torch.float64, device=gpu))
    assert not eigh_supported(torch.empty(2, high + 1, high + 1, dtype=torch.float64, device=gpu))
    unbatched = 45 if blackwell else 44
    assert eigh_supported(torch.empty(unbatched, unbatched, dtype=torch.float64, device=gpu))
    assert not eigh_supported(torch.empty(unbatched + 1, unbatched + 1, dtype=torch.float64, device=gpu))
    if not blackwell:
        assert not eigh_supported(torch.empty(31, 31, dtype=torch.float64, device=gpu))
        assert eigh_supported(torch.empty(32, 32, dtype=torch.float64, device=gpu))


def test_radeon_fp32_uses_the_full_48_row_kernel(gpu):
    if not torch.version.hip:
        return
    for rows in (40, 41, 44, 48):
        for batch in (1, 2, 4):
            assert eigh_supported(torch.empty((batch, rows, rows), dtype=torch.float32, device=gpu))


def _eigh_target():
    if torch.version.hip:
        return "gfx1201"
    return "sm_120" if torch.cuda.get_device_capability() == (12, 0) else "sm_89"


def _wide_operand(gpu, batch, rows, dtype):
    return torch.empty((rows, rows), dtype=dtype, device=gpu).expand(batch, rows, rows)


def test_eigh_wide_batch_envelope(gpu):
    target = _eigh_target()
    for dtype in (torch.float32, torch.float64):
        bands = native_eigh._WIDE_BATCH_BANDS.get((target, dtype), ())
        assert bands
        for low, high, batch_low, batch_high in bands:
            for rows in (low, high):
                assert eigh_supported(_wide_operand(gpu, batch_low, rows, dtype))
                assert eigh_supported(_wide_operand(gpu, batch_high, rows, dtype))
    assert not eigh_supported(_wide_operand(gpu, native_eigh._MAX_BATCH + 1, 2, torch.float32))
    rejected = {
        "sm_89": [(257, 1, torch.float32), (1025, 3, torch.float32), (65, 5, torch.float32)],
        "sm_120": [(769, 2, torch.float32), (65, 3, torch.float32), (65, 47, torch.float64)],
        "gfx1201": [(65, 1, torch.float32), (16385, 2, torch.float32), (513, 9, torch.float32)],
    }[target]
    for batch, rows, dtype in rejected:
        assert not eigh_supported(_wide_operand(gpu, batch, rows, dtype))


@pytest.mark.parametrize(
    ("dtype", "rows", "batch"),
    (
        (torch.float32, 2, 128),
        (torch.float32, 2, 2048),
        (torch.float64, 2, 1024),
        (torch.float64, 33, 128),
    ),
)
def test_eigh_wide_batches_match_fp64_oracle(gpu, dtype, rows, batch):
    generator = torch.Generator().manual_seed(rows * 1000 + batch)
    samples = torch.randn((batch, rows, rows), generator=generator, dtype=torch.float64)
    symmetric = (samples + samples.mT).to(device=gpu, dtype=dtype)
    result = eigh(symmetric)
    values = result.eigenvalues.double()
    vectors = result.eigenvectors.double()
    expected = torch.linalg.eigvalsh(symmetric.double())
    atol = 1e-5 if dtype == torch.float32 else 1e-11
    assert ((values - expected).abs() <= atol * expected.abs().clamp_min(1.0)).all()
    reconstructed = (vectors * values.unsqueeze(-2)) @ vectors.mT
    scale = symmetric.double().norm(dim=(-1, -2))
    assert ((reconstructed - symmetric.double()).norm(dim=(-1, -2)) <= atol * scale).all()


def _rank_four_operand(gpu, batch, rows, dtype=torch.float32):
    return torch.empty((rows, rows), dtype=dtype, device=gpu).expand(1, batch, rows, rows)


def test_rank_four_eigh_envelope(gpu):
    target = _eigh_target()
    for low, high, batch_low, batch_high in native_eigh._RANK_FOUR_BANDS[target]:
        for rows in (low, high):
            for batch in (batch_low, batch_high):
                assert eigh_supported(_rank_four_operand(gpu, batch, rows))
    rejected = {
        "sm_89": ((2, 32769), (3, 1025), (4, 1281), (5, 513), (6, 513), (7, 8)),
        "sm_120": ((2, 897), (2, 1024), (2, 1152), (2, 1280), (2, 1407), (2, 32769), (3, 8)),
        "gfx1201": (
            (3, 3073),
            (4, 16385),
            (9, 513),
            (13, 129),
            (15, 129),
            (17, 4097),
            (23, 16384),
            (25, 16384),
            (26, 4097),
            (29, 513),
            (29, 16384),
            (31, 513),
            (32, 32769),
            (33, 8),
        ),
    }[target]
    for rows, batch in rejected:
        assert not eigh_supported(_rank_four_operand(gpu, batch, rows))
    assert not eigh_supported(torch.empty((1, 1, 1, 1), device=gpu))
    assert not eigh_supported(torch.empty((0, 8, 8, 8), device=gpu))
    assert not eigh_supported(torch.empty((1, 0, 8, 8), device=gpu))
    assert not eigh_supported(_rank_four_operand(gpu, 8, 4, dtype=torch.float64))


def test_rank_four_eigh_wide_batches_match_fp64_oracle(gpu):
    target = _eigh_target()
    cases = {
        "sm_89": ((2, 4096), (3, 1024), (4, 1280), (6, 512)),
        "sm_120": ((2, 896), (2, 2048), (2, 32768)),
        "gfx1201": ((2, 4096), (9, 512), (13, 128), (17, 16384), (29, 512), (32, 1024)),
    }[target]
    for rows, total in cases:
        generator = torch.Generator().manual_seed(rows * 1009 + total)
        source = torch.randn((1, total, rows, rows), generator=generator, dtype=torch.float64)
        symmetric = ((source + source.mT) * 0.5).float().to(gpu)
        assert eigh_supported(symmetric)
        result = eigh(symmetric)
        values = result.eigenvalues.double()
        vectors = result.eigenvectors.double()
        matrix = symmetric.double()
        scale = matrix.norm(dim=(-1, -2))
        reconstructed = (vectors * values.unsqueeze(-2)) @ vectors.mT
        assert ((reconstructed - matrix).norm(dim=(-1, -2)) <= 2e-6 * scale).all()
        subset = slice(0, min(total, 32))
        flat_values = values.reshape(-1, rows)
        flat_matrix = matrix.reshape(-1, rows, rows)
        flat_scale = scale.reshape(-1)
        expected = torch.linalg.eigvalsh(flat_matrix[subset])
        assert ((flat_values[subset] - expected).abs() <= 2e-5 * flat_scale[subset, None]).all()


def test_rank_four_eigh_on_cuda_matches_torch(gpu):
    if torch.version.hip:
        pytest.skip("the HIP rank-four path has its own stride tests")
    limit = 6 if torch.cuda.get_device_capability() == (8, 9) else 2
    for rows in sorted({2, limit}):
        total = 256
        generator = torch.Generator().manual_seed(41 + rows)
        samples = torch.randn(total, rows, rows, generator=generator, dtype=torch.float64)
        symmetric = (samples + samples.mT).float().reshape(1, total, rows, rows).to(gpu)
        expected = torch.linalg.eigvalsh(symmetric.double())
        result = eigh(symmetric)
        values = result.eigenvalues.double()
        vectors = result.eigenvectors.double()
        scale = symmetric.double().norm(dim=(-1, -2), keepdim=True)
        assert ((values - expected).norm(dim=-1, keepdim=True) <= 1e-5 * scale).all()
        reconstructed = (vectors * values.unsqueeze(-2)) @ vectors.mT
        assert ((reconstructed - symmetric.double()).norm(dim=(-1, -2), keepdim=True) <= 1e-5 * scale).all()


@pytest.mark.parametrize(("batch", "heads", "rows"), [(1, 8, 8), (3, 7, 9), (4, 64, 12), (2, 32, 32)])
@pytest.mark.parametrize("uplo", ["L", "U"])
@pytest.mark.parametrize("layout", ["padded", "transpose_batch", "broadcast"])
def test_rank_four_eigh_reads_batch_strides(gpu, batch, heads, rows, uplo, layout, monkeypatch):
    if not torch.version.hip:
        pytest.skip("rank-four eigh is qualified on R9700")

    seed = torch.Generator().manual_seed(913)
    samples = torch.randn(batch, heads, rows, rows // 2, generator=seed, dtype=torch.float64)
    symmetric = (samples @ samples.mT).float()
    if layout == "broadcast":
        symmetric = symmetric[:, :1].expand_as(symmetric)
    selected = torch.ones(rows, rows, dtype=torch.bool)
    selected = selected.tril() if uplo == "L" else selected.triu()
    triangle = symmetric.masked_fill(~selected, float("nan"))
    expected = torch.linalg.eigvalsh(symmetric.double())

    stream = torch.cuda.Stream(device=gpu)
    with torch.cuda.stream(stream):
        if layout == "padded":
            operand = torch.empty((2 * batch, 3 * heads, 2 * rows, 3 * rows), device=gpu)[::2, ::3, ::2, ::3]
            operand.copy_(triangle)
        elif layout == "transpose_batch":
            operand = triangle.transpose(0, 1).contiguous().to(gpu).transpose(0, 1)
        else:
            operand = triangle[:, :1].to(gpu).expand_as(triangle)

        flattened = triangle.flatten(0, 1).to(gpu)
        previous = [eigh(chunk, UPLO=uplo) for chunk in flattened.split(64)]
        previous_values = torch.cat([result.eigenvalues for result in previous]).reshape(batch, heads, rows)
        previous_vectors = torch.cat([result.eigenvectors for result in previous]).reshape(symmetric.shape)

        def unexpected_fallback(*args, **kwargs):
            pytest.fail("eigh left the native path for a finite supported rank-four batch")

        monkeypatch.setattr(torch.linalg, "eigh", unexpected_fallback)
        other = (gpu.index + 1) % torch.cuda.device_count()
        with torch.cuda.device(other):
            result = linalg_dispatch("eigh", operand, UPLO=uplo)
            assert torch.cuda.current_device() == other
        assert result.eigenvectors.stride() == (heads * rows * rows, rows * rows, 1, rows)
        assert torch.equal(result.eigenvalues, previous_values)
        assert torch.equal(result.eigenvectors, previous_vectors)
        values, vectors = (tensor.cpu().double() for tensor in result)
        torch.testing.assert_close(operand.cpu(), triangle, rtol=0, atol=0, equal_nan=True)

    reconstructed = (vectors * values.unsqueeze(-2)) @ vectors.mT
    applied = symmetric.double() @ vectors
    scale = symmetric.double().norm(dim=(-1, -2))
    assert ((reconstructed - symmetric).norm(dim=(-1, -2)) <= 2e-7 * scale).all()
    assert ((applied - vectors * values.unsqueeze(-2)).norm(dim=(-1, -2)) <= 2e-7 * scale).all()
    assert ((values - expected).norm(dim=-1) <= 1e-7 * scale).all()


def test_rank_four_eigh_checks_the_last_system(gpu, monkeypatch):
    if not torch.version.hip:
        pytest.skip("rank-four eigh is qualified on R9700")

    matrix = torch.eye(8, device=gpu).expand(4, 64, 8, 8).clone()
    matrix[-1, -1, -1, -1] = float("nan")
    expected = object()

    def fallback(operand, *, UPLO):
        assert operand is matrix
        assert UPLO == "U"
        return expected

    monkeypatch.setattr(torch.linalg, "eigh", fallback)
    assert eigh(matrix, UPLO="U") is expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("layout", ["strided", "broadcast"])
def test_eigh_batched_strides(gpu, dtype, layout, monkeypatch):
    rows = _shape_limit(dtype, batch=9)
    samples = torch.randn(9, rows, rows, generator=torch.Generator().manual_seed(26), dtype=torch.float64)
    symmetric = (samples + samples.mT).to(dtype)
    if layout == "broadcast":
        symmetric = symmetric[:1].expand_as(symmetric)
    expected = torch.linalg.eigvalsh(symmetric.double())
    triangle = symmetric.triu().masked_fill(torch.ones(rows, rows, dtype=torch.bool).tril(-1), float("nan"))
    view = torch.empty((18, rows * 2, rows * 3), dtype=dtype, device=gpu)[::2, ::2, ::3]
    view.copy_(triangle)
    if layout == "broadcast":
        view = view[:1].expand_as(view)

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("eigh left the native path for a finite supported batch")

    monkeypatch.setattr(torch.linalg, "eigh", unexpected_fallback)
    result = linalg_dispatch("eigh", view, UPLO="U")
    values, vectors = (tensor.cpu().double() for tensor in result)
    assert result.eigenvectors.stride() == (rows * rows, 1, rows)
    atol = 3e-7 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(values, expected, rtol=atol, atol=atol)
    assert ((vectors * values.unsqueeze(-2)) @ vectors.mT - symmetric).norm() <= atol * symmetric.norm()
    assert (vectors.mT @ vectors - torch.eye(rows)).norm() <= atol * (view.shape[0] * rows)**0.5
    torch.testing.assert_close(view.cpu(), triangle, rtol=0, atol=0, equal_nan=True)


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


@pytest.mark.parametrize("batched", [False, True])
def test_eigh_nonfinite_status_uses_torch(gpu, monkeypatch, batched):
    matrix = torch.tensor([[1.0, 0.0], [float("nan"), 1.0]], device=gpu)
    if batched:
        matrix = torch.cat((torch.eye(2, device=gpu).expand(63, -1, -1), matrix.unsqueeze(0)))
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


@pytest.mark.parametrize("uplo", ["L", "U"])
@pytest.mark.parametrize("order", [9, 20, None])
def test_eigh_reconstructs_a_mixed_batch_with_inactive_rounds(gpu, uplo, order):
    rows = order if order is not None else _shape_limit(torch.float64, batch=3) - 1
    diagonal = torch.linspace(-3.0, 2.0, rows, dtype=torch.float64)
    expected = torch.diag_embed(diagonal.expand(3, -1)).clone()
    expected[1, 0, -1] = expected[1, -1, 0] = 1.25
    expected[2, -3, -2] = expected[2, -2, -3] = 0.125
    expected[2, 0, -1] = expected[2, -1, 0] = -0.75
    matrix = expected.to(gpu)
    if uplo == "U":
        matrix = matrix.triu().masked_fill(torch.ones_like(matrix, dtype=torch.bool).tril(-1), float("nan"))
    else:
        matrix = matrix.tril().masked_fill(torch.ones_like(matrix, dtype=torch.bool).triu(1), float("nan"))
    factors = try_gpu("eigh", matrix, UPLO=uplo)
    assert factors is not None
    eigenvalues, vectors = (tensor.cpu() for tensor in factors)
    torch.testing.assert_close(eigenvalues, torch.linalg.eigvalsh(expected), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        (vectors * eigenvalues.unsqueeze(-2)) @ vectors.mT, expected, atol=1e-12, rtol=1e-12,
    )


def test_eigh_out_uses_torch(gpu):
    matrix = torch.tensor([[3.0, 2.0], [2.0, 1.0]], dtype=torch.float64, device=gpu)
    values = torch.empty(2, dtype=matrix.dtype, device=gpu)
    vectors = torch.empty_like(matrix)
    result = linalg_dispatch("eigh", matrix, UPLO="U", out=(values, vectors))
    assert result.eigenvalues is values
    assert result.eigenvectors is vectors
    torch.testing.assert_close((vectors * values) @ vectors.mT, matrix)

    native = try_gpu("eigh", matrix, UPLO="U", out=None)
    assert native is not None
    torch.testing.assert_close(native.eigenvalues, values)


def test_eigh_uses_input_device_in_mixed_cuda_process(gpu):
    if torch.version.hip:
        pytest.skip("requires both CUDA targets")
    devices = {torch.cuda.get_device_capability(index): index for index in range(torch.cuda.device_count())}
    if (8, 9) not in devices or (12, 0) not in devices:
        pytest.skip("requires an RTX 4090 and RTX 5090 in one process")
    source = torch.randn((5, 19, 19), generator=torch.Generator().manual_seed(185), dtype=torch.float64)
    matrix = source + source.mT
    for target, current in [((12, 0), (8, 9)), ((8, 9), (12, 0))]:
        operand = matrix.to(torch.device("cuda", devices[target]))
        with torch.cuda.device(devices[current]):
            result = try_gpu("eigh", operand)
            assert result is not None
            assert torch.cuda.current_device() == devices[current]
        assert result.eigenvalues.device == result.eigenvectors.device == operand.device
        values, vectors = (tensor.cpu() for tensor in result)
        torch.testing.assert_close(values, torch.linalg.eigvalsh(matrix), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close((vectors * values.unsqueeze(-2)) @ vectors.mT, matrix, atol=1e-12, rtol=1e-12)
