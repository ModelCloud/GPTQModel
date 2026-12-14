# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA/HIP Cholesky inverse parity and output-storage regressions."""

from __future__ import annotations

import pytest
import torch

from gptqmodel_torch.linalg._gpu_bridge import load_kernel, supported_device
from gptqmodel_torch.linalg._gpu_cholesky_inverse import cholesky_inverse, cholesky_inverse_supported
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu


@pytest.fixture
def device():
    if torch.cuda.is_available():
        for ordinal in range(torch.cuda.device_count()):
            device = torch.device("cuda", ordinal)
            if supported_device(torch.empty(0, device=device), kernel="cholesky_inverse"):
                return device
    pytest.skip("The GPU Cholesky inverse requires an RTX 4090, RTX 5090, or Radeon AI PRO R9700")


def _factor(device, n):
    generator = torch.Generator(device=device).manual_seed(17)
    samples = torch.randn(n // 2, n, dtype=torch.float64, device=device, generator=generator)
    hessian = samples.mT @ samples + 0.02 * n * torch.eye(n, dtype=torch.float64, device=device)
    return torch.linalg.cholesky(hessian).float()


@pytest.fixture
def n(request):
    if request.param == 16 and torch.version.hip is not None:
        pytest.skip("PyTorch is faster for 16x16 factors on the R9700")
    return request.param


def _assert_inverse(actual, reference):
    assert actual.dtype == torch.float32 and actual.device == reference.device
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, actual.mT)
    assert (actual.double() - reference).norm() <= 1e-6 * reference.norm()


@pytest.mark.parametrize("n", [16, 47, 63, 144, 176, 224, 256, 272, 288, 768, 1008, 1184, 1568, 4096], indirect=True)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_inverse_matches_float64(device, n, upper):
    factor = _factor(device, n)
    if upper:
        factor = factor.mT
    reference = torch.cholesky_inverse(factor.double(), upper=upper)
    unused = torch.ones((n, n), device=device, dtype=torch.bool)
    unused = unused.tril(-1) if upper else unused.triu(1)
    factor.masked_fill_(unused, float("nan"))

    assert cholesky_inverse_supported(factor, upper=upper)
    actual = cholesky_inverse(factor, upper=upper)
    native = torch.cholesky_inverse(factor, upper=upper)
    assert actual.stride() == native.stride()
    _assert_inverse(actual, reference)
    other_layout = factor.mT.contiguous().mT if factor.is_contiguous() else factor.contiguous()
    assert torch.equal(actual, cholesky_inverse(other_layout, upper=upper))
    assert factor[unused].isnan().all()


@pytest.mark.parametrize("n", [47, 63, 144, 176, 256, 272, 768, 1568], indirect=True)
@pytest.mark.parametrize("alias", [False, True])
def test_out_storage_and_current_stream(device, n, alias):
    source = _factor(device, n)
    oracle = torch.cholesky_inverse(source.double())
    factor = torch.empty_like(source)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        factor.copy_(source)
        out = factor if alias else torch.empty_like(factor, memory_format=torch.contiguous_format)
        version = out._version
        actual = cholesky_inverse(factor, out=out)
    stream.synchronize()

    assert actual is out
    assert out._version == version + 1
    _assert_inverse(out, oracle)


@pytest.mark.parametrize("n", [16, 63, 176, 256], indirect=True)
def test_singular_factor_reports_first_zero(device, n):
    factor = torch.eye(n, device=device)
    factor[5, 5] = -0.0
    factor[-1, -1] = 0.0
    with pytest.raises(torch.linalg.LinAlgError, match="diagonal element 6 is zero"):
        cholesky_inverse(factor)


def test_unsupported_inputs(device):
    factor = torch.eye(256, device=device)
    for operand in (
        torch.empty((0, 0), device=device),
        factor[:-1, :-1],
        factor.unsqueeze(0),
        factor.double()[::2, ::2],
        factor[::2, ::2],
        factor.requires_grad_(),
    ):
        assert not cholesky_inverse_supported(operand)
    factor = factor.detach()
    assert not cholesky_inverse_supported(factor, out=torch.empty(0, device=device))
    assert not cholesky_inverse_supported(factor, out=factor.double())
    assert not cholesky_inverse_supported(factor, out=factor.mT)
    assert not cholesky_inverse_supported(factor, out=torch.empty_like(factor, requires_grad=True))
    with torch.inference_mode():
        inference = torch.empty_like(factor)
        assert cholesky_inverse_supported(factor, out=inference)
    assert not cholesky_inverse_supported(factor, out=inference)
    with pytest.raises(ValueError, match="unsupported factor or output"):
        cholesky_inverse(factor.unsqueeze(0))


@pytest.mark.parametrize("n", [144, 272, 448, 1152, 1568], indirect=True)
def test_singular_factor_reports_first_zero_across_tiles(device, n):
    factor = torch.eye(n, device=device)
    factor[63, 63] = 0.0
    factor[96, 96] = -0.0
    factor[-1, -1] = 0.0
    with pytest.raises(torch.linalg.LinAlgError, match="diagonal element 64 is zero"):
        cholesky_inverse(factor)


def test_partial_diagonal_pair_reports_a_zero_in_its_short_tile(device):
    factor = torch.eye(176, device=device)
    factor[-3, -3] = -0.0
    factor[-1, -1] = 0.0
    with pytest.raises(torch.linalg.LinAlgError, match="diagonal element 174 is zero"):
        cholesky_inverse(factor, out=factor)


@pytest.mark.parametrize("order", [19, 24, 32, 33, 48, 56, 64])
@pytest.mark.parametrize("upper", [False, True])
def test_small_fp64_inverse_preserves_dtype_and_inplace_output(device, order, upper):
    factor = _factor(device, order).double()
    if upper:
        factor = factor.mT
    other_triangle = torch.ones_like(factor, dtype=torch.bool)
    factor.masked_fill_(other_triangle.tril(-1) if upper else other_triangle.triu(1), float("nan"))
    reference = torch.cholesky_inverse(factor.cpu(), upper=upper)
    assert cholesky_inverse_supported(factor, upper=upper, out=factor)
    initial_version = factor._version
    result = cholesky_inverse(factor, upper=upper, out=factor)
    assert result is factor and result.dtype == torch.float64
    assert result._version == initial_version + 1
    assert torch.equal(result, result.mT)
    assert (result.cpu() - reference).norm() <= 1e-13 * reference.norm()


@pytest.mark.parametrize("order,upper,column_major,storage", [
    (65, False, False, "allocated"),
    (97, True, True, "alias"),
    (129, True, False, "out"),
    (320, False, True, "alias"),
    (1025, True, True, "out"),
    (2048, False, False, "alias"),
    (2112, False, True, "allocated"),
    (4096, True, False, "alias"),
])
def test_blocked_fp64_inverse_on_current_stream(device, order, upper, column_major, storage):
    generator = torch.Generator(device=device).manual_seed(917)
    lower = torch.randn((order, order), generator=generator, device=device, dtype=torch.float64)
    lower.tril_(-1).mul_(0.08 / order**0.5)
    lower.diagonal().fill_(1.0)
    lower.mul_(torch.logspace(-2, 2, order, device=device, dtype=torch.float64)[:, None])
    probes = torch.randn((order, 7), generator=generator, device=device, dtype=torch.float64)
    host_factor = lower.cpu()
    whitened = torch.linalg.solve_triangular(host_factor, probes.cpu(), upper=False)
    reference = torch.linalg.solve_triangular(host_factor.mT, whitened, upper=True).to(device)

    clean = lower.mT if upper else lower
    source = clean.mT.contiguous().mT if column_major else clean.contiguous()
    factor = torch.empty_like(source)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        factor.copy_(source)
        unused = torch.ones_like(factor, dtype=torch.bool)
        unused = unused.tril(-1) if upper else unused.triu(1)
        factor.masked_fill_(unused, float("nan"))
        out = None
        if storage == "alias":
            out = factor
        elif storage == "out":
            out = torch.empty_like(factor.mT)
        version = None if out is None else out._version
        actual = try_gpu("cholesky_inverse", factor, upper=upper, out=out)
        assert actual is not None
        applied = actual @ probes
    stream.synchronize()

    assert actual.dtype == torch.float64 and actual.device == device
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, actual.mT)
    assert (applied - reference).norm() <= 1e-12 * reference.norm()
    if out is not None:
        assert actual is out and actual._version == version + 1
    if storage != "alias":
        assert factor[unused].isnan().all()
        assert torch.equal(factor[~unused], source[~unused])


@pytest.mark.parametrize("order,first_zero", [(97, 96), (1025, 92)])
def test_blocked_fp64_inverse_reports_first_zero(device, order, first_zero):
    factor = torch.eye(order, dtype=torch.float64, device=device).mT
    factor[first_zero - 1, first_zero - 1] = -0.0
    factor[-1, -1] = 0.0
    with pytest.raises(torch.linalg.LinAlgError, match=f"diagonal element {first_zero} is zero"):
        try_gpu("cholesky_inverse", factor, upper=True, out=factor)


def test_blocked_fp64_inverse_fallback(device):
    view = torch.eye(258, dtype=torch.float64, device=device)[::2, ::2]
    assert try_gpu("cholesky_inverse", view) is None
    assert torch.equal(linalg_dispatch("cholesky_inverse", view), torch.cholesky_inverse(view))
    empty = torch.empty((0, 0), dtype=torch.float64, device=device)
    assert try_gpu("cholesky_inverse", empty) is None
    assert torch.equal(linalg_dispatch("cholesky_inverse", empty), torch.cholesky_inverse(empty))
    for order in (2049, 4097):
        factor = torch.empty((order, order), dtype=torch.float64, device=device)
        assert not cholesky_inverse_supported(factor)


def test_unaligned_output_uses_the_same_gram_arithmetic(device):
    order = 2112
    factor = _factor(device, order)
    expected = cholesky_inverse(factor)
    allocation = torch.full((order * order + 2,), float("nan"), device=device)
    output = allocation[1:-1].view(order, order)
    assert output.data_ptr() % 16 != 0
    assert cholesky_inverse(factor, out=output) is output
    assert torch.equal(output, expected)
    assert allocation[0].isnan() and allocation[-1].isnan()


@pytest.mark.parametrize(("upper", "row_major"), [(False, False), (True, True)])
def test_vectorized_merge_preserves_alias_and_matches_fp64_solve(device, upper, row_major):
    # The last merge has one 32-row tail in a 64-wide output tile.
    order = 2080
    allocation = torch.zeros(order * order + 2, device=device)
    allocation[0] = allocation[-1] = float("nan")
    source = allocation[1:-1].view(order, order)
    if not row_major:
        source = source.mT
    source.diagonal().fill_(1)
    source.diagonal(1 if upper else -1).fill_(-0.25)
    source.diagonal(32 if upper else -32).fill_(0.125)
    assert source.data_ptr() % 16 != 0
    generator = torch.Generator(device=device).manual_seed(41)
    rhs = torch.randn((order, 3), device=device, dtype=torch.float64, generator=generator)
    lower = (source.mT if upper else source).double()
    expected = torch.linalg.solve_triangular(
        lower.mT, torch.linalg.solve_triangular(lower, rhs, upper=False), upper=True,
    )
    del lower
    version = source._version
    actual = try_gpu("cholesky_inverse", source, upper=upper, out=source)
    assert actual is source
    assert source._version == version + 1
    assert torch.equal(actual, actual.mT)
    assert allocation[0].isnan() and allocation[-1].isnan()
    projected = actual.double() @ rhs
    assert (projected - expected).norm() <= 1e-6 * expected.norm()


@pytest.mark.parametrize("order", [2080, 4096])
@pytest.mark.parametrize(("upper", "row_major"), [(False, False), (True, True)])
def test_vectorized_left_merge_matches_fp64_solve(device, order, upper, row_major):
    # The kernel selects the vectorized merge for FP32 orders of at least
    # 2048 that are a multiple of four when the output is 16-byte aligned.
    # A freshly allocated block satisfies that alignment, so this covers the
    # wide-load branch; the unaligned 2080 case above covers the scalar one.
    allocation = torch.zeros(order * order, device=device)
    assert allocation.data_ptr() % 16 == 0
    source = allocation.view(order, order)
    if not row_major:
        source = source.mT
    source.diagonal().fill_(1)
    source.diagonal(1 if upper else -1).fill_(-0.25)
    source.diagonal(32 if upper else -32).fill_(0.125)
    generator = torch.Generator(device=device).manual_seed(43)
    rhs = torch.randn((order, 3), device=device, dtype=torch.float64, generator=generator)
    lower = (source.mT if upper else source).double()
    expected = torch.linalg.solve_triangular(
        lower.mT, torch.linalg.solve_triangular(lower, rhs, upper=False), upper=True,
    )
    del lower
    actual = try_gpu("cholesky_inverse", source, upper=upper, out=source)
    assert actual is source
    assert torch.equal(actual, actual.mT)
    projected = actual.double() @ rhs
    assert (projected - expected).norm() <= 1e-6 * expected.norm()


def test_small_inverse_shape_limits(device):
    f32 = torch.eye(16, device=device)
    f64 = torch.eye(13, dtype=torch.float64, device=device)
    cuda = torch.version.hip is None
    assert (try_gpu("cholesky_inverse", f32) is not None) == cuda
    assert (try_gpu("cholesky_inverse", f64) is not None) == cuda
    assert cholesky_inverse_supported(torch.eye(63, device=device))
    assert cholesky_inverse_supported(torch.eye(64, device=device)) == (not cuda)
    assert cholesky_inverse_supported(torch.eye(65, device=device, dtype=torch.float64))
    assert not cholesky_inverse_supported(torch.empty((0, 0), device=device))
    assert not cholesky_inverse_supported(torch.eye(273, device=device))


@pytest.mark.parametrize("dtype,order", [(torch.float32, 144), (torch.float64, 129)])
def test_cuda_inverse_uses_input_gpu_architecture(dtype, order):
    if torch.version.hip or not torch.cuda.is_available():
        pytest.skip("Requires both RTX 4090 and RTX 5090 in one CUDA process")
    devices = {}
    for ordinal in range(torch.cuda.device_count()):
        device = torch.device("cuda", ordinal)
        tensor = torch.empty(0, device=device)
        if supported_device(tensor, kernel="cholesky_inverse"):
            devices[torch.cuda.get_device_capability(device)] = device
    if (8, 9) not in devices or (12, 0) not in devices:
        pytest.skip("Requires both RTX 4090 and RTX 5090 in one CUDA process")

    ada, blackwell = devices[(8, 9)], devices[(12, 0)]
    with torch.cuda.device(ada):
        factor = torch.eye(order, dtype=dtype, device=blackwell)
        inverse = try_gpu("cholesky_inverse", factor)
        assert inverse is not None and torch.equal(inverse, factor)
        assert try_gpu("cholesky", factor) is None
        assert torch.cuda.current_device() == ada.index
    with torch.cuda.device(blackwell):
        factor = torch.eye(order, dtype=dtype, device=ada)
        inverse = try_gpu("cholesky_inverse", factor)
        assert inverse is not None and torch.equal(inverse, factor)
        assert torch.cuda.current_device() == blackwell.index
    assert load_kernel("cholesky_inverse", ada) is not load_kernel("cholesky_inverse", blackwell)
