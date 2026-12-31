# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA/HIP Cholesky inverse parity and output-storage regressions."""

from __future__ import annotations

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_cholesky_inverse as inverse_module
from gptqmodel_torch.linalg._gpu_bridge import _device_target, load_kernel, supported_device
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


def _peak_allocated_delta(call):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return peak, result


@pytest.mark.parametrize("out_mode", ["preallocated", "alias", "allocated"])
def test_blocked_inverse_uses_output_for_inverse_workspace(device, out_mode):
    order = 2048
    source = torch.eye(order, device=device)
    if out_mode == "preallocated":
        factor = source
        output = torch.empty_like(source)
        assert cholesky_inverse_supported(factor, out=output)
        warm_factor = source.clone()
        cholesky_inverse(warm_factor, out=torch.empty_like(source))  # Build the extension first.
        peak, result = _peak_allocated_delta(lambda: cholesky_inverse(factor, out=output))
        assert result is output
    elif out_mode == "alias":
        warm_factor = source.clone()
        cholesky_inverse(warm_factor, out=torch.empty_like(source))
        factor = source.clone()
        assert cholesky_inverse_supported(factor, out=factor)
        peak, result = _peak_allocated_delta(lambda: cholesky_inverse(factor, out=factor))
        assert result is factor
    else:
        warm_factor = source.clone()
        cholesky_inverse(warm_factor)
        factor = source.clone()
        peak, result = _peak_allocated_delta(lambda: cholesky_inverse(factor))
        assert result is not factor

    inverse_bytes = order * order * factor.element_size()
    if out_mode == "allocated":
        # The result itself is the only large allocation; the inverse
        # workspace is reused inside that output buffer.
        limit = inverse_bytes + 1024 * 1024
    else:
        # No full-size workspace: only the tiny Gram diagonal vector remains.
        limit = 1024 * 1024
    assert peak <= limit, (
        f"cholesky_inverse retained {peak / 1024 / 1024:.2f} MiB "
        f"for out_mode={out_mode}, above the {limit / 1024 / 1024:.2f} MiB bound"
    )


@pytest.mark.parametrize("order", [144, 1024, 2048])
def test_inplace_gram_matches_fallback_bitwise(device, order):
    factor = _factor(device, order)
    expected = cholesky_inverse(factor)

    # A contiguous row-major upper factor aliased with its output selects the
    # separate-workspace Gram path.
    fallback = factor.mT.clone()
    assert fallback.stride() == (order, 1)
    actual = cholesky_inverse(fallback, upper=True, out=fallback)
    assert actual is fallback
    assert torch.equal(actual, expected)

    # A fresh output with a contiguous row-major upper factor keeps the
    # factor intact and matches the other output-workspace paths.
    upper = factor.mT.clone()
    untouched = upper.clone()
    result = cholesky_inverse(upper, upper=True)
    assert torch.equal(result, expected)
    assert torch.equal(upper, untouched)

    # A lower row-major factor aliased with its output reuses the output
    # buffer as the inverse workspace and mirrors the in-place Gram result.
    aliased = factor.clone()
    alias_result = cholesky_inverse(aliased, out=aliased)
    assert alias_result is aliased
    assert torch.equal(alias_result, expected)


@pytest.mark.parametrize("order", [2048, 4096])
def test_column_major_alias_uses_no_inverse_workspace(device, order):
    """A Torch Cholesky factor is column-major; its inverse must stay in place."""

    factor = _factor(device, order)
    assert factor.stride() == (1, order) and not factor.is_contiguous()
    expected = cholesky_inverse(factor.clone())

    # Build the extension before measuring the peak.
    warm = _factor(device, order)
    cholesky_inverse(warm, out=warm)
    torch.cuda.synchronize()

    aliased = _factor(device, order)
    assert cholesky_inverse_supported(aliased, out=aliased)
    peak, result = _peak_allocated_delta(
        lambda: cholesky_inverse(aliased, out=aliased)
    )
    assert result is aliased
    assert torch.equal(result, expected)
    assert peak <= 1024 * 1024, (
        f"column-major alias retained {peak / 1024 / 1024:.2f} MiB "
        "instead of reusing its factor buffer"
    )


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


def _batched_factor(device, batch, order, dtype):
    generator = torch.Generator(device=device).manual_seed(31 + batch * 131 + order)
    samples = torch.randn((batch, order, order), device=device, dtype=torch.float64, generator=generator)
    hessian = samples @ samples.mT + 0.02 * order * torch.eye(order, device=device, dtype=torch.float64)
    return torch.linalg.cholesky(hessian).to(dtype)


@pytest.mark.parametrize(("order", "batch"), [(17, 4), (24, 4), (32, 2), (33, 16), (48, 64), (64, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper", [False, True])
def test_batched_inverse_matches_float64(device, order, batch, dtype, upper):
    if torch.version.hip is not None and dtype is torch.float32 and order < 25:
        pytest.skip("The R9700 FP32 batched band starts at order 25")
    factor = _batched_factor(device, batch, order, dtype)
    if upper:
        factor = factor.mT
    assert cholesky_inverse_supported(factor, upper=upper)
    reference = torch.cholesky_inverse(factor.double(), upper=upper)
    unused = torch.ones((batch, order, order), device=device, dtype=torch.bool)
    unused = unused.tril(-1) if upper else unused.triu(1)
    factor.masked_fill_(unused, float("nan"))

    actual = cholesky_inverse(factor, upper=upper)
    native = torch.cholesky_inverse(factor, upper=upper)
    assert actual.shape == factor.shape and actual.dtype == dtype and actual.device == device
    assert actual.stride() == native.stride()
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, actual.transpose(-1, -2))
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert (actual.double() - reference).norm() <= tol * reference.norm()
    other_layout = factor.mT.contiguous().mT if factor.is_contiguous() else factor.contiguous()
    assert torch.equal(actual, cholesky_inverse(other_layout, upper=upper))
    assert factor[unused].isnan().all()


@pytest.mark.parametrize(("order", "batch"), [(1, 3), (2, 8), (5, 4), (6, 3), (8, 4), (12, 3), (16, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_small_order_matches_float64(device, order, batch, dtype):
    if torch.version.hip is not None:
        pytest.skip("The R9700 batched band starts at order 17")
    factor = _batched_factor(device, batch, order, dtype)
    assert cholesky_inverse_supported(factor)
    reference = torch.cholesky_inverse(factor.double())
    actual = cholesky_inverse(factor)
    assert actual.stride() == torch.cholesky_inverse(factor).stride()
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, actual.transpose(-1, -2))
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert (actual.double() - reference).norm() <= tol * reference.norm()


@pytest.mark.parametrize(("order", "batch", "dtype"), [(33, 5, torch.float32), (48, 4, torch.float64)])
@pytest.mark.parametrize("alias", [False, True])
def test_batched_out_storage_and_current_stream(device, order, batch, dtype, alias):
    source = _batched_factor(device, batch, order, dtype)
    assert cholesky_inverse_supported(source)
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
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert (out.double() - oracle).norm() <= tol * oracle.norm()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_layouts_and_views(device, dtype):
    order, batch = 48, 4
    base = _batched_factor(device, batch, order, dtype)
    assert cholesky_inverse_supported(base)
    reference = torch.cholesky_inverse(base.double())
    tol = 1e-5 if dtype == torch.float32 else 1e-12

    padded_storage = torch.empty(batch, order * order + 19, device=device, dtype=dtype)
    padded_storage[:, : order * order] = base.reshape(batch, order * order)
    padded = torch.as_strided(padded_storage, (batch, order, order), (order * order + 19, order, 1))
    column_storage = torch.empty(batch, order * order + 19, device=device, dtype=dtype)
    column_storage[:, : order * order] = base.mT.reshape(batch, order * order)
    column_major = torch.as_strided(column_storage, (batch, order, order), (order * order + 19, 1, order))
    four_dimensional = base.reshape(1, batch, order, order).contiguous()

    for factor, upper, expected in (
        (base.mT, True, reference),
        (padded, False, reference),
        (padded.mT, True, reference),
        (column_major, False, reference),
        (four_dimensional, False, reference.unsqueeze(0)),
    ):
        assert cholesky_inverse_supported(factor, upper=upper)
        actual = cholesky_inverse(factor, upper=upper)
        assert actual.shape == factor.shape
        assert actual.stride() == torch.cholesky_inverse(factor, upper=upper).stride()
        assert (actual.double() - expected).norm() <= tol * expected.norm()

    single = _batched_factor(device, 1, 32, dtype)
    if torch.version.hip is not None and dtype is torch.float32:
        assert not cholesky_inverse_supported(single)
    else:
        assert cholesky_inverse_supported(single)
        single_expected = torch.cholesky_inverse(single.double())
        assert (cholesky_inverse(single).double() - single_expected).norm() <= tol * single_expected.norm()

    padded_out_storage = torch.empty(batch, order * order + 23, device=device, dtype=dtype)
    padded_out = torch.as_strided(
        padded_out_storage, (batch, order, order), (order * order + 23, order, 1),
    )
    column_out_storage = torch.empty(batch, order * order + 23, device=device, dtype=dtype)
    column_out = torch.as_strided(
        column_out_storage, (batch, order, order), (order * order + 23, 1, order),
    )
    for out in (padded_out, column_out):
        assert cholesky_inverse_supported(padded, out=out)
        actual = cholesky_inverse(padded, out=out)
        assert actual is out
        assert (out.double() - reference).norm() <= tol * reference.norm()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_singular_reports_first_zero(device, dtype):
    factor = torch.eye(48, dtype=dtype, device=device).expand(5, 48, 48).contiguous()
    assert cholesky_inverse_supported(factor)
    factor[2, 10, 10] = -0.0
    factor[4, 3, 3] = 0.0
    factor[2, 10, 11] = float("nan")
    with pytest.raises(torch.linalg.LinAlgError, match=r"\(Batch element 2\): The diagonal element 11 is zero"):
        cholesky_inverse(factor)


def test_batched_envelope_and_fallback(device):
    target = _device_target(device)
    expected_bands = {
        "sm_89": {
            torch.float32: (
                (1, 3, 1, 32768), (4, 5, 1, 16384), (6, 8, 1, 8192),
                (9, 47, 1, 32768), (48, 64, 2, 32768),
            ),
            torch.float64: (
                (1, 1, 1, 8192), (2, 5, 1, 4096), (6, 7, 1, 2048), (8, 64, 1, 32768),
            ),
        },
        "sm_120": {
            torch.float32: (
                (1, 2, 1, 32768), (3, 5, 1, 16384), (6, 7, 1, 8192),
                (8, 8, 1, 4096), (9, 64, 1, 32768),
            ),
            torch.float64: (
                (1, 1, 1, 16384), (2, 39, 1, 32768),
                (40, 63, 1, 1), (40, 63, 4, 32768), (64, 64, 1, 32768),
            ),
        },
        "gfx1201": {
            torch.float32: ((25, 64, 2, 16384),),
            torch.float64: ((17, 17, 1, 256), (18, 64, 1, 16384)),
        },
    }
    for dtype, expected in expected_bands[target].items():
        assert inverse_module._BATCHED_BANDS[(target, dtype)] == expected

    def supported(order, batch, dtype):
        factor = torch.eye(order, dtype=dtype, device=device).expand(batch, order, order).contiguous()
        return cholesky_inverse_supported(factor)

    if target == "gfx1201":
        assert supported(25, 2, torch.float32)
        assert not supported(25, 1, torch.float32)
        assert supported(17, 256, torch.float64)
        assert not supported(17, 257, torch.float64)
    elif target == "sm_89":
        assert supported(3, 64, torch.float32)
        assert not supported(48, 1, torch.float32)
        assert supported(48, 2, torch.float32)
        assert supported(1, 64, torch.float64)
    else:
        assert supported(2, 64, torch.float32)
        assert not supported(40, 2, torch.float64)
        assert supported(40, 4, torch.float64)

    assert not cholesky_inverse_supported(torch.eye(4))
    assert not cholesky_inverse_supported(torch.eye(4).expand(2, 4, 4))
    assert not cholesky_inverse_supported(torch.empty((0, 16, 16), device=device))
    assert not cholesky_inverse_supported(torch.empty((2, 65, 65), device=device))
    assert not cholesky_inverse_supported(torch.eye(48, device=device).expand(2, 48, 48))
    strided = torch.eye(48, device=device).expand(2, 48, 48).contiguous()[:, ::2, ::2]
    assert not cholesky_inverse_supported(strided)
    factor = _batched_factor(device, 2, 65, torch.float32)
    assert try_gpu("cholesky_inverse", factor) is None
    actual = linalg_dispatch("cholesky_inverse", factor)
    assert torch.allclose(actual, torch.cholesky_inverse(factor), rtol=1e-5, atol=1e-5)
    empty = torch.empty((0, 16, 16), device=device)
    assert try_gpu("cholesky_inverse", empty) is None
    assert linalg_dispatch("cholesky_inverse", empty).shape == (0, 16, 16)
