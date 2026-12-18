# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_solve_triangular as native
from gptqmodel_torch.linalg._gpu_bridge import KernelBuildError, supported_device
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    device = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty((), device=device), kernel="solve_triangular"):
        pytest.skip("requires an RTX 4090, RTX 5090, or Radeon AI PRO R9700")
    try:
        native.load_kernel("solve_triangular", device)
    except KernelBuildError as error:
        pytest.skip(str(error))
    return device


@pytest.fixture
def batched_device(device):
    if not supported_device(torch.empty((), device=device), kernel="solve_triangular"):
        pytest.skip("batched and fused feedback kernels require a supported GPU")
    return device


def _operands(width, rows, device, interleaved):
    batch = width // rows
    matrix = torch.randn(width, width, device=device, dtype=torch.float64) * 0.05
    matrix = matrix.tril()
    matrix.diagonal().fill_(1.5)
    if not interleaved:
        matrix = matrix.mT.contiguous().mT
    system = matrix.reshape(batch, rows, batch, rows).diagonal(dim1=0, dim2=2).movedim(-1, 0).mT
    rhs = matrix.reshape(width, batch, rows).permute(1, 2, 0)
    return system, rhs


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("width,rows", [(520, 8), (768, 16), (2048, 16)])
@pytest.mark.parametrize("upper,unit", [(True, False), (False, True)])
def test_triangular_matches_cpu_oracle(batched_device, interleaved, width, rows, upper, unit):
    device = batched_device
    system, rhs = _operands(width, rows, device, interleaved)
    if not upper:
        system = system.mT.clone()
    system = system.masked_fill(torch.ones_like(system, dtype=torch.bool).tril(-1) if upper else
                                torch.ones_like(system, dtype=torch.bool).triu(1), torch.nan)
    if unit:
        system.diagonal(dim1=-2, dim2=-1).fill_(torch.nan)
    assert native.solve_triangular_supported(system, rhs, upper=upper, unitriangular=unit)
    expected = torch.linalg.solve_triangular(system.cpu(), rhs.cpu(), upper=upper, unitriangular=unit)
    actual = native.solve_triangular(system, rhs, upper=upper, unitriangular=unit)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-13, atol=1e-14)
    assert actual.device == device


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("width,rows", [(256, 8), (256, 16), (8192, 8), (12288, 16)])
def test_triangular_extended_widths_match_torch(batched_device, interleaved, width, rows):
    device = batched_device
    system, rhs = _operands(width, rows, device, interleaved)
    assert native.solve_triangular_supported(system, rhs, upper=True)
    expected = torch.linalg.solve_triangular(system, rhs, upper=True)
    actual = native.solve_triangular(system, rhs, upper=True)
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-14)
    assert actual.device == device and actual.dtype == torch.float64


@pytest.mark.parametrize("width,rows", [(248, 8), (240, 16), (12296, 8), (12304, 16)])
def test_triangular_width_envelope_rejects_unmeasured_shapes(device, width, rows):
    batch = width // rows
    system = torch.empty(1, dtype=torch.float64, device=device).expand(batch, rows, rows)
    rhs = torch.empty(1, dtype=torch.float64, device=device).expand(batch, rows, width)
    assert not native.solve_triangular_supported(system, rhs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows,width", [(7, 31), (16, 257), (24, 1025), (31, 65), (32, 193)])
@pytest.mark.parametrize("column_major,upper", [(False, False), (True, True)])
def test_matrix_solve_reads_sliced_factor_and_dense_rhs(device, dtype, rows, width, column_major, upper):
    generator = torch.Generator().manual_seed(rows)
    factor = torch.randn((rows * 2 + 1, rows * 3), generator=generator, dtype=dtype).to(device)
    factor = factor[1::2, ::3].mT
    factor.mul_(0.05)
    unused = torch.ones((rows, rows), dtype=torch.bool, device=device)
    factor.masked_fill_(unused.tril(-1) if upper else unused.triu(1), torch.nan)
    unit = rows % 2 != 0
    factor.diagonal().fill_(torch.nan if unit else 1.5)
    shape = (width, rows) if column_major else (rows, width)
    rhs = torch.randn(shape, generator=generator, dtype=dtype).to(device)
    if column_major:
        rhs = rhs.mT
    expected = torch.linalg.solve_triangular(factor.cpu().double(), rhs.cpu().double(), upper=upper, unitriangular=unit)
    result = try_gpu("solve_triangular", factor, rhs, upper=upper, unitriangular=unit)
    if torch.version.hip is None and dtype == torch.float64 and rows == 32 and column_major:
        assert result is None
        result = linalg_dispatch("solve_triangular", factor, rhs, upper=upper, unitriangular=unit)
    else:
        assert result is not None and result.is_contiguous()
    assert result.dtype == dtype and result.device == device
    tolerance = 1e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(result.cpu().double(), expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("rows,width", [(25, 7), (28, 65), (24, 1025), (28, 1025)])
@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matrix_solve_reads_padded_rhs_views(device, dtype, rows, width, column_major):
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        rng = torch.Generator(device=device).manual_seed(697)
        factor = torch.randn((rows, rows), device=device, dtype=dtype, generator=rng) * 0.04
        factor.diagonal().fill_(1.5)
        if column_major:
            storage = torch.full((width + 2, rows + 5), torch.nan, device=device, dtype=dtype)
            rhs = storage[1:-1, 2:rows + 2].mT
        else:
            storage = torch.full((rows + 2, width + 5), torch.nan, device=device, dtype=dtype)
            rhs = storage[1:-1, 2:width + 2]
        rhs.copy_(torch.randn(rhs.shape, device=device, dtype=dtype, generator=rng))
        assert not rhs.is_contiguous()
        actual = try_gpu("solve_triangular", factor, rhs, upper=column_major)
        blackwell = not supported_device(factor)
        if blackwell and dtype == torch.float64 and rows == 28 and width == 1025:
            assert actual is None
            actual = linalg_dispatch("solve_triangular", factor, rhs, upper=column_major)
        else:
            assert actual is not None and actual.is_contiguous()
    stream.synchronize()
    expected = torch.linalg.solve_triangular(factor.cpu().double(), rhs.cpu().double(), upper=column_major)
    tolerance = 1e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(actual.cpu().double(), expected, rtol=tolerance, atol=tolerance)
    assert storage[0].isnan().all() and storage[-1].isnan().all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows", [24, 32])
@pytest.mark.parametrize("upper", [False, True])
def test_matrix_solve_matches_across_warp_width(device, dtype, rows, upper):
    generator = torch.Generator(device=device).manual_seed(rows)
    factor = torch.randn((rows, rows), device=device, dtype=dtype, generator=generator) * 0.05
    triangle = torch.triu(torch.ones_like(factor, dtype=torch.bool), 1)
    if not upper:
        triangle = triangle.mT
    factor = torch.where(triangle, factor, torch.zeros_like(factor))
    factor.diagonal().fill_(2.0)
    rhs = torch.randn((rows, 1025), device=device, dtype=dtype, generator=generator)
    if not native.solve_triangular_supported(factor, rhs, upper=upper):
        pytest.skip("wide RHS is outside the measured envelope on this device")

    narrow = native.solve_triangular(factor, rhs[:, :48].contiguous(), upper=upper)
    wide = native.solve_triangular(factor, rhs, upper=upper)

    assert torch.equal(narrow, wide[:, :48])


def test_triangular_rejects_rhs_without_a_unit_stride(device):
    matrix = torch.eye(28, device=device)
    rhs = torch.empty((56, 128), device=device)[::2, ::2]
    assert not native.solve_triangular_supported(matrix, rhs)


@pytest.mark.parametrize("dtype,exponents", [(torch.float32, (-130, 127)), (torch.float64, (-1025, 1023))])
@pytest.mark.parametrize("rows,width", [(4, 257), (24, 65)])
def test_matrix_solve_extreme_reciprocal_preserves_quotient(device, dtype, exponents, rows, width):
    diagonal = torch.tensor([2.0**power for power in exponents] * (rows // 2), dtype=dtype, device=device)
    factor = torch.diag(diagonal)
    rhs = diagonal.expand(width, -1).contiguous().mT
    result = native.solve_triangular(factor, rhs)
    torch.testing.assert_close(result, torch.ones_like(rhs), atol=0, rtol=0)


def test_quantizer_dispatch_uses_matrix_view_kernel(device, monkeypatch):
    from gptqmodel.utils import triangular

    rows, width = 24, 1025
    factor = torch.eye(rows + 6, device=device)[3:-3, 3:-3].mT
    rhs = torch.randn(width, rows, device=device).mT

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("the measured matrix should use the direct view kernel")

    monkeypatch.setattr(triangular._native, "triangular_solve", unexpected_fallback)
    monkeypatch.setattr(torch.linalg, "solve_triangular", unexpected_fallback)
    result = triangular.solve_triangular(factor, rhs)
    assert result.is_contiguous()
    torch.testing.assert_close(result, rhs, atol=0, rtol=0)


def test_triangular_extreme_reciprocal_preserves_quotient(batched_device):
    device = batched_device
    batch, rows, width = 64, 8, 512
    diagonal = torch.tensor([2.0**-1025, 2.0**1023] * 4, dtype=torch.float64, device=device)
    system = torch.diag(diagonal).expand(batch, -1, -1)
    rhs = diagonal.reshape(1, rows, 1).expand(batch, rows, width).contiguous()
    result = native.solve_triangular(system, rhs)
    torch.testing.assert_close(result, torch.ones_like(rhs), atol=0, rtol=0)


def test_triangular_fallback_envelope(device):
    system, rhs = _operands(512, 8, device, True)
    assert not native.solve_triangular_supported(system, rhs[..., :-1])
    assert not native.solve_triangular_supported(system, rhs[..., :0])
    assert not native.solve_triangular_supported(system, rhs, left=False)
    assert not native.solve_triangular_supported(system, rhs.requires_grad_())
    with pytest.raises(ValueError, match="outside the CUDA/HIP triangular solve envelope"):
        native.solve_triangular(system, rhs)


def test_triangular_yaqa_dispatch_uses_view_kernel(batched_device, monkeypatch):
    from gptqmodel.utils.triangular import solve_triangular

    device = batched_device
    system, rhs = _operands(512, 8, device, True)
    expected = torch.linalg.solve_triangular(system.cpu(), rhs.cpu(), upper=True)
    load_kernel = native.load_kernel
    seen = []

    def record(name, device=None):
        seen.append(name)
        return load_kernel(name, device)

    monkeypatch.setattr(native, "load_kernel", record)
    actual = solve_triangular(system, rhs, upper=True)
    assert seen == ["solve_triangular"]
    assert actual.stride() == rhs.stride()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-13, atol=1e-14)


def test_triangular_captures_current_stream(batched_device):
    device = batched_device
    system, rhs = _operands(512, 8, device, True)
    expected = native.solve_triangular(system, rhs, upper=True)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = native.solve_triangular(system, rhs, upper=True)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype,rows,width", [(torch.float64, 24, 65), (torch.float32, 24, 1025)])
def test_matrix_solve_captures_padded_rhs_and_replays_new_values(device, dtype, rows, width):
    factor = torch.eye(rows, dtype=dtype, device=device) * 2
    rhs = torch.empty((width, rows + 3), dtype=dtype, device=device)[:, :rows].mT
    rhs.fill_(2)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        assert try_gpu("solve_triangular", factor, rhs) is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = linalg_dispatch("solve_triangular", factor, rhs)
    rhs.fill_(6)
    graph.replay()
    torch.testing.assert_close(captured, torch.full_like(rhs, 3), rtol=0, atol=0)


def test_matrix_solve_uses_the_input_cuda_architecture():
    if torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires both CUDA architectures")
    devices = {
        torch.cuda.get_device_capability(ordinal): torch.device("cuda", ordinal)
        for ordinal in range(torch.cuda.device_count())
        if supported_device(torch.empty(0, device=f"cuda:{ordinal}"), kernel="solve_triangular")
    }
    if (8, 9) not in devices or (12, 0) not in devices:
        pytest.skip("requires both RTX 4090 and RTX 5090")

    ada, blackwell = devices[(8, 9)], devices[(12, 0)]
    for current, operand in ((ada, blackwell), (blackwell, ada)):
        with torch.cuda.device(current):
            factor = torch.eye(24, device=operand) * 2
            rhs = torch.full((65, 24), 6.0, device=operand).mT
            solution = try_gpu("solve_triangular", factor, rhs)
            assert solution is not None and solution.device == operand
            torch.testing.assert_close(solution, torch.full_like(rhs, 3), rtol=0, atol=0)
            feedback_factor = torch.eye(512, dtype=torch.float64, device=operand) * 2
            feedback = native.try_cptc_feedback(feedback_factor, 8)
            assert feedback is not None and feedback.device == operand
            assert torch.cuda.current_device() == current.index


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("width,rows", [(520, 8), (528, 16), (768, 8), (1024, 16), (2048, 8), (4096, 16)])
def test_fused_feedback_matches_strided_fp64_solve(batched_device, interleaved, width, rows):
    device = batched_device
    system, rhs = _operands(width, rows, device, interleaved)
    factor = rhs.permute(2, 0, 1).reshape(width, width)
    groups = width // rows
    diagonal = torch.arange(groups, device=device)
    expected = torch.linalg.solve_triangular(system, rhs, upper=True).permute(2, 0, 1).reshape(width, width)
    expected.view(groups, rows, groups, rows)[diagonal, :, diagonal, :] = 0
    actual = native.try_cptc_feedback(factor, rows)
    assert actual is not None and actual.is_contiguous() and actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("width,rows", [(256, 8), (12288, 16)])
def test_fused_feedback_extended_width_boundaries(batched_device, interleaved, width, rows):
    device = batched_device
    system, rhs = _operands(width, rows, device, interleaved)
    factor = rhs.permute(2, 0, 1).reshape(width, width)
    groups = width // rows
    diagonal = torch.arange(groups, device=device)
    expected = torch.linalg.solve_triangular(system, rhs, upper=True).permute(2, 0, 1).reshape(width, width)
    expected.view(groups, rows, groups, rows)[diagonal, :, diagonal, :] = 0
    actual = native.try_cptc_feedback(factor, rows)
    assert actual is not None
    torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=1e-12)


def test_fused_feedback_preserves_nonfinite_propagation(batched_device):
    device = batched_device
    width, rows = 512, 8
    system, rhs = _operands(width, rows, device, True)
    factor = rhs.permute(2, 0, 1).view(width, width)
    factor[rows + 1, rows] = torch.nan
    groups = width // rows
    diagonal = torch.arange(groups, device=device)
    expected = native.solve_triangular(system, rhs, upper=True).permute(2, 0, 1).view(width, width)
    expected.view(groups, rows, groups, rows)[diagonal, :, diagonal, :] = 0
    actual = native.try_cptc_feedback(factor, rows)
    torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0, equal_nan=True)


def test_fused_feedback_replays_on_the_current_stream(batched_device):
    device = batched_device
    width, rows = 512, 16
    _, rhs = _operands(width, rows, device, True)
    factor = rhs.permute(2, 0, 1).reshape(width, width)
    assert native.try_cptc_feedback(factor, rows) is not None
    assert native.try_cptc_feedback(factor, 7) is None
    assert native.try_cptc_feedback(factor[:-1, :-1], rows) is None
    assert native.try_cptc_feedback(factor[:0, :0], rows) is None
    assert native.try_cptc_feedback(torch.eye(128, dtype=torch.float64, device=device), rows) is None
    oversized = torch.empty((1, 1), dtype=torch.float64, device=device).expand(12304, 12304)
    assert native.try_cptc_feedback(oversized, rows) is None
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = native.try_cptc_feedback(factor, rows)
    factor[rows, 0].add_(0.1)
    graph.replay()
    expected = native.try_cptc_feedback(factor, rows)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
