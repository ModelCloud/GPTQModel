# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_solve_triangular as native
from gptqmodel_torch.linalg._gpu_bridge import KernelBuildError, supported_device


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    device = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty((), device=device)):
        pytest.skip("requires an RTX 4090 or Radeon AI PRO R9700")
    try:
        native.load_kernel("solve_triangular")
    except KernelBuildError as error:
        pytest.skip(str(error))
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
def test_triangular_matches_cpu_oracle(device, interleaved, width, rows, upper, unit):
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


def test_triangular_extreme_reciprocal_preserves_quotient(device):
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


def test_triangular_yaqa_dispatch_uses_view_kernel(device, monkeypatch):
    from gptqmodel.utils.triangular import solve_triangular

    system, rhs = _operands(512, 8, device, True)
    expected = torch.linalg.solve_triangular(system.cpu(), rhs.cpu(), upper=True)
    load_kernel = native.load_kernel
    seen = []

    def record(name):
        seen.append(name)
        return load_kernel(name)

    monkeypatch.setattr(native, "load_kernel", record)
    actual = solve_triangular(system, rhs, upper=True)
    assert seen == ["solve_triangular"]
    assert actual.stride() == rhs.stride()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-13, atol=1e-14)


def test_triangular_captures_current_stream(device):
    system, rhs = _operands(512, 8, device, True)
    expected = native.solve_triangular(system, rhs, upper=True)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = native.solve_triangular(system, rhs, upper=True)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("width,rows", [(520, 8), (528, 16), (768, 8), (1024, 16), (2048, 8), (4096, 16)])
def test_fused_feedback_matches_strided_fp64_solve(device, interleaved, width, rows):
    system, rhs = _operands(width, rows, device, interleaved)
    factor = rhs.permute(2, 0, 1).reshape(width, width)
    groups = width // rows
    diagonal = torch.arange(groups, device=device)
    expected = native.solve_triangular(system, rhs, upper=True).permute(2, 0, 1).reshape(width, width)
    expected.view(groups, rows, groups, rows)[diagonal, :, diagonal, :] = 0
    actual = native.try_cptc_feedback(factor, rows)
    assert actual is not None and actual.is_contiguous() and actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)


def test_fused_feedback_preserves_nonfinite_propagation(device):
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


def test_fused_feedback_replays_on_the_current_stream(device):
    width, rows = 512, 16
    _, rhs = _operands(width, rows, device, True)
    factor = rhs.permute(2, 0, 1).reshape(width, width)
    assert native.try_cptc_feedback(factor, rows) is not None
    assert native.try_cptc_feedback(factor, 7) is None
    assert native.try_cptc_feedback(factor[:-1, :-1], rows) is None
    assert native.try_cptc_feedback(factor[:0, :0], rows) is None
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = native.try_cptc_feedback(factor, rows)
    factor[rows, 0].add_(0.1)
    graph.replay()
    expected = native.try_cptc_feedback(factor, rows)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
