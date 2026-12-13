# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Numerical and stream contracts for CUDA/HIP Cholesky."""

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_cholesky as gpu
from gptqmodel_torch.linalg._gpu_bridge import KernelBuildError, load_kernel, supported_device
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


@pytest.fixture(scope="module")
def accelerator():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA/ROCm GPU")
    device = torch.device("cuda")
    if not supported_device(torch.empty((), device=device)):
        pytest.skip("requires RTX 4090 or R9700")
    try:
        load_kernel("cholesky")
    except KernelBuildError as error:
        pytest.skip(str(error))
    return device


@pytest.mark.parametrize(
    "n,dtype,batch",
    [(7, torch.float32, 2), (13, torch.float32, 3), (16, torch.float64, 1),
     (31, torch.float32, 7), (512, torch.float64, 1), (576, torch.float64, 1)],
)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_ex_against_fp64_factor(accelerator, n, dtype, batch, upper):
    generator = torch.Generator("cpu").manual_seed(4491)
    shape = (n, n) if batch == 1 else (batch, n, n)
    inputs = torch.randn(shape, generator=generator, dtype=torch.float64)
    matrix = (inputs @ inputs.mT + torch.eye(n, dtype=torch.float64) * (n * 0.01)).to(dtype)
    oracle = torch.linalg.cholesky(matrix.double(), upper=upper)
    unused = torch.ones((n, n), dtype=torch.bool).tril(-1) if upper else torch.ones((n, n), dtype=torch.bool).triu(1)
    matrix.masked_fill_(unused, float("nan"))
    reference_input = matrix.to(accelerator)
    # Exercise the column-major path independently of the requested triangle.
    if batch == 1 and upper:
        reference_input = reference_input.mT.contiguous().mT
    assert gpu.cholesky_ex_supported(reference_input, upper=upper)
    output = gpu.cholesky_ex(reference_input, upper=upper)
    assert output.info.dtype == torch.int32 and output.info.device == reference_input.device
    assert output.info.shape == matrix.shape[:-2]
    assert not output.info.any().item()
    assert output.L.dtype == dtype and output.L.device == reference_input.device
    torch.testing.assert_close(reference_input.cpu(), matrix, atol=0, rtol=0, equal_nan=True)
    relative = (output.L.cpu().double() - oracle).norm() / oracle.norm()
    assert relative < (1e-6 if dtype == torch.float32 else 1e-14)
    assert not output.L.cpu().masked_select(unused).any().item()


@pytest.mark.parametrize("size", [8, 24, 32])
def test_cholesky_ex_batch_failure_status(accelerator, size):
    matrix = torch.eye(size, device=accelerator).expand(3, -1, -1).clone()
    matrix[1, 3, 3] = -1
    matrix[2, size - 1, size - 1] = 0
    result = gpu.cholesky_ex(matrix)
    expected = torch.linalg.cholesky_ex(matrix)
    torch.testing.assert_close(result.info, expected.info, rtol=0, atol=0)
    assert result.info.tolist() == [0, 4, size]
    with pytest.raises(torch.linalg.LinAlgError, match="Batch element 1.+order 4"):
        linalg_dispatch("cholesky_ex", matrix, check_errors=True)


def test_cholesky_ex_blocked_failure_status(accelerator):
    matrix = torch.eye(512, dtype=torch.float64, device=accelerator)
    matrix[477, 477] = 0
    result = gpu.cholesky_ex(matrix)
    assert result.info.item() == torch.linalg.cholesky_ex(matrix).info.item() == 478


def test_cholesky_ex_on_calling_stream(accelerator):
    stream = torch.cuda.Stream(device=accelerator)
    with torch.cuda.stream(stream):
        matrix = 4 * torch.eye(8, device=accelerator)
        result = gpu.cholesky_ex(matrix)
        event = stream.record_event()
    event.synchronize()
    assert result.info.item() == 0
    torch.testing.assert_close(result.L.cpu(), 2 * torch.eye(8), rtol=0, atol=0)


def test_cholesky_ex_rejects_cpu():
    assert not gpu.cholesky_ex_supported(torch.eye(8))


def test_cholesky_ex_rejects_autograd_and_invalid_layout(accelerator):
    matrix = torch.eye(8, device=accelerator)
    assert not gpu.cholesky_ex_supported(matrix.requires_grad_())
    assert not gpu.cholesky_ex_supported(torch.empty((2, 0, 0), device=accelerator))
    assert not gpu.cholesky_ex_supported(torch.empty((2, 3), device=accelerator))
    assert not gpu.cholesky_ex_supported(torch.empty((8, 16), device=accelerator)[:, ::2])
    assert not gpu.cholesky_ex_supported(matrix.detach().half())


def test_cholesky_checks_status_and_returns_factor(accelerator):
    lower = torch.tensor([[2.0, 0.0], [0.25, 1.0]], device=accelerator)
    matrix = lower @ lower.mT
    assert gpu.cholesky_supported(matrix, upper=True)
    torch.testing.assert_close(gpu.cholesky(matrix, upper=True), lower.mT, atol=0, rtol=0)
    matrix[-1, -1] = -1
    with pytest.raises(torch.linalg.LinAlgError, match="linalg.cholesky.+order 2"):
        gpu.cholesky(matrix, upper=True)


@pytest.mark.parametrize("n,checked", [(17, True), (22, True), (25, False), (32, False)])
def test_extended_small_fp32_dispatch(accelerator, n, checked):
    from gptqmodel_torch.linalg._gpu_dispatch import try_gpu

    matrix = torch.eye(n, device=accelerator).expand(7, -1, -1).clone() * 4
    op = "cholesky" if checked else "cholesky_ex"
    actual = try_gpu(op, matrix, upper=True)
    assert actual is not None
    factor = actual if checked else actual.L
    torch.testing.assert_close(factor, matrix * 0.5, rtol=0, atol=0)


@pytest.mark.parametrize("failed", [1, 33, 449])
def test_blocked_status_survives_until_the_last_tile(accelerator, failed):
    # The native entry accepts a partial final tile even when Python gates it.
    matrix = torch.eye(449, device=accelerator, dtype=torch.float64)
    matrix[failed - 1, failed - 1] = 0
    _, status = load_kernel("cholesky").factor(matrix, False)
    assert status.item() == failed


def test_blocked_cholesky_ex_graph_replays_on_the_current_stream(accelerator):
    n = 448 if torch.version.hip else 512
    matrix = torch.eye(n, device=accelerator, dtype=torch.float64)
    assert gpu.cholesky_ex_supported(matrix)
    stream = torch.cuda.Stream(device=accelerator)
    stream.wait_stream(torch.cuda.current_stream(device=accelerator))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = gpu.cholesky_ex(matrix)
    matrix.mul_(4)
    graph.replay()
    assert result.info.item() == 0
    torch.testing.assert_close(result.L, matrix * 0.5, rtol=0, atol=0)


@pytest.mark.parametrize(
    "n,batch,dtype",
    [(37, 5, torch.float32), (44, 3, torch.float64), (48, 65, torch.float32)],
)
@pytest.mark.parametrize("upper", [False, True])
def test_medium_cholesky_mixed_batch_reports_first_pivot(accelerator, n, batch, dtype, upper):
    from gptqmodel_torch.linalg._gpu_dispatch import try_gpu

    diagonal = 2 * torch.eye(n, dtype=dtype, device=accelerator)
    lower = diagonal + diagonal.roll(1, dims=0).tril(-1) / 8
    gram = (lower @ lower.mT).expand(batch, -1, -1).clone()
    gram[-1, -1, -1] = 0
    result = try_gpu("cholesky_ex", gram, upper=upper)
    assert result is not None
    assert result.info.tolist() == [0] * (batch - 1) + [n]
    expected = (lower.mT if upper else lower).expand_as(result.L[:-1])
    torch.testing.assert_close(result.L[:-1], expected, rtol=0, atol=0)
    with pytest.raises(torch.linalg.LinAlgError, match=rf"Batch element {batch - 1}.+order {n}"):
        linalg_dispatch("cholesky", gram, upper=upper)


@pytest.mark.parametrize("n", [288, 352, 480])
@pytest.mark.parametrize("upper", [False, True])
def test_additional_blocked_orders_fill_the_full_selected_triangle(accelerator, n, upper):
    from gptqmodel_torch.linalg._gpu_dispatch import try_gpu

    diagonal = 2 * torch.eye(n, dtype=torch.float64, device=accelerator)
    lower = diagonal + diagonal.roll(1, dims=0).tril(-1) / 8
    gram = lower @ lower.mT
    if not upper:
        gram = gram.mT.contiguous().mT
    measured = try_gpu("cholesky_ex", gram, upper=upper, check_errors=True)
    assert measured is not None
    torch.testing.assert_close(measured.L, lower.mT if upper else lower, rtol=0, atol=0)
