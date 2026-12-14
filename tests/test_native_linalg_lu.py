# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_lu as native
from gptqmodel_torch.linalg._gpu_bridge import supported_device
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or HIP GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty(0, device=device), kernel="lu"):
        pytest.skip("requires RTX 4090, RTX 5090, or Radeon AI PRO R9700")
    return device


def _system(batch, n, dtype, device):
    matrix = torch.randn(batch, n, n, dtype=dtype, device=device)
    matrix /= matrix.abs().sum(dim=-1, keepdim=True) * 2
    matrix += torch.eye(n, dtype=dtype, device=device)
    # Roll the dominant diagonal off the main diagonal to force pivot swaps.
    return matrix.roll(1, dims=-2)


def _assert_relative(actual, expected):
    relative = torch.linalg.vector_norm((actual.double() - expected).flatten(1), dim=-1)
    relative /= torch.linalg.vector_norm(expected.flatten(1), dim=-1)
    assert relative.max() < 1e-6


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n,batch,columns", [(8, 9, 1), (16, 128, 1), (32, 512, 1), (2, 7, 2)])
def test_solve_ex_matches_oracle_on_pivoted_jointq_shapes(device, dtype, n, batch, columns):
    matrix = _system(batch, n, dtype, device)
    rhs = torch.randn(batch, n, columns, dtype=dtype, device=device)
    result = native.solve_ex(matrix, rhs)
    assert result.result.dtype == dtype
    assert result.result.device == device
    assert result.info.dtype == torch.int32
    torch.testing.assert_close(result.info, torch.zeros_like(result.info))
    _assert_relative(result.result, torch.linalg.solve(matrix.double(), rhs.double()))


def test_solve_ex_singular_pivot_info(device):
    n = 16
    matrix = torch.eye(n, device=device).expand(2, -1, -1).clone()
    matrix[1, 4, 4] = 0
    rhs = torch.rand(2, n, 1, device=device)
    expected = torch.tensor([0, 5], dtype=torch.int32, device=device)
    torch.testing.assert_close(native.solve_ex(matrix, rhs).info, expected)
    with pytest.raises(torch.linalg.LinAlgError):
        native.solve_ex(matrix, rhs, check_errors=True)


def test_solve_ex_rejects_unqualified_inputs(device):
    matrix = torch.eye(16, device=device).expand(2, -1, -1).clone()
    rhs = torch.empty(2, 16, 1, device=device)
    assert not native.solve_ex_supported(matrix, rhs, left=False)
    assert not native.solve_ex_supported(matrix, rhs[0])
    assert not native.solve_ex_supported(matrix, rhs[..., 0])
    assert not native.solve_ex_supported(matrix[:0], rhs[:0])
    assert not native.solve_ex_supported(matrix.half(), rhs.half())
    assert not native.solve_ex_supported(matrix.requires_grad_(), rhs)


@pytest.mark.parametrize("columns", [1, 40])
def test_solve_ex_current_stream_and_graph(device, columns):
    # Warm the lazy compiler before capture, then ensure replay reads updated
    # operands from the capture stream and uses the stream for all launches.
    n = 8
    matrix = torch.eye(n, device=device).expand(8, -1, -1).clone()
    rhs = torch.ones(8, n, columns, device=device)
    native.solve_ex(matrix, rhs)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            answer = native.solve_ex(matrix, rhs)
        rhs.fill_(3)
        graph.replay()
        ready = stream.record_event()
    torch.cuda.current_stream(device).wait_event(ready)
    torch.testing.assert_close(answer.result, rhs)
    torch.testing.assert_close(answer.info, torch.zeros_like(answer.info))


def test_solve_matches_oracle_and_checks_singularity(device):
    matrix = _system(128, 16, torch.float32, device)
    rhs = torch.rand(128, 16, 1, device=device)
    _assert_relative(native.solve(matrix, rhs), torch.linalg.solve(matrix.double(), rhs.double()))
    matrix[0, 4].zero_()
    with pytest.raises(torch.linalg.LinAlgError):
        native.solve(matrix, rhs)


def _exl3_diagonal_blocks(matrix):
    batch, n, _ = matrix.shape
    packed = torch.empty(batch * n, batch * n, dtype=matrix.dtype, device=matrix.device)
    blocks = packed.view(batch, n, batch, n).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
    blocks.copy_(matrix)
    return blocks


def test_inv_ex_matches_oracle_on_strided_exl3_blocks(device):
    batch, n = 128, 16
    matrix = _system(batch, n, torch.float32, device).tril()
    matrix.diagonal(dim1=-2, dim2=-1).add_(2)
    blocks = _exl3_diagonal_blocks(matrix)
    assert not blocks.is_contiguous()

    result = native.inv_ex(blocks)
    assert result.inverse.dtype == blocks.dtype
    assert result.inverse.device == device
    torch.testing.assert_close(result.info, torch.zeros_like(result.info))
    _assert_relative(result.inverse, torch.linalg.inv(matrix.double()))


def test_inv_ex_singular_pivot_info(device):
    matrix = torch.eye(16, device=device).expand(2, -1, -1).clone()
    matrix[1, 4, 4] = 0
    expected = torch.tensor([0, 5], dtype=torch.int32, device=device)
    torch.testing.assert_close(native.inv_ex(matrix).info, expected)
    with pytest.raises(torch.linalg.LinAlgError):
        native.inv_ex(matrix, check_errors=True)


def test_inv_matches_oracle_and_checks_singularity(device):
    matrix = _system(128, 16, torch.float32, device)
    blocks = _exl3_diagonal_blocks(matrix)
    _assert_relative(native.inv(blocks), torch.linalg.inv(matrix.double()))
    blocks[0, 4].zero_()
    with pytest.raises(torch.linalg.LinAlgError):
        native.inv(blocks)


@pytest.mark.parametrize("n,batch,dtype", [(48, 512, torch.float32), (64, 256, torch.float64)])
def test_large_jointq_solve_matches_oracle_and_reports_singular_rows(device, n, batch, dtype):
    matrix = _system(batch, n, dtype, device)
    rhs = torch.randn(batch, n, 1, dtype=dtype, device=device)
    _assert_relative(native.solve(matrix, rhs), torch.linalg.solve(matrix.double(), rhs.double()))

    matrix[::2].copy_(torch.eye(n, dtype=dtype, device=device))
    matrix[::2, n // 2, n // 2] = 0
    result = native.solve_ex(matrix, rhs)
    expected_info = torch.zeros(batch, dtype=torch.int32, device=device)
    expected_info[::2] = n // 2 + 1
    torch.testing.assert_close(result.info, expected_info)
    _assert_relative(result.result[1::2], torch.linalg.solve(matrix[1::2].double(), rhs[1::2].double()))


def test_wide_single_rhs_envelope_admits_unaligned_batches(device):
    from gptqmodel_torch.linalg._gpu_bridge import _device_target

    def supported(n, batch, dtype):
        return native.solve_ex_supported(
            torch.empty((batch, n, n), dtype=dtype, device=device),
            torch.empty((batch, n, 1), dtype=dtype, device=device),
        )

    target = _device_target(device)
    for n in (33, 40, 48, 56, 60, 64):
        for dtype in (torch.float32, torch.float64):
            # Batches that are not multiples of 64 are the bulk of the gain.
            for batch in (2, 3, 17, 63):
                assert supported(n, batch, dtype), (target, n, batch, dtype)
            assert not supported(n, 513, dtype)
    if target == "gfx1201":
        # The R9700 keeps the low batches for every order but narrows above 96.
        for n in (33, 40, 44, 52):
            for dtype in (torch.float32, torch.float64):
                assert supported(n, 65, dtype) and supported(n, 96, dtype)
            assert not supported(n, 97, torch.float64)
        assert supported(52, 224, torch.float32) and not supported(52, 256, torch.float32)
        assert supported(64, 192, torch.float64) and not supported(64, 200, torch.float64)
        assert supported(64, 256, torch.float64) and supported(64, 512, torch.float64)
        assert supported(48, 512, torch.float32)
    else:
        for n in (33, 40, 48, 64):
            assert supported(n, 256, torch.float32) and supported(n, 256, torch.float64)
        assert not supported(40, 512, torch.float64)
    assert supported(33, 1, torch.float64)
    assert not supported(34, 64, torch.float32)


@pytest.mark.parametrize("n,batch,dtype", [
    (6, 257, torch.float64),
    (11, 31, torch.float32),
    (15, 257, torch.float64),
    (33, 64, torch.float64),
    (44, 192, torch.float32),
    (56, 320, torch.float32),
])
def test_sweep_single_rhs_strided_dispatch(device, n, batch, dtype):
    gen = torch.Generator(device=device).manual_seed(221)
    x = torch.randn((batch, n, n), dtype=dtype, device=device, generator=gen) * .02
    x.diagonal(dim1=-2, dim2=-1).add_(2)
    x = x.roll(1, dims=-2).mT.contiguous().mT
    rhs = torch.randn((batch, n, 1), dtype=dtype, device=device, generator=gen)
    expected = torch.linalg.solve(x.double(), rhs.double())
    result = try_gpu("solve_ex", x, rhs)
    assert result is not None and not result.info.any()
    _assert_relative(result.result, expected)
    _assert_relative(linalg_dispatch("solve", x, rhs), expected)
    x[-1].zero_()
    failed = linalg_dispatch("solve_ex", x, rhs)
    assert failed.info[-1].item() == 1
    assert not failed.info[:-1].any()


def test_multi_rhs_envelope_matches_the_measured_bands(device):
    from gptqmodel_torch.linalg._gpu_bridge import _device_target

    def supported(n, batch, columns, dtype):
        return native.solve_ex_supported(
            torch.empty((batch, n, n), dtype=dtype, device=device),
            torch.empty((batch, n, columns), dtype=dtype, device=device),
        )

    target = _device_target(device)
    for columns in (8, 16, 32, 64):
        # Orders through 16 are qualified everywhere and every width.
        assert supported(16, 1, columns, torch.float64)
        if target == "gfx1201":
            assert not supported(20, 1, columns, torch.float64)
            assert supported(32, 256, columns, torch.float32)
            assert not supported(32, 512, columns, torch.float32)
        else:
            assert supported(20, 1, columns, torch.float64)
            assert supported(24, 2, columns, torch.float64)
            assert not supported(24, 1, columns, torch.float64)
            assert not supported(28, 8, columns, torch.float64)
    if target == "sm_120":
        assert supported(24, 1, 8, torch.float32)
        assert not supported(28, 64, 8, torch.float32)
        assert supported(32, 128, 8, torch.float32)


@pytest.mark.parametrize("n,batch,columns,dtype", [
    (9, 9, 17, torch.float32),
    (16, 3, 16, torch.float64),
    (15, 9, 48, torch.float32),
    (32, 128, 64, torch.float32),
])
def test_multi_rhs_dispatch_matches_pivoted_oracle(device, n, batch, columns, dtype):
    matrix = _system(batch, n, dtype, device)
    rhs = torch.randn(batch, n, columns, dtype=dtype, device=device)
    expected = torch.linalg.solve(matrix.double(), rhs.double())
    result = try_gpu("solve_ex", matrix, rhs)
    assert result is not None and not result.info.any()
    assert result.result.stride(-2) == 1
    _assert_relative(result.result, expected)
    _assert_relative(linalg_dispatch("solve", matrix, rhs), expected)

    matrix[-1] = torch.eye(n, dtype=dtype, device=device)
    matrix[-1, n // 2, n // 2] = 0
    failed = linalg_dispatch("solve_ex", matrix, rhs)
    assert failed.info[-1].item() == n // 2 + 1
    assert not failed.info[:-1].any()
    with pytest.raises(torch.linalg.LinAlgError):
        linalg_dispatch("solve", matrix, rhs)


@pytest.mark.parametrize("n,dtype", [(8, torch.float64), (16, torch.float32), (28, torch.float32)])
def test_inverse_dispatch_on_mixed_strided_blocks(device, n, dtype):
    lower = torch.eye(n, dtype=dtype, device=device).expand(4, -1, -1).clone()
    lower[:, 1, 0] = 0.25
    lower[1, 1, 0] = 4  # Partial pivoting swaps rows.
    lower[2, 0, 1] = 0.5  # This block is dense.
    lower[3, 3, 3] = 0
    blocks = _exl3_diagonal_blocks(lower)
    result = try_gpu("inv_ex", blocks)
    assert result is not None
    assert result.inverse.stride(-2) == 1
    torch.testing.assert_close(result.info, torch.tensor([0, 0, 0, 4], device=device, dtype=torch.int32))
    _assert_relative(result.inverse[:3], torch.linalg.inv(lower[:3].double()))
    with pytest.raises(torch.linalg.LinAlgError):
        linalg_dispatch("inv", blocks)



def test_fp64_inverse_envelope_matches_the_measured_bands(device):
    from gptqmodel_torch.linalg._gpu_bridge import _device_target

    def supported(n, batch):
        return native.inv_ex_supported(torch.empty((batch, n, n), dtype=torch.float64, device=device))

    target = _device_target(device)
    if target == "gfx1201":
        # Orders through 16 keep winning out to batch 1024; 17-32 stop at 256.
        assert supported(16, 1024) and supported(32, 256) and supported(17, 256)
        assert not supported(16, 2048) and not supported(32, 384)
        assert not supported(33, 8)
    elif target == "sm_120":
        assert supported(16, 512) and not supported(17, 8)
    else:
        assert supported(24, 1) and supported(32, 8)
        assert not supported(25, 1) and not supported(32, 7) and not supported(33, 8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_strided_inverse_with_tiny_pivots_matches_dense_path(device, dtype):
    matrix = torch.eye(8, dtype=dtype, device=device).expand(3, -1, -1).clone()
    matrix[:, -1, -1] = torch.finfo(dtype).tiny / 16
    matrix[:, -1, 1] = 0.5
    expected = native.inv_ex(matrix)
    actual = native.inv_ex(_exl3_diagonal_blocks(matrix))
    torch.testing.assert_close(actual.info, expected.info)
    torch.testing.assert_close(actual.inverse, expected.inverse, rtol=0, atol=0, equal_nan=True)

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lu_strided_pivot_tie_and_rhs_thread_boundary(device, dtype):
    matrix = _system(129, 8, dtype, device)
    matrix[0].copy_(torch.eye(8, dtype=dtype, device=device))
    matrix[0, :2, :2] = torch.tensor([[2, 1], [-2, 1]], dtype=dtype, device=device)
    matrix = matrix.mT.contiguous().mT
    rhs = torch.randn(129, 8, 33, dtype=dtype, device=device)
    expected = torch.linalg.solve(matrix.cpu().double(), rhs.cpu().double()).to(device)
    factors = try_gpu("solve_ex", matrix, rhs)
    assert factors is not None and not factors.info.any()
    _assert_relative(factors.result, expected)
    matrix[-1].zero_()
    actual = linalg_dispatch("solve_ex", matrix, rhs)
    assert actual.info[-1].item() == 1
    assert not actual.info[:-1].any()
    _assert_relative(actual.result[:-1], expected[:-1])


def test_lu_uses_input_device_in_mixed_cuda_process(device):
    if torch.version.hip:
        pytest.skip("requires both CUDA targets")
    devices = {torch.cuda.get_device_capability(i): i for i in range(torch.cuda.device_count())}
    if (8, 9) not in devices or (12, 0) not in devices:
        pytest.skip("requires an RTX 4090 and RTX 5090")
    for target, current in [((12, 0), (8, 9)), ((8, 9), (12, 0))]:
        operand_device = torch.device("cuda", devices[target])
        matrix = torch.eye(8, dtype=torch.float64, device=operand_device) * 2
        rhs = torch.ones((8, 40), dtype=matrix.dtype, device=operand_device)
        with torch.cuda.device(devices[current]):
            solved = try_gpu("solve_ex", matrix, rhs)
            inverted = try_gpu("inv_ex", matrix)
            assert solved is not None and inverted is not None
            assert torch.cuda.current_device() == devices[current]
        assert solved.result.device == inverted.inverse.device == operand_device
        torch.testing.assert_close(solved.result, rhs / 2, rtol=0, atol=0)
        torch.testing.assert_close(inverted.inverse, matrix / 4, rtol=0, atol=0)
