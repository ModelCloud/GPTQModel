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
    device = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty((), device=device), kernel="cholesky"):
        pytest.skip("requires RTX 4090, RTX 5090, or R9700")
    try:
        load_kernel("cholesky", device)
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


@pytest.mark.parametrize("size", [8, 9, 16, 24, 31, 32])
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


def test_cholesky_dispatch_preserves_preallocated_outputs(accelerator):
    matrix = 4 * torch.eye(8, device=accelerator)
    storage = torch.empty_like(matrix)
    info = torch.empty((), dtype=torch.int32, device=accelerator)
    assert linalg_dispatch("cholesky", matrix, out=storage) is storage
    result = linalg_dispatch("cholesky_ex", matrix, out=(storage, info))
    assert result.L is storage and result.info is info and info.item() == 0
    torch.testing.assert_close(storage, matrix * 0.5, rtol=0, atol=0)
    assert linalg_dispatch("cholesky_ex", matrix, out=None).info.item() == 0


@pytest.mark.parametrize(
    "n,checked",
    [(17, True), (22, True), (25, True), (32, True), (17, False), (25, False), (32, False)],
)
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
    _, status = load_kernel("cholesky", matrix.device).factor(matrix, False)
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
    matrix[-2, -2] = -1
    graph.replay()
    assert result.info.item() == n - 1
    matrix[-2, -2] = 4
    graph.replay()
    assert result.info.item() == 0
    torch.testing.assert_close(result.L, matrix * 0.5, rtol=0, atol=0)


def test_cholesky_loads_the_input_cuda_architecture():
    if torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires RTX 4090 and RTX 5090 in one CUDA process")
    devices = {
        torch.cuda.get_device_capability(ordinal): torch.device("cuda", ordinal)
        for ordinal in range(torch.cuda.device_count())
        if supported_device(torch.empty(0, device=f"cuda:{ordinal}"), kernel="cholesky")
    }
    if (8, 9) not in devices or (12, 0) not in devices:
        pytest.skip("requires RTX 4090 and RTX 5090 in one CUDA process")
    ada, blackwell = devices[(8, 9)], devices[(12, 0)]
    for current, operand in ((ada, blackwell), (blackwell, ada)):
        with torch.cuda.device(current):
            matrix = 4 * torch.eye(288, dtype=torch.float64, device=operand)
            result = gpu.cholesky_ex(matrix)
            assert result.L.device == operand and result.info.item() == 0
            torch.testing.assert_close(result.L, matrix * 0.5, rtol=0, atol=0)
            assert torch.cuda.current_device() == current.index


def test_blocked_fp32_upper_factor(accelerator):
    order = 640
    diagonal = 2 * torch.eye(order, device=accelerator)
    lower = diagonal + diagonal.roll(1, dims=0).tril(-1) / 8
    matrix = lower @ lower.mT
    matrix.masked_fill_(torch.ones_like(matrix, dtype=torch.bool).tril(-1), float("nan"))
    if torch.version.hip:
        pytest.skip("this FP32 blocked shape is qualified on CUDA")
    assert gpu.cholesky_supported(matrix, upper=True)
    actual = linalg_dispatch("cholesky", matrix, upper=True)
    torch.testing.assert_close(actual, lower.mT, rtol=0, atol=0)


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


@pytest.mark.parametrize("n", [160, 224, 288, 352, 480, 1280])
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


def _spd_matrix(device, order, dtype):
    generator = torch.Generator(device="cpu").manual_seed(order)
    samples = torch.randn((order, order), generator=generator, dtype=torch.float64)
    matrix = samples @ samples.mT + order * torch.eye(order, dtype=torch.float64)
    return matrix.to(device=device, dtype=dtype)


def _band_support(device, dtype, upper, order):
    target = gpu._device_target(device)
    return gpu._in_bands(gpu._bands_for(target, dtype, upper), order) and not gpu._skipped(target, dtype, upper, order)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper", [False, True])
def test_measured_cholesky_bands_cover_every_edge(accelerator, dtype, upper):
    target = gpu._device_target(accelerator)
    bands = gpu._bands_for(target, dtype, upper)
    if not bands:
        pytest.skip(f"no measured bands for {target} {dtype} upper={upper}")
    tolerance = 1e-6 if dtype == torch.float32 else 1e-14
    for low, high in bands:
        for order in {low, high}:
            matrix = _spd_matrix(accelerator, order, dtype)
            assert gpu.cholesky_ex_supported(matrix, upper=upper)
            assert gpu.cholesky_supported(matrix, upper=upper) is _band_support(accelerator, dtype, upper, order)
            factors = gpu.cholesky_ex(matrix, upper=upper)
            assert not factors.info.any().item()
            oracle = torch.linalg.cholesky(matrix.double(), upper=upper)
            relative = (factors.L.double() - oracle).norm() / oracle.norm()
            assert relative < tolerance
            del matrix, factors, oracle
            torch.cuda.empty_cache()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper", [False, True])
def test_orders_outside_the_measured_bands_stay_on_torch(accelerator, dtype, upper):
    target = gpu._device_target(accelerator)
    bands = gpu._bands_for(target, dtype, upper)
    if not bands:
        pytest.skip(f"no measured bands for {target} {dtype} upper={upper}")
    candidates = {low - 1 for low, _ in bands} | {high + 1 for _, high in bands}
    checked_any = False
    for order in sorted(candidates):
        if order <= 32 or gpu._in_bands(bands, order):
            continue
        matrix = torch.eye(order, device=accelerator, dtype=dtype)
        assert not gpu.cholesky_ex_supported(matrix, upper=upper)
        checked_any = True
        del matrix
    if not checked_any:
        pytest.skip("every band edge abuts another measured band")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper", [False, True])
def test_aligned_orders_stay_on_torch(accelerator, dtype, upper):
    target = gpu._device_target(accelerator)
    skips = gpu._CHOLESKY_SKIPS.get((target, dtype, upper), ())
    if not skips:
        pytest.skip(f"no aligned-order exclusions for {target} {dtype} upper={upper}")
    bands = gpu._bands_for(target, dtype, upper)
    for low, high, step in skips:
        order = low
        while order <= high:
            matrix = torch.eye(order, dtype=dtype, device=accelerator)
            assert not gpu.cholesky_ex_supported(matrix, upper=upper)
            assert not gpu.cholesky_supported(matrix, upper=upper)
            for neighbor in (order - 1, order + 1):
                if gpu._in_bands(bands, neighbor):
                    adjacent = torch.eye(neighbor, dtype=dtype, device=accelerator)
                    assert gpu.cholesky_ex_supported(adjacent, upper=upper)
            del matrix
            order += step


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [16, 24, 32, 40, 48, 56, 64])
@pytest.mark.parametrize("upper", [False, True])
def test_medium_and_large_batches_match_fp64_oracle(accelerator, dtype, n, upper):
    batch = 4096 if n == 16 else (256 if n == 24 else (64 if n == 32 else 2))
    generator = torch.Generator(device="cpu").manual_seed(9000 + n)
    samples = torch.randn((batch, n, n), generator=generator, dtype=torch.float64)
    matrix = (samples @ samples.mT + torch.eye(n, dtype=torch.float64) * (n * 0.01)).to(
        device=accelerator, dtype=dtype
    )
    assert gpu.cholesky_ex_supported(matrix, upper=upper)
    assert gpu.cholesky_supported(matrix, upper=upper)
    actual = gpu.cholesky_ex(matrix, upper=upper)
    assert not actual.info.any().item()
    checked = gpu.cholesky(matrix, upper=upper)
    torch.testing.assert_close(checked, actual.L, atol=0, rtol=0)
    oracle = torch.linalg.cholesky(matrix.double(), upper=upper)
    relative = (actual.L.double() - oracle).norm() / oracle.norm()
    assert relative < (1e-6 if dtype == torch.float32 else 1e-14)
    del matrix, actual, checked, oracle
    torch.cuda.empty_cache()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper", [False, True])
def test_batched_cholesky_band_boundaries(accelerator, dtype, upper):
    target = gpu._device_target(accelerator)
    bands = gpu._BATCHED_BANDS.get((target, dtype), ())
    if not bands:
        pytest.skip(f"no batched bands for {target} {dtype}")

    def reference(order, batch):
        return any(
            order_low <= order <= order_high and batch_low <= batch <= batch_high
            for order_low, order_high, batch_low, batch_high in bands
        )

    for order_low, order_high, batch_low, batch_high in bands:
        for order in (order_low - 1, order_low, order_high, order_high + 1):
            for batch in (batch_low - 1, batch_low, batch_high, batch_high + 1):
                assert gpu._batched_supported(target, dtype, order, batch) is reference(order, batch)
    supported = 4 * torch.eye(4, dtype=dtype, device=accelerator).expand(65536, -1, -1).clone()
    result = gpu.cholesky_ex(supported)
    assert result.info.shape == (65536,)
    assert not result.info.any().item()
    torch.testing.assert_close(result.L[:4], supported[:4] * 0.5, rtol=0, atol=0)
    del supported, result
    matrix = torch.eye(4, dtype=dtype, device=accelerator).expand(65537, -1, -1).clone()
    assert not gpu.cholesky_ex_supported(matrix, upper=upper)
    del matrix
    torch.cuda.empty_cache()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [33, 48, 64])
@pytest.mark.parametrize("upper", [False, True])
def test_large_medium_batches_match_fp64_oracle(accelerator, dtype, n, upper):
    batch = 257
    generator = torch.Generator(device="cpu").manual_seed(11000 + n)
    samples = torch.randn((batch, n, n), generator=generator, dtype=torch.float64)
    matrix = (samples @ samples.mT + torch.eye(n, dtype=torch.float64) * (n * 0.01)).to(
        device=accelerator, dtype=dtype
    )
    assert gpu.cholesky_ex_supported(matrix, upper=upper)
    actual = gpu.cholesky_ex(matrix, upper=upper)
    assert not actual.info.any().item()
    checked = gpu.cholesky(matrix, upper=upper)
    torch.testing.assert_close(checked, actual.L, atol=0, rtol=0)
    oracle = torch.linalg.cholesky(matrix.double(), upper=upper)
    relative = (actual.L.double() - oracle).norm() / oracle.norm()
    assert relative < (1e-6 if dtype == torch.float32 else 1e-14)
    del matrix, actual, checked, oracle
    torch.cuda.empty_cache()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper", [False, True])
def test_batched_cholesky_batch_one_matches_fp64_oracle(accelerator, dtype, upper):
    for n in (17, 33, 46):
        matrix = _spd_matrix(accelerator, n, dtype).unsqueeze(0)
        assert gpu.cholesky_ex_supported(matrix, upper=upper)
        actual = gpu.cholesky_ex(matrix, upper=upper)
        assert actual.info.shape == (1,)
        assert not actual.info.any().item()
        checked = gpu.cholesky(matrix, upper=upper)
        torch.testing.assert_close(checked, actual.L, atol=0, rtol=0)
        oracle = torch.linalg.cholesky(matrix.double(), upper=upper)
        relative = (actual.L.double() - oracle).norm() / oracle.norm()
        assert relative < (1e-6 if dtype == torch.float32 else 1e-14)
        del matrix, actual, checked, oracle


@pytest.mark.parametrize("n", [65, 67, 97, 129])
@pytest.mark.parametrize("upper", [False, True])
def test_ragged_blocked_orders_match_fp64_oracle(accelerator, n, upper):
    matrix = _spd_matrix(accelerator, n, torch.float64)
    assert gpu.cholesky_ex_supported(matrix, upper=upper)
    actual = gpu.cholesky(matrix, upper=upper)
    oracle = torch.linalg.cholesky(matrix, upper=upper)
    relative = (actual - oracle).norm() / oracle.norm()
    assert relative < 1e-14


@pytest.mark.parametrize("order", [40, 44])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper", [False, True])
def test_column_major_medium_tiles(accelerator, order, dtype, upper):
    matrix = _spd_matrix(accelerator, order, dtype)
    unused = (
        torch.ones((order, order), dtype=torch.bool, device=accelerator).tril(-1)
        if upper
        else torch.ones((order, order), dtype=torch.bool, device=accelerator).triu(1)
    )
    masked = matrix.masked_fill(unused, float("nan"))
    column_major = masked.mT.contiguous().mT
    assert column_major.stride() == (1, order)
    if not gpu.cholesky_ex_supported(column_major, upper=upper):
        pytest.skip(f"order {order} is outside the measured upper={upper} band")
    actual = gpu.cholesky_ex(column_major, upper=upper).L
    oracle = torch.linalg.cholesky(matrix, upper=upper)
    relative = (actual.double() - oracle.double()).norm() / oracle.double().norm()
    assert relative < (1e-6 if dtype == torch.float32 else 1e-14)


def test_checked_cholesky_uses_the_input_device(accelerator):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible GPUs")
    other = torch.device("cuda", 1 if accelerator.index in (None, 0) else 0)
    current = torch.cuda.current_device()
    matrix = 4 * torch.eye(40, dtype=torch.float64, device=other)
    factor = gpu.cholesky(matrix, upper=True)
    assert factor.device == matrix.device
    torch.testing.assert_close(factor, 2 * torch.eye(40, dtype=torch.float64, device=other), rtol=0, atol=0)
    assert torch.cuda.current_device() == current


@pytest.mark.parametrize("order", [40, 56, 64])
@pytest.mark.parametrize("batch", [1, 3])
def test_checked_cholesky_failure_status(accelerator, order, batch):
    matrix = 4 * torch.eye(order, dtype=torch.float64, device=accelerator)
    if batch > 1:
        matrix = matrix.expand(batch, -1, -1).clone()
        matrix[-1, order - 3, order - 3] = 0
        expected = order - 2
        match = rf"Batch element {batch - 1}.+order {expected}"
    else:
        matrix[order - 3, order - 3] = 0
        expected = order - 2
        match = rf"linalg\.cholesky.+order {expected}"
    result = gpu.cholesky_ex(matrix)
    if batch > 1:
        assert result.info.tolist() == [0] * (batch - 1) + [expected]
    else:
        assert result.info.item() == expected
    with pytest.raises(torch.linalg.LinAlgError, match=match):
        gpu.cholesky(matrix)
