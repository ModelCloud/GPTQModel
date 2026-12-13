# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and fallback coverage for the native CUDA and HIP vector norms."""

import math

import pytest
import torch

from gptqmodel_torch.linalg._gpu_bridge import supported_device
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu
from gptqmodel_torch.linalg._gpu_vector_norm import range_safe_vector_norm_rows, vector_norm, vector_norm_supported


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    x = torch.empty(0, device="cuda")
    if not supported_device(x):
        pytest.skip("requires RTX 4090 or Radeon AI PRO R9700")
    return x.device


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("contiguous", [True, False])
def test_range_safe_row_norm_keeps_native_path_for_mixed_magnitudes(device, dtype, contiguous, monkeypatch):
    rows = torch.ones((6, 2048), dtype=dtype)
    rows[1].zero_()
    rows[1, 17] = 2.0**70
    rows[2].fill_(2.0**126)
    rows[3].fill_(2.0**-100)
    rows[4, 19] = float("inf")
    rows[5, 7] = float("nan")
    expected = torch.linalg.vector_norm(rows.double(), dim=1)
    x = rows.to(device) if contiguous else rows.T.contiguous().to(device).T

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("mixed-magnitude norms must stay on the native path")

    monkeypatch.setattr(torch.linalg, "vector_norm", unexpected_fallback)
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        actual = range_safe_vector_norm_rows(x).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["row_major", "column_major", "padded_columns"])
def test_range_safe_norm_preserves_mixed_subnormal_square_energy(device, dtype, layout):
    rows, width = 1025, 2051
    values = torch.ones((rows, width), dtype=dtype)
    values[1].fill_(2.0**-75)
    values[1, 0] = 2.0**-63
    values[2].fill_(2.0**-100)
    values[3].fill_(2.0**70)
    values[4, -1] = torch.nan
    values[5, -1] = torch.inf
    expected = torch.linalg.vector_norm(values.double(), dim=1)
    if layout == "row_major":
        operand = values.to(device)
    else:
        padding = 5 if layout == "padded_columns" else 0
        backing = torch.empty((width, rows + 2 * padding), device=device, dtype=dtype)
        operand = backing[:, padding:padding + rows].mT
        operand.copy_(values)
    result = range_safe_vector_norm_rows(operand)
    assert result.dtype == torch.float64 and result.device == device
    torch.testing.assert_close(result.cpu(), expected, rtol=1e-7, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("order", [2, math.inf])
def test_row_norm_matches_torch_and_wide_oracle(device, dtype, order):
    shape = (32, 64, 8192) if dtype != torch.float32 else (16, 64, 11008)
    x = torch.randn(shape, device=device, dtype=dtype)
    kwargs = {"ord": order, "dim": -1, "keepdim": True, "dtype": torch.float32}
    actual = try_gpu("vector_norm", x, **kwargs)
    assert actual is not None
    assert actual.shape == (*shape[:-1], 1)
    assert actual.dtype == kwargs["dtype"]
    assert actual.device == x.device
    torch.testing.assert_close(actual, torch.linalg.vector_norm(x, **kwargs), rtol=1e-6, atol=1e-6)
    wide = torch.linalg.vector_norm(x.to(device="cpu", dtype=torch.float64), **{**kwargs, "dtype": None})
    torch.testing.assert_close(actual.cpu(), wide.float(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_global_norm_interleaved_tiles(device, dtype):
    shape = (4096, 4096) if dtype == torch.float32 else (4096, 8192)
    if torch.version.hip and dtype == torch.bfloat16:
        shape = (2048, 4096)
    x = torch.arange(shape[1], device=device, dtype=torch.float32).expand(shape).div(shape[1]).to(dtype)
    # Float input expand().div() and conversion give contiguous values. This
    # scale pattern varies both across lanes and across work assigned to a CTA.
    x[1::3].mul_(4)
    actual = try_gpu("vector_norm", x, keepdim=True, dtype=torch.float32)
    assert actual is not None
    assert actual.shape == (1, 1)
    torch.testing.assert_close(actual, torch.linalg.vector_norm(x, keepdim=True, dtype=torch.float32),
                               rtol=1e-6, atol=1e-6)
    reference = torch.linalg.vector_norm(x.to(device="cpu", dtype=torch.float64), keepdim=True)
    torch.testing.assert_close(actual.cpu(), reference.float(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("ord", [2, math.inf])
def test_nonfinite_zero_and_end_of_row(device, ord):
    x = torch.zeros((1024, 11008), device=device)
    x[0, -1] = float("inf")
    x[1, 1] = float("inf")
    x[1, -1] = float("nan")
    x[2, 0] = -0.0
    x[3, -1] = -1e-12
    x[4, -1] = 1e24
    norm = vector_norm(x, ord=ord, dim=1)
    torch.testing.assert_close(norm, torch.linalg.vector_norm(x, ord=ord, dim=1),
                               rtol=1e-6, atol=0, equal_nan=True)
    assert not torch.signbit(norm[2]).item()


def test_empty_grad_strided_and_unaligned_dispatch(device):
    source = torch.zeros((1024, 11008), device=device)
    unaligned = torch.empty(source.numel() + 1, device=device)[1:].view_as(source).zero_()
    for x in (source[:0], source[:, ::2], unaligned, source.requires_grad_()):
        assert not vector_norm_supported(x, dim=-1)
        assert try_gpu("vector_norm", x, dim=-1) is None
        torch.testing.assert_close(linalg_dispatch("vector_norm", x, dim=-1), torch.linalg.vector_norm(x, dim=-1))
    with pytest.raises(ValueError, match="validated CUDA/ROCm envelope"):
        vector_norm(source[:0], dim=-1)


def test_dlpack_contiguous_with_unaligned_base_pointer(device):
    source = torch.empty(1024 * 11008 + 1, device=device)[1:].view(1024, 11008).fill_(3)
    x = torch.from_dlpack(torch.utils.dlpack.to_dlpack(source))
    assert x.storage_offset() == 0 and x.data_ptr() % 16
    assert vector_norm_supported(x, dim=-1)
    actual = vector_norm(x, dim=-1)
    torch.testing.assert_close(actual, torch.linalg.vector_norm(x, dim=-1), rtol=0, atol=0)


def test_graph_replay_and_autocast_on_current_stream(device):
    x = torch.full((2048, 8192), 2, device=device, dtype=torch.bfloat16)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16):
        baseline = vector_norm(x, ord=math.inf, dim=-1)
        assert baseline.dtype == torch.float32
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = vector_norm(x, ord=math.inf, dim=-1)
    with torch.cuda.stream(stream):
        x.fill_(-3)
        graph.replay()
        expected = torch.linalg.vector_norm(x, ord=math.inf, dim=-1)
    stream.synchronize()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape,dtype", [
    ((170, 6144), torch.float32),
    ((341, 6144), torch.float16),
    ((768, 12288), torch.float32),
    ((1536, 14336), torch.bfloat16),
])
@pytest.mark.parametrize("order", [2, math.inf])
def test_swept_row_norm_shapes_use_native_dispatch(device, shape, dtype, order):
    x = torch.randn(shape, device=device, dtype=dtype)
    kwargs = {"ord": order, "dim": -1, "keepdim": True, "dtype": torch.float32 if order == 2 else None}
    actual = try_gpu("vector_norm", x, **kwargs)
    assert actual is not None
    expected = torch.linalg.vector_norm(x.double(), ord=order, dim=-1, keepdim=True)
    torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=1e-6, atol=1e-6)
