# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded-memory coverage for the CUDA/HIP vector norm fallback paths."""

import math

import pytest
import torch

from gptqmodel_torch.linalg import _gpu_vector_norm
from gptqmodel_torch.linalg._gpu_bridge import supported_device
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


def _cuda_peak_allocated_delta(call):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = call()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline, result


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    probe = torch.empty(0, device="cuda")
    if not supported_device(probe, kernel="vector_norm"):
        pytest.skip("requires RTX 4090, RTX 5090, or Radeon AI PRO R9700")
    return probe.device


def _tolerance(dtype):
    if dtype in (torch.float16, torch.bfloat16):
        return 2.0 * torch.finfo(dtype).eps
    if dtype == torch.float32:
        return 1e-5
    return 1e-10


def _assert_matches_oracle(actual, oracle, rtol=None):
    rtol = _tolerance(actual.dtype) if rtol is None else rtol
    torch.testing.assert_close(actual, oracle.to(actual.dtype), rtol=rtol, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("order", [0, 1, 2, math.inf, -math.inf, 3, -2])
def test_feature_axis_native_norms_bounded_and_accurate(device, dtype, order):
    requested = torch.float64
    rows, width = 2048, 2048
    x = torch.randn((rows, width), device=device, dtype=dtype)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=0, dtype=requested)
    )
    assert peak < 2 * 1024 * 1024
    assert actual.dtype == requested
    assert actual.shape == (width,)
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=0, dtype=torch.float64)
    _assert_matches_oracle(actual, oracle)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("order", [1, 2, math.inf, 3])
def test_feature_axis_split_rows_native_bounded(device, dtype, order):
    rows, width = 8193, 512
    x = torch.randn((rows, width), device=device, dtype=dtype)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=0, dtype=torch.float64)
    )
    assert peak < 4 * 1024 * 1024
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=0, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=0, equal_nan=True)


@pytest.mark.parametrize("order", [0, 1, 2, math.inf, -math.inf, 3, -2])
def test_feature_axis_native_special_values(device, order):
    rows, width = 4096, 1024
    x = torch.randn((rows, width), device=device, dtype=torch.float32)
    x[0].zero_()
    x[1].fill_(float("inf"))
    x[2].fill_(float("nan"))
    x[3].fill_(0.0)
    x[3, 0] = -0.0
    x[4].fill_(torch.finfo(torch.float32).max)
    x[5].fill_(torch.finfo(torch.float32).tiny)
    actual = linalg_dispatch("vector_norm", x, ord=order, dim=0, dtype=torch.float64)
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=0, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("order", [0, 1, 3, -math.inf])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_feature_axis_tiled_fallback_bounded(device, monkeypatch, dtype, order):
    monkeypatch.setattr(_gpu_vector_norm, "supported_device", lambda *args, **kwargs: False)
    rows, width = 2048, 4096
    x = torch.randn((rows, width), device=device, dtype=dtype)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=0, dtype=torch.float64)
    )
    assert peak < 40 * 1024 * 1024
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=0, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize(
    ("dtype", "order", "dim"),
    [
        (torch.float16, 2, -1),
        (torch.float16, math.inf, -1),
        (torch.float32, 2, -1),
        (torch.float32, math.inf, -1),
        (torch.float16, 2, None),
        (torch.float16, math.inf, None),
        (torch.float32, 2, None),
        (torch.float32, math.inf, None),
    ],
)
def test_fp64_native_last_and_global_norm_bounded(device, dtype, order, dim):
    rows, width = 4096, 4096
    x = torch.randn((rows, width), device=device, dtype=dtype)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=dim, dtype=torch.float64)
    )
    assert peak < 2 * 1024 * 1024
    assert actual.dtype == torch.float64
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=dim, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-12, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    ("dtype", "order", "dim"),
    [
        (torch.float16, 0, -1),
        (torch.float16, 1, -1),
        (torch.float16, -math.inf, -1),
        (torch.float32, 0, -1),
        (torch.float32, 1, -1),
        (torch.float32, -math.inf, -1),
        (torch.float16, 0, None),
        (torch.float16, 1, None),
        (torch.float16, 3, None),
        (torch.float32, 0, None),
        (torch.float32, 1, None),
        (torch.float32, 3, None),
    ],
)
def test_fp64_tiled_last_and_chunked_global_bounded(device, dtype, order, dim):
    rows, width = 4096, 8192
    x = torch.randn((rows, width), device=device, dtype=dtype)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=dim, dtype=torch.float64)
    )
    assert peak < 80 * 1024 * 1024
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=dim, dtype=torch.float64).to(
        torch.float64
    )
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_fp64_last_axis_non_vector_width_tiles(device):
    rows, width = 4096, 8193
    x = torch.randn((rows, width), device=device, dtype=torch.float32)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch(
            "vector_norm", x, ord=2, dim=-1, dtype=torch.float64, keepdim=True
        )
    )
    assert peak < 80 * 1024 * 1024
    assert actual.shape == (rows, 1)
    oracle = torch.linalg.vector_norm(x.double(), ord=2, dim=-1, dtype=torch.float64, keepdim=True)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=1e-10)


def test_global_chunked_handles_mixed_magnitudes_and_positive_orders(device):
    from gptqmodel_torch.linalg._gpu_vector_norm import vector_norm_fallback

    rows, width = 4096, 8192
    x = torch.randn(rows, width, device=device, dtype=torch.float32)
    x[0, 0] = 2.0**126
    x[0, 1] = 2.0**-100
    x[1, :] = 0.0
    x[2, 0] = float("inf")
    x[3, 0] = float("nan")
    for order in (0, 1, 3):
        assert vector_norm_fallback(x, ord=order, dim=None, dtype=torch.float64) is not None
        actual = linalg_dispatch(
            "vector_norm", x, ord=order, dim=None, dtype=torch.float64, keepdim=True
        )
        oracle = torch.linalg.vector_norm(
            x.double(), ord=order, dim=None, dtype=torch.float64, keepdim=True
        )
        torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=1e-10, equal_nan=True)
    for order in (-1, -2, 4):
        assert vector_norm_fallback(x, ord=order, dim=None, dtype=torch.float64) is None


@pytest.mark.parametrize("dim", [None, -1, 0])
@pytest.mark.parametrize("keepdim", [False, True])
def test_fp64_fallback_keepdim_shapes(device, dim, keepdim):
    rows, width = 4096, 4096
    x = torch.randn((rows, width), device=device, dtype=torch.float16)
    actual = linalg_dispatch(
        "vector_norm", x, ord=2, dim=dim, keepdim=keepdim, dtype=torch.float64
    )
    expected = torch.linalg.vector_norm(
        x, ord=2, dim=dim, keepdim=keepdim, dtype=torch.float64
    )
    assert actual.shape == expected.shape
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_feature_axis_padded_columns_and_keepdim(device, dtype):
    rows, width, pad = 4096, 2048, 64
    backing = torch.randn((rows, width + pad), device=device, dtype=dtype)
    x = backing[:, :width]
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=1, dim=0, keepdim=True, dtype=torch.float64)
    )
    assert peak < 2 * 1024 * 1024
    assert actual.shape == (1, width)
    oracle = torch.linalg.vector_norm(x.double(), ord=1, dim=0, keepdim=True, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("order", [0, 1, 2, 3, math.inf, -math.inf, -2])
def test_feature_axis_explicit_output_dtype_bounded(device, dtype, order):
    rows, width = 2048, 4096
    x = torch.randn((rows, width), device=device, dtype=dtype)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=0, dtype=dtype)
    )
    assert peak < 2 * 1024 * 1024
    assert actual.dtype == dtype and actual.shape == (width,)
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=0, dtype=torch.float64)
    _assert_matches_oracle(actual, oracle)


@pytest.mark.parametrize(
    ("dtype", "requested"),
    [
        (torch.float16, None),
        (torch.float16, torch.float32),
        (torch.float16, torch.float64),
        (torch.bfloat16, None),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.float64),
        (torch.float32, None),
        (torch.float32, torch.float32),
        (torch.float32, torch.float64),
        (torch.float64, None),
        (torch.float64, torch.float64),
    ],
)
@pytest.mark.parametrize("order", [0, 1, 2, 3, math.inf])
def test_noncontiguous_last_axis_bounded(device, dtype, requested, order):
    rows, width = 4096, 4096
    x = torch.randn((width, rows), device=device, dtype=dtype).T
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=1, dtype=requested)
    )
    bound = 40 * 1024 * 1024 if dtype == torch.float64 else 2 * 1024 * 1024
    assert peak < bound
    assert actual.shape == (rows,)
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=1, dtype=torch.float64)
    if actual.dtype == torch.float64:
        torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=0, equal_nan=True)
    else:
        _assert_matches_oracle(actual, oracle)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_noncontiguous_slice_last_axis_fp64_bounded(device, dtype):
    rows, width = 4096, 4096
    backing = torch.randn((rows * 2, width), device=device, dtype=dtype)
    x = backing[::2]
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=2, dim=1, dtype=torch.float64)
    )
    assert peak < 64 * 1024 * 1024
    oracle = torch.linalg.vector_norm(x.double(), ord=2, dim=1, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_row_strided_last_axis_stays_on_torch(device, dtype):
    from gptqmodel_torch.linalg._gpu_vector_norm import vector_norm_fallback

    rows, width = 4096, 4096
    backing = torch.randn((rows * 2, width), device=device, dtype=dtype)
    x = backing[::2]
    assert vector_norm_fallback(x, ord=2, dim=1, dtype=None) is None
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=2, dim=1, dtype=None)
    )
    assert peak < 2 * 1024 * 1024
    oracle = torch.linalg.vector_norm(x.double(), ord=2, dim=1, dtype=torch.float64)
    _assert_matches_oracle(actual, oracle)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("order", [0, 1, 2, 3, math.inf, -math.inf, -2])
def test_noncontiguous_feature_axis_fp64_bounded(device, dtype, order):
    rows, width = 4096, 4096
    x = torch.randn((width, rows), device=device, dtype=dtype).T
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=0, dtype=torch.float64)
    )
    assert peak < 40 * 1024 * 1024
    assert actual.dtype == torch.float64 and actual.shape == (width,)
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=0, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=0, equal_nan=True)


@pytest.mark.parametrize("order", [0, 1, 2, 3, math.inf, -math.inf, -2, 1.5])
def test_noncontiguous_feature_axis_special_values(device, order):
    rows, width = 4096, 4096
    x = torch.randn((width, rows), device=device, dtype=torch.float32).T
    x[0].zero_()
    x[1].fill_(float("inf"))
    x[2].fill_(float("nan"))
    x[3, 0] = -0.0
    actual = linalg_dispatch("vector_norm", x, ord=order, dim=0, dtype=torch.float64)
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=0, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("order", [0, 1, 2, 3, math.inf])
def test_noncontiguous_global_low_precision_fp64_bounded(device, dtype, order):
    rows, width = 4096, 4096
    x = torch.randn((width, rows), device=device, dtype=dtype).T
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=None, dtype=torch.float64)
    )
    assert peak < 40 * 1024 * 1024
    assert actual.dtype == torch.float64 and actual.shape == ()
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=None, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=0, equal_nan=True)


@pytest.mark.parametrize("order", [1, 2, math.inf])
def test_noncontiguous_slice_global_low_precision_fp64_bounded(device, order):
    rows, width = 4096, 4096
    backing = torch.randn((rows * 2, width), device=device, dtype=torch.float16)
    x = backing[::2]
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=None, dtype=torch.float64)
    )
    assert peak < 48 * 1024 * 1024
    oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=None, dtype=torch.float64)
    torch.testing.assert_close(actual, oracle, rtol=1e-10, atol=0)


@pytest.mark.parametrize("dim", [None, -1, 0])
@pytest.mark.parametrize("keepdim", [False, True])
def test_noncontiguous_fp64_keepdim_shapes(device, dim, keepdim):
    rows, width = 4096, 4096
    x = torch.randn((width, rows), device=device, dtype=torch.float16).T
    actual = linalg_dispatch(
        "vector_norm", x, ord=2, dim=dim, keepdim=keepdim, dtype=torch.float64
    )
    expected = torch.linalg.vector_norm(
        x, ord=2, dim=dim, keepdim=keepdim, dtype=torch.float64
    )
    assert actual.shape == expected.shape and actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("order", [0, 1, 2, 3, math.inf, -math.inf, -2])
@pytest.mark.parametrize("requested", [None, torch.float32])
def test_feature_axis_non_l2_fallback_bounded(device, dtype, order, requested):
    rows, width = 2048, 4096
    x = torch.randn((rows, width), device=device, dtype=dtype)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=0, dtype=requested)
    )
    # Torch widens the full low-precision matrix to an FP32 plane here.
    assert peak < 2 * 1024 * 1024
    assert actual.shape == (width,)
    if requested is None:
        reference = torch.linalg.vector_norm(x, ord=order, dim=0, dtype=None)
        assert actual.dtype == dtype
        _assert_matches_oracle(actual, reference)
    else:
        oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=0, dtype=torch.float64)
        torch.testing.assert_close(actual, oracle.float(), rtol=1e-5, atol=0, equal_nan=True)


def test_fallback_contract_cases_unchanged(device):
    from gptqmodel_torch.linalg._gpu_vector_norm import vector_norm_fallback

    small = torch.randn((512, 256), device=device, dtype=torch.float16)
    assert vector_norm_fallback(small, ord=2, dim=0, dtype=torch.float32) is None

    x = torch.randn((2048, 2048), device=device, dtype=torch.float16)
    out = torch.empty(2048, device=device, dtype=torch.float32)
    assert vector_norm_fallback(x, ord=1, dim=0, dtype=torch.float32, out=out) is None

    middle = torch.randn((8, 64, 4096), device=device, dtype=torch.float16)
    assert vector_norm_fallback(middle, ord=1, dim=1, dtype=torch.float32) is None

    strided = torch.randn((4096, 4096), device=device, dtype=torch.float32).T
    assert vector_norm_fallback(strided, ord=1, dim=None, dtype=torch.float64) is None

    large = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    large32 = torch.randn((4096, 4096), device=device, dtype=torch.float32)
    x64 = torch.randn((2048, 2048), device=device, dtype=torch.float64)
    nd = torch.randn((16, 64, 4096), device=device, dtype=torch.float16)

    assert vector_norm_fallback(large, ord=1, dim=0, dtype=torch.float32) is not None
    assert vector_norm_fallback(large32, ord=2, dim=0, dtype=torch.float32) is None
    assert vector_norm_fallback(x64, ord=2, dim=0, dtype=None) is None
    assert vector_norm_fallback(x64, ord=2, dim=0, dtype=torch.float64) is None
    assert vector_norm_fallback(nd, ord=2, dim=0, dtype=torch.float64) is None

    assert vector_norm_fallback(large, ord=3, dim=-1, dtype=torch.float64) is None
    assert vector_norm_fallback(large, ord=4, dim=-1, dtype=torch.float64) is None
    assert vector_norm_fallback(large, ord=-1, dim=None, dtype=torch.float64) is None
    assert vector_norm_fallback(large, ord=-math.inf, dim=None, dtype=torch.float64) is None
    assert vector_norm_fallback(large, ord=4, dim=None, dtype=torch.float64) is None

    small_last = torch.randn((512, 4096), device=device, dtype=torch.float16)
    assert vector_norm_fallback(small_last, ord=2, dim=-1, dtype=torch.float64) is None
    assert vector_norm_fallback(small_last, ord=2, dim=None, dtype=torch.float64) is None

    assert vector_norm_fallback(large, ord=2, dim=-1, dtype=torch.float64) is not None
    assert vector_norm_fallback(large, ord=2, dim=0, dtype=torch.float64) is not None
    assert vector_norm_fallback(large, ord=1, dim=None, dtype=torch.float64) is not None
    assert vector_norm_fallback(large, ord=3, dim=None, dtype=torch.float64) is not None

    actual = linalg_dispatch("vector_norm", x, ord=1, dim=0, dtype=torch.float32, out=out)
    assert actual is out
    expected = torch.linalg.vector_norm(x, ord=1, dim=0, dtype=torch.float32)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("order", [0, 1, 3])
def test_global_chunked_norm_releases_previous_wide_plane(device, order):
    rows, width = 4096, 4096
    x = torch.randn((rows, width), device=device, dtype=torch.float16)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=order, dim=None, dtype=torch.float64)
    )
    # Counting reduces with INT32 instead of widening to INT64; the FP64
    # order planes release each tile before the next allocation instead of
    # holding two at once.
    assert peak < (24 if order == 0 else 40) * 1024 * 1024
    flat = x.reshape(-1)
    tile = 4 << 20
    if order == 0:
        expected = 0
        for start in range(0, flat.numel(), tile):
            expected += (flat[start : start + tile] != 0).sum().item()
        assert actual.item() == float(expected)
    elif order == 1:
        expected = 0.0
        for start in range(0, flat.numel(), tile):
            expected += flat[start : start + tile].to(torch.float64).abs().sum().item()
        assert actual.item() == expected
    else:
        oracle = torch.linalg.vector_norm(x.double(), ord=order, dim=None, dtype=torch.float64)
        torch.testing.assert_close(actual, oracle, rtol=1e-12, atol=0)


@pytest.mark.parametrize("tail", [0, 1, 257])
def test_feature_axis_crosses_grid_y_limit(device, tail):
    """Cross the 65535-block y limit without dropping or overwriting tiles."""
    rows = 65535 * 256 + tail
    x = torch.ones((rows, 1), dtype=torch.float32, device=device)
    x[-1] = -7
    actual = linalg_dispatch("vector_norm", x, ord=1, dim=0, dtype=torch.float64)
    expected = torch.linalg.vector_norm(x, ord=1, dim=0, dtype=torch.float64)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
