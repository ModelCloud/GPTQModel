# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and fallback coverage for the native CUDA and HIP vector norms."""

import math
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.linalg._gpu_bridge import _device_target, supported_device
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu
from gptqmodel_torch.linalg._gpu_vector_norm import (
    _CUDA_GLOBAL_BANDS,
    _FEATURE_NORM_BANDS,
    _HIP_GLOBAL_BANDS,
    range_safe_vector_norm_rows,
    vector_norm,
    vector_norm_supported,
)


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes created during a probed CPU call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        items = (
            [result]
            if isinstance(result, torch.Tensor)
            else [item for item in result if isinstance(item, torch.Tensor)]
            if isinstance(result, (tuple, list))
            else []
        )
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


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
    x = torch.empty(0, device="cuda")
    if not supported_device(x, kernel="vector_norm"):
        pytest.skip("requires RTX 4090, RTX 5090, or Radeon AI PRO R9700")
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
        operand = backing[:, padding : padding + rows].mT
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
    torch.testing.assert_close(
        actual, torch.linalg.vector_norm(x, keepdim=True, dtype=torch.float32), rtol=1e-6, atol=1e-6
    )
    reference = torch.linalg.vector_norm(x.to(device="cpu", dtype=torch.float64), keepdim=True)
    torch.testing.assert_close(actual.cpu(), reference.float(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_global_norm_bands_select_the_native_kernel(device, dtype):
    bands = _HIP_GLOBAL_BANDS if torch.version.hip else _CUDA_GLOBAL_BANDS
    for low, high in bands[dtype]:
        for count in (low, high):
            x = torch.ones(count, device=device, dtype=dtype)
            assert vector_norm_supported(x, ord=2, dtype=torch.float32)
            actual = linalg_dispatch("vector_norm", x, ord=2, dtype=torch.float32)
            expected = torch.tensor(math.sqrt(count), device=device, dtype=torch.float32)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0)
            del x
        for count in (low - 1, high + 1):
            if count < 1 or any(start <= count <= end for start, end in bands[dtype]):
                continue
            x = torch.ones(count, device=device, dtype=dtype)
            assert not vector_norm_supported(x, ord=2, dtype=torch.float32)
            del x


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
    torch.testing.assert_close(norm, torch.linalg.vector_norm(x, ord=ord, dim=1), rtol=1e-6, atol=0, equal_nan=True)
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


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((170, 6144), torch.float32),
        ((341, 6144), torch.float16),
        ((768, 12288), torch.float32),
        ((1536, 14336), torch.bfloat16),
    ],
)
@pytest.mark.parametrize("order", [2, math.inf])
def test_swept_row_norm_shapes_use_native_dispatch(device, shape, dtype, order):
    x = torch.randn(shape, device=device, dtype=dtype)
    kwargs = {"ord": order, "dim": -1, "keepdim": True, "dtype": torch.float32 if order == 2 else None}
    actual = try_gpu("vector_norm", x, **kwargs)
    assert actual is not None
    expected = torch.linalg.vector_norm(x.double(), ord=order, dim=-1, keepdim=True)
    torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=1e-6, atol=1e-6)


def test_new_swept_row_norm_regions_use_native_dispatch(device):
    properties = torch.cuda.get_device_properties(device)
    if torch.version.hip:
        shape, dtype, order = (64, 6144), torch.bfloat16, 2
    elif properties.major == 12:
        shape, dtype, order = (170, 5120), torch.float16, 2
    else:
        shape, dtype, order = (170, 5120), torch.float16, 2
    x = torch.randn(shape, device=device, dtype=dtype)
    kwargs = {"ord": order, "dim": -1, "keepdim": True, "dtype": torch.float32}
    assert try_gpu("vector_norm", x, **kwargs) is not None
    expected = torch.linalg.vector_norm(x.double(), ord=order, dim=-1, keepdim=True)
    actual = linalg_dispatch("vector_norm", x, **kwargs)
    torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("rows", "width"),
    [
        (170, 2048),
        (256, 3072),
        (384, 3584),
        (170, 4096),
        (384, 4096),
        (170, 5120),
        (170, 6144),
        (256, 8192),
        (1024, 8192),
        (170, 11008),
        (1024, 12288),
        (2048, 16384),
    ],
)
def test_low_precision_row_norm_regions_use_native_dispatch(device, dtype, rows, width):
    x = torch.randn((rows, width), device=device, dtype=dtype)
    kwargs = {"ord": 2, "dim": -1, "keepdim": True, "dtype": torch.float32}
    assert try_gpu("vector_norm", x, **kwargs) is not None
    expected = torch.linalg.vector_norm(x.double(), ord=2, dim=-1, keepdim=True)
    actual = linalg_dispatch("vector_norm", x, **kwargs)
    torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=1e-6)


def test_blackwell_row_norm_edges_follow_the_measured_envelope(device):
    if torch.version.hip or torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("requires an RTX 5090")
    kwargs = {"ord": 2, "dim": -1, "dtype": torch.float32}
    for shape, dtype in (((1536, 6144), torch.float16), ((1536, 8192), torch.bfloat16)):
        x = torch.randn(shape, device=device, dtype=dtype)
        assert try_gpu("vector_norm", x, **kwargs) is not None
        expected = torch.linalg.vector_norm(x.double(), ord=2, dim=-1).float()
        torch.testing.assert_close(linalg_dispatch("vector_norm", x, **kwargs), expected, rtol=1e-6, atol=1e-6)
    for shape, dtype in (((4097, 8192), torch.bfloat16), ((3073, 16384), torch.float16)):
        x = torch.randn(shape, device=device, dtype=dtype)
        assert try_gpu("vector_norm", x, **kwargs) is None
        torch.testing.assert_close(
            linalg_dispatch("vector_norm", x, **kwargs),
            torch.linalg.vector_norm(x, **kwargs),
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows,width", [(67, 12291), (769, 8195)])
def test_tiled_range_safe_norm_checks_full_rows_with_partial_tiles(device, dtype, rows, width, monkeypatch):
    source = torch.randn((rows, width), dtype=dtype, generator=torch.Generator().manual_seed(916))
    source[0].zero_()
    source[1].fill_(2.0**-100)
    source[2].fill_(2.0**70)
    source[3, 0] = float("inf")
    source[3, -1] = float("nan")
    source[4, -1] = float("inf")
    source[-1].zero_()
    source[-1, -1] = 2.0**126
    expected = torch.linalg.vector_norm(source.double(), dim=-1)

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("the padded column-major operand must use native row norms")

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        backing = torch.empty((width, rows + 10), device=device, dtype=dtype)
        operand = backing[:, 5:-5].mT
        operand.copy_(source)
        monkeypatch.setattr(torch.linalg, "vector_norm", unexpected_fallback)
        actual = range_safe_vector_norm_rows(operand).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0, equal_nan=True)
    torch.testing.assert_close(actual[:5], expected[:5], rtol=1e-13, atol=0, equal_nan=True)
    assert actual[-1].item() == 2.0**126


def test_tiled_range_safe_norm_graph_replay(device):
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        backing = torch.full((16384, 77), 2.0, device=device, dtype=torch.bfloat16)
        operand = backing[:, 4:-4].mT
        range_safe_vector_norm_rows(operand)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = range_safe_vector_norm_rows(operand)
    with torch.cuda.stream(stream):
        operand.fill_(-3.0)
        operand[-1].zero_()
        operand[-1, -1] = 2.0**70
        graph.replay()
        actual = result.cpu()
    expected = torch.full((69,), 384.0, dtype=torch.float64)
    expected[-1] = 2.0**70
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_vector_norm_out_and_positional_keepdim(device):
    x = torch.full((1024, 11008), 2.0, device=device, dtype=torch.float32)
    out = torch.empty((1024, 1), device=device)
    actual = linalg_dispatch("vector_norm", x, 2, -1, True, dtype=torch.float32, out=out)
    assert actual is out
    expected = torch.full_like(out, 2.0 * math.sqrt(11008))
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0)
    native = try_gpu("vector_norm", x, 2, -1, True, dtype=torch.float32, out=None)
    assert native is not None
    torch.testing.assert_close(native, expected, rtol=1e-6, atol=0)


def test_vector_norm_uses_input_device_in_mixed_cuda_process(device, monkeypatch):
    if torch.version.hip:
        pytest.skip("requires both CUDA targets")
    devices = {torch.cuda.get_device_capability(index): index for index in range(torch.cuda.device_count())}
    if (8, 9) not in devices or (12, 0) not in devices:
        pytest.skip("requires an RTX 4090 and RTX 5090")

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("both CUDA devices must use the native calibration norm")

    monkeypatch.setattr(torch.linalg, "vector_norm", unexpected_fallback)
    for target, current in [((12, 0), (8, 9)), ((8, 9), (12, 0))]:
        ordinal = torch.device("cuda", devices[target])
        backing = torch.full((16384, 73), 2.0, device=ordinal)
        operand = backing[:, 2:-2].mT
        with torch.cuda.device(devices[current]):
            actual = range_safe_vector_norm_rows(operand)
            feature_backing = torch.full((16384, 128), 2.0, device=ordinal, dtype=torch.float16)
            feature = linalg_dispatch(
                "vector_norm",
                feature_backing,
                ord=2,
                dim=0,
                dtype=torch.float32,
            )
            assert torch.cuda.current_device() == devices[current]
        assert actual.device == ordinal
        assert feature.device == ordinal
        torch.testing.assert_close(actual.cpu(), torch.full((69,), 256.0, dtype=torch.float64), rtol=0, atol=0)
        torch.testing.assert_close(feature.cpu(), torch.full((128,), 256.0, dtype=torch.float32), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("padding", [0, 5])
@pytest.mark.parametrize("keepdim", [False, True])
def test_feature_axis_l2_uses_native_dispatch(device, dtype, padding, keepdim):
    rows, width = 512, 1024
    backing = torch.randn((width, rows + 2 * padding), device=device, dtype=dtype)
    x = backing[:, padding : padding + rows]
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = linalg_dispatch("vector_norm", x, ord=2, dim=0, keepdim=keepdim, dtype=torch.float32)
    stream.synchronize()
    expected = torch.linalg.vector_norm(x.double(), ord=2, dim=0, keepdim=keepdim).float()
    assert actual.dtype == torch.float32
    assert actual.device == device
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_feature_axis_l2_boundaries(device, dtype):
    x = torch.ones((1024, 32), device=device, dtype=dtype)
    if dtype == torch.float16:
        x[0, 0] = torch.finfo(dtype).max
        x[1].fill_(torch.finfo(dtype).tiny)
        x[2].fill_(0)
        x[2, 0] = -0.0
        x[3, 0] = float("inf")
        x[4, 0] = float("nan")
        x[5, -1] = 2.0**-24
    else:
        x[0].zero_()
        x[0, 0] = -0.0
        x[1, 0] = float("inf")
        x[2, -1] = float("nan")
        x[3, -1] = -2.0
    expected = torch.linalg.vector_norm(x.double(), dim=0).float()
    actual = linalg_dispatch("vector_norm", x, ord=2, dim=0, keepdim=False, dtype=torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0, equal_nan=True)
    if dtype == torch.float16:
        assert not torch.signbit(actual[2]).item()


def test_feature_axis_l2_rejects_unmeasured_rows(device):
    x = torch.randn((1024, 4097), device=device, dtype=torch.float16)
    assert not vector_norm_supported(x, ord=2, dim=0, dtype=torch.float32)
    actual = linalg_dispatch("vector_norm", x, ord=2, dim=0, dtype=torch.float32)
    expected = torch.linalg.vector_norm(x, ord=2, dim=0, dtype=torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_feature_axis_bands_select_the_native_kernel_at_every_edge(device):
    target = _device_target(device)
    bands = _FEATURE_NORM_BANDS[target]
    assert bands
    for width, intervals in bands.items():
        for low, high in intervals:
            for rows in {low, high}:
                x = torch.ones((width, rows), device=device, dtype=torch.float16)
                assert vector_norm_supported(x, ord=2, dim=0, dtype=torch.float32)
                actual = linalg_dispatch("vector_norm", x, ord=2, dim=0, dtype=torch.float32)
                torch.testing.assert_close(
                    actual, torch.full((rows,), math.sqrt(width), device=device), rtol=1e-6, atol=0
                )
            outside = torch.ones((width, high + 1), device=device, dtype=torch.float16)
            if not any(low <= high + 1 <= end for low, end in intervals):
                assert not vector_norm_supported(outside, ord=2, dim=0, dtype=torch.float32)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("requested", [None, torch.float32])
def test_feature_axis_l2_fallback_bounds_the_fp32_widening(device, dtype, requested):
    rows, width = 4096, 8192
    x = torch.randn((rows, width), device=device, dtype=dtype)
    assert not vector_norm_supported(x, ord=2, dim=0, dtype=requested)

    peak, actual = _cuda_peak_allocated_delta(lambda: linalg_dispatch("vector_norm", x, ord=2, dim=0, dtype=requested))
    # The full FP32 widening used to add 128 MiB beside the 64 MiB input.
    assert peak < 4 * 1024 * 1024
    assert actual.dtype == (dtype if requested is None else requested)
    assert actual.shape == (width,)

    reference = torch.linalg.vector_norm(x, ord=2, dim=0, dtype=requested)
    tolerance = torch.finfo(dtype).eps if requested is None else 1e-6
    torch.testing.assert_close(actual, reference, rtol=tolerance, atol=0)
    oracle = torch.linalg.vector_norm(x.double(), ord=2, dim=0)
    torch.testing.assert_close(actual.double(), oracle, rtol=tolerance, atol=0)


def test_feature_axis_fp64_fallback_tiles_the_widening(device):
    x = torch.randn((4096, 8192), device=device, dtype=torch.bfloat16)
    peak, actual = _cuda_peak_allocated_delta(
        lambda: linalg_dispatch("vector_norm", x, ord=2, dim=0, dtype=torch.float64)
    )
    # Torch's full FP64 widening would add 512 MiB beside the 64 MiB input.
    assert peak < 40 * 1024 * 1024
    assert actual.dtype == torch.float64
    assert actual.shape == (8192,)
    oracle = torch.linalg.vector_norm(x[:, :64].double(), ord=2, dim=0)
    torch.testing.assert_close(actual[:64], oracle, rtol=1e-12, atol=0)


def test_feature_axis_fallback_leaves_torch_contract_cases(device):
    from gptqmodel_torch.linalg._gpu_vector_norm import vector_norm_fallback

    x = torch.randn((1024, 32), device=device, dtype=torch.bfloat16)
    assert vector_norm_fallback(x, ord=2, dim=1, dtype=torch.float32) is None
    assert vector_norm_fallback(x, ord=2, dim=1 - 1, dtype=torch.float16) is None
    out = torch.empty(32, device=device, dtype=torch.float32)
    assert vector_norm_fallback(x, ord=2, dim=-2, dtype=torch.float32, out=out) is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cpu_range_safe_row_norm_chunks_exceptional_rows(dtype):
    x = torch.full((4096, 8192), 2.0**-70, dtype=dtype)
    with _LiveBytesProbe(ignore=(x,)) as probe:
        actual = range_safe_vector_norm_rows(x)
    # The previous path copied every exceptional row (64 MiB here) at once.
    assert probe.peak < 12 * 1024 * 1024
    oracle = torch.linalg.vector_norm(torch.full((1, 8192), 2.0**-70, dtype=torch.float64), dim=1)
    torch.testing.assert_close(actual, oracle.expand(4096), rtol=1e-13, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cpu_range_safe_row_norm_keeps_mixed_row_paths(dtype):
    x = torch.ones((24, 64), dtype=dtype)
    x[3].fill_(2.0**-70)
    x[7].fill_(2.0**126)
    x[11, -1] = float("inf")
    actual = range_safe_vector_norm_rows(x)

    fp32 = torch.linalg.vector_norm(x, dim=1, dtype=torch.float32).double()
    assert actual[0].item() == fp32[0].item()
    for index in (3, 7, 11):
        expected = torch.linalg.vector_norm(x[index].double(), dim=0)
        torch.testing.assert_close(actual[index], expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cpu_range_safe_row_norm_preserves_mixed_subnormal_square_energy(dtype):
    x = torch.full((1, 2051), 2.0**-75, dtype=dtype)
    x[0, 0] = 2.0**-63
    expected = torch.linalg.vector_norm(x, dim=1, dtype=torch.float64)
    torch.testing.assert_close(range_safe_vector_norm_rows(x), expected, rtol=1e-13, atol=0)
