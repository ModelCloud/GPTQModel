# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AWQ Triton dense fallback bounds weight and FP32 plane scratch.

The dense fallback used to decode one input-row slice at a time while holding
the full FP32/FP64 output plane. It now decodes bounded output-column panels
and input-row chunks into one preallocated output, keeps bias in the wide
epilogue, and releases a decoded full-weight plane before the output cast.
"""

from __future__ import annotations

import contextlib

import pytest
import torch

import gptqmodel.nn_modules.qlinear.gemm_awq_triton as awq_triton
from gptqmodel.nn_modules.qlinear.gemm_awq_triton import (
    AwqGEMMTritonLinear,
    _decode_awq_columns,
    _decode_awq_tile,
    _dense_awq_forward,
    _dense_bias_tile,
    _dense_bias_tileable,
    _dense_panel_columns,
    _dense_row_chunk,
    _dense_tiled_budgets,
)
from gptqmodel.quantization.awq.modules.triton import gemm as triton_gemm
from gptqmodel.quantization.awq.modules.triton.scheduler import AwqTritonPlan
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024 * 1024
GROUP_SIZE = 128
PACK_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU required")
requires_nvidia = pytest.mark.skipif(not requires_nvidia_cuda(), reason="NVIDIA CUDA required")


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    packed = torch.zeros(
        (codes.shape[0], codes.shape[1] // 8),
        dtype=torch.int32,
        device=codes.device,
    )
    for lane, source in enumerate(PACK_ORDER):
        packed |= (codes[:, source::8].to(torch.int32) & 0xF) << (4 * lane)
    return packed


def _buffers(
    rows: int,
    in_features: int,
    out_features: int,
    *,
    activation_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    bias_shape: str = "1d",
    group_size: int = GROUP_SIZE,
    seed: int = 7,
):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    codes = torch.randint(0, 16, (in_features, out_features), generator=generator, dtype=torch.int32)
    zeros = torch.randint(
        0,
        16,
        (in_features // group_size, out_features),
        generator=generator,
        dtype=torch.int32,
    )
    scales = (
        torch.rand(
            (in_features // group_size, out_features),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.02
        + 0.001
    ).to(scale_dtype)
    x = (torch.randn(rows, in_features, generator=generator, dtype=torch.float32) * 0.2).to(activation_dtype)
    qweight = _pack_codes(codes).cuda()
    qzeros = _pack_codes(zeros).cuda()
    scales = scales.cuda()
    x = x.cuda()
    bias = None
    if bias_dtype is not None:
        raw = torch.randn(out_features, generator=generator, dtype=torch.float32) * 0.1
        if bias_shape == "1d":
            bias = raw.to(bias_dtype).cuda()
        elif bias_shape == "scalar":
            bias = torch.tensor(0.25, dtype=bias_dtype, device="cuda")
        elif bias_shape == "row":
            bias = raw.to(bias_dtype).view(1, -1).cuda()
        elif bias_shape == "full":
            bias = raw.unsqueeze(0).expand(rows, -1).clone().to(bias_dtype).cuda()
        else:
            raise ValueError(f"unknown bias shape {bias_shape}")
    return x, qweight, qzeros, scales, bias, codes, zeros, scales.cpu()


def _oracle(x, codes, zeros, scales, bias, group_size):
    fast_half = x.dtype == torch.float16 and scales.dtype == torch.float16
    can_repair = (
        not fast_half
        and group_size % 32 == 0
        and (bias is None or (bias.shape == (scales.shape[1],) and bias.dtype != torch.float64))
    )
    groups = torch.arange(codes.shape[0]) // group_size
    if fast_half:
        weight = ((codes.float() - zeros.float()[groups]) * scales.float()[groups]).to(torch.float16)
    elif can_repair:
        weight = (codes.float() - zeros.float()[groups]) * scales.float()[groups]
    else:
        weight = (codes.double() - zeros.double()[groups]) * scales.double()[groups]
    reference = x.detach().cpu().double() @ weight.double()
    if bias is not None:
        reference = reference + bias.detach().cpu().double()
    return reference


def _relative_error(actual, reference):
    actual64 = actual.detach().cpu().double()
    reference64 = reference.detach().cpu().double()
    return ((actual64 - reference64).norm() / reference64.norm().clamp_min(1e-12)).item()


def _assert_oracle_close(actual, reference):
    tolerance = 1e-3 if actual.dtype == torch.float16 else 4e-3
    assert _relative_error(actual, reference) <= tolerance


def _force_small_tiles(monkeypatch):
    values = {
        "_AWQ_DENSE_TILE_BYTES": 1024,
        "_AWQ_DENSE_FAST_MIN_ROWS": 1,
        "_AWQ_DENSE_WIDE_MIN_ROWS": 1,
        "_AWQ_DENSE_WIDE_OUT_FEATURES": 0,
        "_AWQ_DENSE_FAST_NARROW_PANEL_BYTES": 2048,
        "_AWQ_DENSE_FAST_NARROW_ROW_BYTES": 256,
        "_AWQ_DENSE_FAST_WIDE_PANEL_BYTES": 2048,
        "_AWQ_DENSE_FAST_WIDE_ROW_BYTES": 256,
        "_AWQ_DENSE_WIDE_PANEL_BYTES": 2048,
        "_AWQ_DENSE_WIDE_ROW_BYTES": 256,
    }
    for name, value in values.items():
        monkeypatch.setattr(awq_triton, name, value, raising=False)


def _spy_tiles(monkeypatch):
    calls = []
    original = awq_triton._dense_awq_tiled_forward

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(awq_triton, "_dense_awq_tiled_forward", spy)
    return calls


def _peak_mib(fn):
    with torch.inference_mode():
        for _ in range(2):
            out = fn()
            del out
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak / MIB


def _dense_module(
    in_features: int,
    out_features: int,
    *,
    scale_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    seed: int = 0,
):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    codes = torch.randint(0, 16, (in_features, out_features), generator=generator, dtype=torch.int32)
    zeros = torch.randint(
        0,
        16,
        (in_features // GROUP_SIZE, out_features),
        generator=generator,
        dtype=torch.int32,
    )
    scales = (
        torch.rand(
            (in_features // GROUP_SIZE, out_features),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.02
        + 0.001
    ).to(scale_dtype)
    module = AwqGEMMTritonLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias_dtype is not None,
        bias_dtype=bias_dtype,
        register_buffers=True,
        schedule=AwqTritonPlan(path="dense"),
    ).cuda()
    module.qweight.copy_(_pack_codes(codes).cuda())
    module.qzeros.copy_(_pack_codes(zeros).cuda())
    module.scales = scales.cuda()
    if bias_dtype is not None:
        module.bias.copy_((torch.randn(out_features, generator=generator) * 0.1).to(bias_dtype).cuda())
    module.post_init()
    module.eval()
    return module


def test_dense_tile_policy_bounds_only_measured_prefill_domains():
    assert _dense_tiled_budgets(512, 11008, fast_half=True) is None
    assert _dense_tiled_budgets(1024, 11008, fast_half=True) == (
        16 << 20,
        8 << 20,
    )
    assert _dense_tiled_budgets(1024, 8192, fast_half=True) == (
        32 << 20,
        16 << 20,
    )
    assert _dense_tiled_budgets(1024, 4096, fast_half=True) == (
        32 << 20,
        16 << 20,
    )
    assert _dense_tiled_budgets(2047, 11008, fast_half=False) is None
    assert _dense_tiled_budgets(2048, 11008, fast_half=False) == (
        32 << 20,
        16 << 20,
    )
    assert _dense_tiled_budgets(2048, 8192, fast_half=False) is None

    assert _dense_panel_columns(4096, 11008, 2, 16 << 20) == 2048
    assert _dense_panel_columns(4096, 11008, 4, 32 << 20) == 2048
    assert _dense_row_chunk(2048, 4096, 2048, 4, 0, 8 << 20) == 1024
    assert _dense_row_chunk(2048, 4096, 2048, 4, 4, 16 << 20) == 1024

    one_d = torch.zeros(32)
    row = torch.zeros(1, 32)
    full = torch.zeros(8, 32)
    scalar = torch.tensor(0.5)
    assert _dense_bias_tileable(None, 32)
    assert _dense_bias_tileable(scalar, 32)
    assert _dense_bias_tileable(one_d, 32)
    assert _dense_bias_tileable(row, 32)
    assert not _dense_bias_tileable(full, 32)
    assert torch.equal(_dense_bias_tile(one_d, 8, 24), one_d[8:24])
    assert torch.equal(_dense_bias_tile(row, 8, 24), row[:, 8:24])
    assert _dense_bias_tile(scalar, 8, 24) is scalar


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("scale_dtype", "decode_dtype"),
    [
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
        (torch.float32, torch.float64),
    ],
)
@requires_cuda
def test_column_panel_decode_is_bitwise_equal_to_full_decode(scale_dtype, decode_dtype):
    in_features, out_features = 256, 512
    generator = torch.Generator(device="cpu").manual_seed(13)
    codes = torch.randint(0, 16, (in_features, out_features), generator=generator, dtype=torch.int32)
    zeros = torch.randint(
        0,
        16,
        (in_features // GROUP_SIZE, out_features),
        generator=generator,
        dtype=torch.int32,
    )
    scales = (
        torch.rand(
            (in_features // GROUP_SIZE, out_features),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.02
        + 0.001
    ).to(scale_dtype)
    qweight = _pack_codes(codes).cuda()
    qzeros = _pack_codes(zeros).cuda()
    scales = scales.cuda()

    full = _decode_awq_tile(qweight, qzeros, scales, 0, in_features, GROUP_SIZE, decode_dtype)
    for start, stop in ((0, 128), (128, 256), (256, 384), (384, 512)):
        tile, _, _, _ = _decode_awq_columns(qweight, qzeros, scales, start, stop, decode_dtype)
        assert tile.shape == (in_features, stop - start)
        assert torch.equal(tile, full[:, start:stop])


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("activation_dtype", "scale_dtype", "bias_dtype", "bias_shape", "tiles"),
    [
        pytest.param(
            torch.float16,
            torch.float16,
            torch.float16,
            "1d",
            True,
            id="fast-bias",
        ),
        pytest.param(
            torch.float16,
            torch.float16,
            None,
            "1d",
            True,
            id="fast-nobias",
        ),
        pytest.param(
            torch.float16,
            torch.float16,
            torch.float32,
            "scalar",
            True,
            id="fast-scalar",
        ),
        pytest.param(
            torch.float16,
            torch.float16,
            torch.float16,
            "row",
            True,
            id="fast-row",
        ),
        pytest.param(
            torch.float16,
            torch.float32,
            torch.float32,
            "1d",
            True,
            id="fp32-repair",
        ),
        pytest.param(
            torch.bfloat16,
            torch.float16,
            torch.bfloat16,
            "1d",
            True,
            id="bf16-repair",
        ),
        pytest.param(
            torch.float16,
            torch.float32,
            torch.float64,
            "1d",
            True,
            id="fp64-bias",
        ),
        pytest.param(
            torch.float16,
            torch.float32,
            torch.float32,
            "full",
            False,
            id="row-bias",
        ),
    ],
)
@requires_cuda
def test_tiled_dense_forward_matches_oracle_and_untiled(
    monkeypatch, activation_dtype, scale_dtype, bias_dtype, bias_shape, tiles
):
    pytest.importorskip("triton")
    _force_small_tiles(monkeypatch)
    rows, in_features, out_features = 8, 64, 32
    x, qweight, qzeros, scales, bias, codes, zeros, host_scales = _buffers(
        rows,
        in_features,
        out_features,
        activation_dtype=activation_dtype,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
        bias_shape=bias_shape,
        group_size=32,
    )
    calls = _spy_tiles(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(awq_triton, "_dense_tiled_budgets", lambda *args: None)
        untiled = _dense_awq_forward(x, qweight, qzeros, scales, bias, 32)
    del calls[:]

    actual = _dense_awq_forward(x, qweight, qzeros, scales, bias, 32)

    assert actual.dtype == x.dtype
    assert actual.shape == (rows, out_features)
    assert bool(calls) is tiles
    _assert_oracle_close(actual, _oracle(x, codes, zeros, host_scales, bias, 32))
    if tiles:
        _assert_oracle_close(actual, untiled)
    else:
        assert torch.equal(actual, untiled)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("activation_dtype", "scale_dtype"),
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float16),
    ],
)
@requires_cuda
def test_tiled_repair_path_is_bitwise_identical_to_untiled(monkeypatch, activation_dtype, scale_dtype):
    pytest.importorskip("triton")
    _force_small_tiles(monkeypatch)
    rows, in_features, out_features = 8, 64, 32
    x, qweight, qzeros, scales, bias = _buffers(
        rows,
        in_features,
        out_features,
        activation_dtype=activation_dtype,
        scale_dtype=scale_dtype,
        bias_dtype=torch.float32,
        group_size=32,
    )[:5]
    calls = _spy_tiles(monkeypatch)
    flag = torch.ones((), dtype=torch.int32, device="cuda")
    monkeypatch.setattr(triton_gemm, "awq_dense_range_flag", lambda x, scales: flag)

    with monkeypatch.context() as patch:
        patch.setattr(awq_triton, "_dense_tiled_budgets", lambda *args: None)
        untiled = _dense_awq_forward(x, qweight, qzeros, scales, bias, 32)

    actual = _dense_awq_forward(x, qweight, qzeros, scales, bias, 32)
    assert calls, "repair parity test did not enter the tiled path"
    assert torch.equal(actual, untiled)


@pytest.mark.cuda
@requires_nvidia
def test_dense_forward_cuda_graph_replay_uses_bounded_tiles(monkeypatch):
    pytest.importorskip("triton")
    _force_small_tiles(monkeypatch)
    rows, in_features, out_features = 8, 64, 32
    torch.manual_seed(17)
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features, out_features // 8),
        dtype=torch.int32,
        device="cuda",
    )
    qzeros = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features // 32, out_features // 8),
        dtype=torch.int32,
        device="cuda",
    )
    scales = (
        torch.rand(
            (in_features // 32, out_features),
            dtype=torch.float32,
            device="cuda",
        )
        * 0.02
        + 0.001
    ).half()
    bias = torch.randn(out_features, dtype=torch.float16, device="cuda") * 0.1
    static_x = torch.randn(rows, in_features, dtype=torch.float16, device="cuda")

    def forward():
        return _dense_awq_forward(static_x, qweight, qzeros, scales, bias, 32)

    with torch.inference_mode():
        eager = forward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)

        replacement = torch.randn(rows, in_features, dtype=torch.float16, device="cuda")
        expected = _dense_awq_forward(replacement, qweight, qzeros, scales, bias, 32)
        static_x.copy_(replacement)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@pytest.mark.cuda
@requires_nvidia
@pytest.mark.parametrize(
    ("rows", "in_features", "out_features", "scale_dtype", "bias_dtype", "limit_mib"),
    [
        pytest.param(
            4096,
            4096,
            11008,
            torch.float16,
            torch.float16,
            160.0,
            id="fast-wide-prefill",
        ),
        pytest.param(
            4096,
            4096,
            8192,
            torch.float16,
            torch.float16,
            160.0,
            id="fast-narrow-prefill",
        ),
        pytest.param(
            4096,
            4096,
            11008,
            torch.float32,
            torch.float32,
            210.0,
            id="wide-scale-prefill",
        ),
        pytest.param(
            2048,
            4096,
            4096,
            torch.float16,
            torch.float16,
            72.0,
            id="full-weight-biased-prefill",
        ),
    ],
)
def test_large_prefill_peak_memory_is_bounded(rows, in_features, out_features, scale_dtype, bias_dtype, limit_mib):
    module = _dense_module(
        in_features,
        out_features,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
        seed=rows + out_features,
    )
    x = torch.randn(rows, in_features, dtype=torch.float16, device="cuda")
    peak = _peak_mib(lambda: module(x))
    assert peak <= limit_mib, f"dense prefill peaked at {peak:.2f} MiB; budget is {limit_mib:.0f} MiB"


@pytest.mark.cuda
@requires_cuda
def test_tiled_prefill_is_deterministic_and_retains_no_dense_weight():
    pytest.importorskip("triton")
    in_features, out_features, rows = 4096, 11008, 1024
    module = _dense_module(
        in_features,
        out_features,
        scale_dtype=torch.float16,
        bias_dtype=torch.float16,
        seed=23,
    )
    x = torch.randn(rows, in_features, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        first = module(x)
        second = module(x)
    assert torch.equal(first, second)
    expected_shapes = {
        (in_features, out_features),
        (out_features, in_features),
    }
    for value in list(vars(module).values()) + list(module.buffers()):
        if isinstance(value, torch.Tensor):
            assert tuple(value.shape) not in expected_shapes


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("scale_dtype", "bias_dtype"),
    [
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
    ],
)
@requires_cuda
def test_small_prefill_rows_keep_legacy_dense_path(monkeypatch, scale_dtype, bias_dtype):
    pytest.importorskip("triton")
    calls = _spy_tiles(monkeypatch)
    rows, in_features, out_features = 512, 64, 8208
    x, qweight, qzeros, scales, bias, codes, zeros, host_scales = _buffers(
        rows,
        in_features,
        out_features,
        activation_dtype=torch.float16,
        scale_dtype=scale_dtype,
        bias_dtype=bias_dtype,
        group_size=32,
        seed=31,
    )
    actual = _dense_awq_forward(x, qweight, qzeros, scales, bias, 32)
    assert not calls, "decode-sized rows must not enter column tiling"
    assert actual.shape == (rows, out_features)
    _assert_oracle_close(actual, _oracle(x, codes, zeros, host_scales, bias, 32))


@pytest.mark.cuda
@pytest.mark.parametrize(
    "bias_dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
@pytest.mark.parametrize("autocast", [False, True])
@requires_cuda
def test_full_weight_biased_dense_path_matches_oracle(monkeypatch, bias_dtype, autocast):
    pytest.importorskip("triton")
    monkeypatch.setattr(awq_triton, "_AWQ_DENSE_TILE_BYTES", 32 * MIB)
    rows, in_features, out_features = 8, 64, 32
    x, qweight, qzeros, scales, bias, codes, zeros, host_scales = _buffers(
        rows,
        in_features,
        out_features,
        activation_dtype=torch.float16,
        scale_dtype=torch.float16,
        bias_dtype=bias_dtype,
        group_size=32,
    )
    context = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else contextlib.nullcontext()
    with context:
        actual = _dense_awq_forward(x, qweight, qzeros, scales, bias, 32)
    assert actual.dtype == torch.float16
    _assert_oracle_close(actual, _oracle(x, codes, zeros, host_scales, bias, 32))
