# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded scratch for the portable AWQ GEMV/GEMV_FAST readers.

The native kernels keep their weights packed. The portable readers decode a
weight per call; these tests bound that transient allocation and compare the
decoded result against independent packed-layout oracles.
"""

from __future__ import annotations

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVTorchLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import (
    AwqGEMVFastTorchLinear,
    pack_intweight,
)
from gptqmodel.utils.arch import tuning_family
from gptqmodel.utils.gemv import calculate_zeros_width
from gptqmodel.utils.model_dequant import _dequantize_awq_gemv_fast


MIB = 1024 * 1024
GROUP_SIZE = 128


def _ada_only_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA device required"
    family = tuning_family(torch.device("cuda", torch.cuda.current_device()))
    if family != "ada":
        return (
            "GEMV_FAST forward tiling is enabled on Ada (SM 8.9) only; "
            f"got tuning family {family!r}"
        )
    return None


_ADA_ONLY = pytest.mark.skipif(_ada_only_reason() is not None, reason=_ada_only_reason() or "")


def _cpu_peak_bytes(fn) -> tuple[int, torch.Tensor]:
    """Return peak live CPU bytes recorded for one call and its output.

    ``self_cpu_memory_usage`` attributes each allocation to its leaf operator
    once; summing the public ``cpu_memory_usage`` would count nested dispatches
    twice.
    """

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        out = fn()
    live = 0
    peak = 0
    for event in prof.events():
        delta = getattr(event, "self_cpu_memory_usage", 0) or 0
        live += delta
        if live > peak:
            peak = live
    return peak, out


def _gemv_buffers(out_features: int, in_features: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    qweight = torch.randint(
        0, 2**31, (out_features, in_features // 8),
        generator=generator, dtype=torch.int64,
    ).to(torch.int32)
    qzeros = torch.randint(
        0, 2**31, (out_features, zeros_width),
        generator=generator, dtype=torch.int64,
    ).to(torch.int32)
    scales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    scales[:, :groups] = (
        torch.rand((out_features, groups), generator=generator, dtype=torch.float32)
        * 0.5
        + 0.75
    ).half()
    return qweight, qzeros, scales


def _gemv_weight(qweight, qzeros, scales) -> torch.Tensor:
    """Independent FP32 decode of the GEMV layout, using scalar bit order."""

    out_features, words = qweight.shape
    in_features = words * 8
    shifts = torch.arange(8, dtype=torch.int32) * 4
    codes = ((qweight[:, :, None] >> shifts) & 15).reshape(out_features, in_features)
    zeros = ((qzeros[:, :, None] >> shifts) & 15).reshape(out_features, -1)
    group_index = torch.arange(in_features) // GROUP_SIZE
    zeros = zeros.index_select(1, group_index)
    scale = scales[:, : in_features // GROUP_SIZE].index_select(1, group_index)
    return (
        (codes.to(torch.float32) - zeros.to(torch.float32))
        * scale.to(torch.float32)
    )


def _gemv_oracle(x, qweight, qzeros, scales):
    weight = _gemv_weight(qweight, qzeros, scales)
    return torch.matmul(x.to(torch.float32), weight.t()).to(x.dtype)


def _gemv_fast_buffers(out_features: int, in_features: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    codes = torch.randint(
        0, 16, (out_features, in_features),
        generator=generator, dtype=torch.int32,
    )
    scales = (
        torch.rand((groups, out_features), generator=generator, dtype=torch.float32)
        * 0.5
        + 0.75
    ).half()
    offsets = (
        -scales.float()
        * torch.randint(0, 16, (groups, out_features), generator=generator).float()
    ).half()
    qscales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qscales[:, :groups] = scales.T
    qzeros = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qzeros[:, :groups] = offsets.T
    qweight = pack_intweight(codes.contiguous(), interleave=4, kstride=64)
    return codes, qweight, qzeros.T.contiguous(), qscales.T.contiguous()


def _gemv_fast_weight(codes, scales, offsets) -> torch.Tensor:
    group_index = torch.arange(codes.shape[1]) // GROUP_SIZE
    return (
        codes.to(torch.float32)
        * scales.to(torch.float32)[group_index].T
        + offsets.to(torch.float32)[group_index].T
    )


def _gemv_fast_oracle(x, codes, scales, offsets):
    weight = _gemv_fast_weight(codes, scales, offsets)
    return torch.matmul(x.to(torch.float32), weight.t())


@pytest.mark.cpu
def test_portable_gemv_forward_peak_is_bounded_and_bitwise_exact():
    out_features = in_features = 2048
    rows = 4
    qweight, qzeros, scales = _gemv_buffers(out_features, in_features, seed=17)
    module = AwqGEMVTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
    )
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.qzeros.copy_(qzeros)
        module.scales.copy_(scales)

    x = torch.randn(rows, in_features, dtype=torch.float16)
    expected = _gemv_oracle(x, qweight, qzeros, scales)

    # The unmodified reader materialized a full dense FP32 weight and several
    # full-sized INT32/FP32 planes: 88 MiB at this shape. A row-tiled reader
    # stays below 32 MiB while matching the oracle bit for bit.
    peak, actual = _cpu_peak_bytes(lambda: module(x))

    assert torch.equal(actual, expected)
    assert peak <= 32 * MIB, f"portable GEMV peaked {peak / MIB:.1f} MiB"


@pytest.mark.cpu
def test_portable_gemv_forward_preserves_fp64_bias_rounding():
    in_features = out_features = 128
    qweight, qzeros, scales = _gemv_buffers(out_features, in_features, seed=23)
    module = AwqGEMVTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int32,
        register_buffers=True,
    )
    bias = torch.linspace(-1, 1, out_features, dtype=torch.float64)
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.qzeros.copy_(qzeros)
        module.scales.copy_(scales)
    module.bias = bias
    x = torch.randn(2, in_features, dtype=torch.float16)

    weight = _gemv_weight(qweight, qzeros, scales)
    product = torch.matmul(x.float(), weight.t().contiguous())
    expected = (product + bias).to(x.dtype)
    assert torch.equal(module(x), expected)


@pytest.mark.cpu
def test_portable_gemv_fast_forward_preserves_fp64_bias_rounding():
    in_features = out_features = 128
    codes, qweight, qzeros, scales = _gemv_fast_buffers(
        out_features, in_features, seed=31
    )
    module = AwqGEMVFastTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int16,
        register_buffers=True,
    )
    bias = torch.linspace(-1, 1, out_features, dtype=torch.float64)
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.scales.copy_(scales)
        module.qzeros.copy_(qzeros)
    module.bias = bias
    x = torch.randn(2, in_features, dtype=torch.float16)

    weight = _gemv_fast_weight(codes, scales[:1], qzeros[:1])
    product = torch.matmul(x.float(), weight.t())
    expected = (product + bias).to(x.dtype)
    assert torch.equal(module(x), expected)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_gemv_fast_dequant_peak_is_bounded_and_matches_oracle():
    in_features = out_features = 4096
    codes, qweight, qzeros, scales = _gemv_fast_buffers(
        out_features, in_features, seed=29
    )
    qweight = qweight.cuda()
    qzeros = qzeros.cuda()
    scales = scales.cuda()

    with torch.inference_mode():
        _dequantize_awq_gemv_fast(qweight, qzeros, scales, bits=4, group_size=GROUP_SIZE)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        actual = _dequantize_awq_gemv_fast(
            qweight, qzeros, scales, bits=4, group_size=GROUP_SIZE
        )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline

    assert actual.shape == (out_features, in_features)
    assert actual.dtype == torch.float32
    assert actual.is_contiguous()
    assert torch.isfinite(actual).all()
    # The unmodified decode peaked at ~402 MiB by materializing full INT32
    # nibble, code, and scatter-index planes. The row-block decode holds one
    # 4096x4096 FP32 weight (64 MiB) plus bounded scratch.
    assert peak <= 192 * MIB, f"GEMV_FAST dequant peaked {peak / MIB:.1f} MiB"

    # An uneven group tail exercises the gather path against a scalar decode.
    small = (128, 192)
    small_codes, small_qweight, small_qzeros, small_scales = _gemv_fast_buffers(
        small[0], small[1], seed=33
    )
    small_actual = _dequantize_awq_gemv_fast(
        small_qweight, small_qzeros, small_scales, bits=4, group_size=GROUP_SIZE
    )
    small_expected = _gemv_fast_weight(small_codes, small_scales[:2], small_qzeros[:2])
    assert torch.equal(small_actual, small_expected)


@_ADA_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_gemv_fast_portable_forward_peak_is_bounded():
    out_features = in_features = 4096
    codes, qweight, qzeros, scales = _gemv_fast_buffers(
        out_features, in_features, seed=37
    )
    module = AwqGEMVFastTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int16,
        register_buffers=True,
    )
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.scales.copy_(scales)
        module.qzeros.copy_(qzeros)
        module.bias.copy_(torch.linspace(-1, 1, out_features, dtype=torch.float16))
    module = module.cuda()
    x = torch.randn(1, in_features, dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        module(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        actual = module(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline

    expected = _gemv_fast_oracle(
        x, codes.cuda(), scales[:32].cuda(), qzeros[:32].cuda()
    ) + module.bias
    expected = expected.to(x.dtype)
    assert actual.dtype == x.dtype and actual.shape == (1, out_features)
    assert torch.equal(actual, expected)
    assert peak <= 80 * MIB, f"GEMV_FAST forward peaked {peak / MIB:.1f} MiB"


@_ADA_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_gemv_fast_portable_forward_peak_is_bounded_for_batched_rows():
    out_features = in_features = 4096
    rows = 128
    codes, qweight, qzeros, scales = _gemv_fast_buffers(
        out_features, in_features, seed=41
    )
    module = AwqGEMVFastTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int16,
        register_buffers=True,
    )
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.scales.copy_(scales)
        module.qzeros.copy_(qzeros)
        module.bias.copy_(torch.linspace(-1, 1, out_features, dtype=torch.float16))
    module = module.cuda()
    x = torch.randn(rows, in_features, dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        module(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        actual = module(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline

    expected = _gemv_fast_oracle(
        x, codes.cuda(), scales[:32].cuda(), qzeros[:32].cuda()
    ) + module.bias
    expected = expected.to(x.dtype)
    assert actual.dtype == x.dtype and actual.shape == (rows, out_features)
    assert peak <= 96 * MIB, f"GEMV_FAST batched forward peaked {peak / MIB:.1f} MiB"
    relative = (
        (actual.double() - expected.double()).norm()
        / expected.double().norm()
    ).item()
    assert relative <= 2e-3, f"GEMV_FAST batched relative error {relative}"


@pytest.mark.cpu
def test_gemv_fast_portable_cpu_forward_peak_is_bounded():
    out_features = in_features = 4096
    rows = 4
    codes, qweight, qzeros, scales = _gemv_fast_buffers(
        out_features, in_features, seed=43
    )
    module = AwqGEMVFastTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int16,
        register_buffers=True,
    )
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.scales.copy_(scales)
        module.qzeros.copy_(qzeros)
        module.bias.copy_(torch.linspace(-1, 1, out_features, dtype=torch.float16))
    x = torch.randn(rows, in_features, dtype=torch.float16)

    peak, actual = _cpu_peak_bytes(lambda: module(x))
    expected = _gemv_fast_oracle(x, codes, scales[:32], qzeros[:32]) + module.bias
    expected = expected.to(x.dtype)
    assert actual.dtype == x.dtype and actual.shape == (rows, out_features)
    assert peak <= 96 * MIB, f"GEMV_FAST CPU forward peaked {peak / MIB:.1f} MiB"
    relative = (
        (actual.double() - expected.double()).norm()
        / expected.double().norm()
    ).item()
    assert relative <= 2e-3, f"GEMV_FAST CPU relative error {relative}"


@pytest.mark.cpu
def test_gemv_fast_portable_non_tileable_bias_keeps_full_path():
    in_features = out_features = 128
    rows = 2
    codes, qweight, qzeros, scales = _gemv_fast_buffers(
        out_features, in_features, seed=47
    )
    module = AwqGEMVFastTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int16,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(20261247)
    bias = torch.randn(
        (rows, out_features), generator=generator, dtype=torch.float16
    )
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.scales.copy_(scales)
        module.qzeros.copy_(qzeros)
        module.bias = bias
    x = torch.randn(rows, in_features, dtype=torch.float16)

    actual = module(x)
    expected = _gemv_fast_oracle(
        x, codes, scales[:1], qzeros[:1]
    ) + bias.float()
    expected = expected.to(x.dtype)
    assert actual.shape == (rows, out_features)
    assert actual.dtype == x.dtype
    assert torch.equal(actual, expected)


@pytest.mark.cpu
def test_gemv_fast_portable_rows_above_tile_limit_keep_full_path():
    in_features, out_features = 256, 128
    rows = 129  # One row above the portable output-row tiling limit.
    codes, qweight, qzeros, scales = _gemv_fast_buffers(
        out_features, in_features, seed=53
    )
    module = AwqGEMVFastTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        pack_dtype=torch.int16,
        register_buffers=True,
    )
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.scales.copy_(scales)
        module.qzeros.copy_(qzeros)
        module.bias.copy_(
            torch.linspace(-1, 1, out_features, dtype=torch.float16)
        )
    x = torch.randn(rows, in_features, dtype=torch.float16)

    actual = module(x)
    expected = _gemv_fast_oracle(
        x, codes, scales[:2], qzeros[:2]
    ) + module.bias
    expected = expected.to(x.dtype)
    assert actual.shape == (rows, out_features)
    assert actual.dtype == x.dtype
    relative = (
        (actual.double() - expected.double()).norm()
        / expected.double().norm()
    ).item()
    assert relative <= 2e-3, f"GEMV_FAST legacy dispatch error {relative}"
