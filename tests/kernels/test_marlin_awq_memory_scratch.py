# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Memory-bounded Marlin/AWQ-Marlin zero-point and scale preparation."""

from __future__ import annotations

from functools import partial

import pytest
import torch

import gptqmodel.nn_modules.qlinear.marlin as marlin_module
import gptqmodel.nn_modules.qlinear.marlin_awq as marlin_awq_module
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.marlin_awq import (
    AwqMarlinLinear,
    marlin_import_exception,
)
from gptqmodel.quantization.awq.utils.packing_utils import (
    pack_awq,
)
from gptqmodel.utils import marlin as marlin_utils
from gptqmodel.utils.arch import tuning_family
from gptqmodel.utils.backend import BACKEND
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024 * 1024
GROUP_SIZE = 128


def _skip_reason() -> str | None:
    if not requires_nvidia_cuda():
        return "NVIDIA CUDA required for the Marlin memory regression"
    if torch.cuda.get_device_capability() < (8, 0):
        return "Marlin requires NVIDIA CUDA compute capability >= 8.0"
    if marlin_import_exception is not None:
        return f"Marlin kernel unavailable: {marlin_import_exception}"
    return None


def _ada_tile_skip_reason() -> str | None:
    reason = _skip_reason()
    if reason is not None:
        return reason
    family = tuning_family(torch.device("cuda", torch.cuda.current_device()))
    if family != "ada":
        return (
            "Marlin fallback forward tiling is enabled on Ada (SM 8.9) only; "
            f"got tuning family {family!r}"
        )
    return None


_ADA_TILE_ONLY = pytest.mark.skipif(
    _ada_tile_skip_reason() is not None,
    reason=_ada_tile_skip_reason() or "",
)


def _pack_awq_tensor(unpacked: torch.Tensor, bits: int) -> torch.Tensor:
    pack_factor = 32 // bits
    order = (0, 2, 4, 6, 1, 3, 5, 7) if bits == 4 else tuple(range(pack_factor))
    packed = torch.zeros(
        (unpacked.shape[0], unpacked.shape[1] // pack_factor),
        dtype=torch.int32,
    )
    for lane, source in enumerate(order):
        packed.bitwise_or_(unpacked[:, source::pack_factor] << (lane * bits))
    return packed


def _marlin_zero_points_reference(
    zero_points: torch.Tensor, size_n: int, bits: int
) -> torch.Tensor:
    """Independent Torch oracle for Marlin's zero-point permutation and pack."""
    scale_perm = [i + 8 * j for i in range(8) for j in range(8)]
    interleave = [0, 2, 4, 6, 1, 3, 5, 7] if bits == 4 else [0, 2, 1, 3]
    pack_factor = 32 // bits
    zp = zero_points.reshape(-1, len(scale_perm))[:, scale_perm]
    zp = zp.reshape(-1, len(interleave))[:, interleave].ravel()
    zp = zp.reshape(zero_points.shape[0], size_n).to(torch.int32)
    fields = zp.reshape(zero_points.shape[0], size_n // pack_factor, pack_factor)
    shifts = torch.arange(pack_factor, dtype=torch.int32) * bits
    return (fields << shifts).sum(dim=2, dtype=torch.int32)


def _peak_delta(device: torch.device, fn):
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    return peak, result


def _pack_gptq_k(codes: torch.Tensor, bits: int) -> torch.Tensor:
    k, n = codes.shape
    pack_factor = 32 // bits
    shifts = (
        torch.arange(pack_factor, dtype=torch.int64) * bits
    ).view(pack_factor, 1)
    words = (
        codes.reshape(k // pack_factor, pack_factor, n).to(torch.int64) << shifts
    ).sum(1)
    return words.to(torch.int32)


def _pack_gptq_n(codes: torch.Tensor, bits: int) -> torch.Tensor:
    groups, n = codes.shape
    pack_factor = 32 // bits
    shifts = torch.arange(pack_factor, dtype=torch.int64) * bits
    words = (
        codes.reshape(groups, n // pack_factor, pack_factor).to(torch.int64)
        << shifts
    ).sum(-1)
    return words.to(torch.int32)


def _fp64_affine_forward(
    x: torch.Tensor,
    codes: torch.Tensor,
    zeros: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    in_features = codes.shape[0]
    group_size = GROUP_SIZE
    group_index = (
        torch.arange(in_features, device=codes.device) // group_size
    )
    weight = (
        codes.double() - zeros.double()[group_index]
    ) * scales.double()[group_index]
    result = x.double() @ weight
    if bias is not None:
        result = result + bias.double()
    return result


@pytest.mark.parametrize("bits", [4, 8])
def test_awq_to_marlin_zero_points_chunked_matches_oracle(bits):
    torch.manual_seed(20261229 + bits)
    groups, size_n = 2048, 1024
    zero_points = torch.randint(
        0, 1 << bits, (groups, size_n), dtype=torch.int32
    )
    packed = _pack_awq_tensor(zero_points, bits)
    actual = marlin_utils.awq_to_marlin_zero_points(
        packed, groups, size_n, bits
    )
    expected = _marlin_zero_points_reference(zero_points, size_n, bits)
    assert torch.equal(actual, expected)


def test_marlin_scale_cast_is_exact_matches_full_roundtrip():
    torch.manual_seed(20261229)
    exact = torch.randn(64, 257).to(torch.float16).to(torch.float32)
    assert marlin_utils.marlin_scale_cast_is_exact(exact, torch.float16)

    inexact = exact.clone()
    inexact[-1, -1] = torch.nextafter(inexact[-1, -1], torch.tensor(float("inf")))
    assert not marlin_utils.marlin_scale_cast_is_exact(inexact, torch.float16)

    nan_scales = exact.clone()
    nan_scales[3, 4] = float("nan")
    assert (
        marlin_utils.marlin_scale_cast_is_exact(nan_scales, torch.float16)
        == torch.equal(
            nan_scales, nan_scales.to(torch.float16).to(torch.float32)
        )
    )


@pytest.mark.parametrize("bits", [4, 8])
def test_marlin_zero_points_chunked_matches_oracle(bits):
    torch.manual_seed(20261230 + bits)
    groups, size_n = 2048, 1024
    zero_points = torch.randint(
        0, 1 << bits, (groups, size_n), dtype=torch.int32
    )
    actual = marlin_utils.marlin_zero_points(
        zero_points, groups, size_n, bits
    )
    expected = _marlin_zero_points_reference(zero_points, size_n, bits)
    assert torch.equal(actual, expected)


@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
@pytest.mark.parametrize("bits", [4, 8])
def test_awq_zero_point_preparation_does_not_expand_on_gpu(bits):
    device = torch.device("cuda", torch.cuda.current_device())
    groups, size_n = 32, 11008
    pack_factor = 32 // bits
    packed = torch.randint(
        0,
        1 << 30,
        (groups, size_n // pack_factor),
        dtype=torch.int32,
        device=device,
    )
    output_bytes = groups * (size_n // pack_factor) * 4

    peak, actual = _peak_delta(
        device,
        partial(marlin_utils.awq_to_marlin_zero_points, packed, groups, size_n, bits),
    )
    assert actual.shape == (groups, size_n // pack_factor)
    assert peak <= output_bytes + 2 * MIB, (
        f"zero-point preparation allocated {peak} bytes; expected at most "
        f"the {output_bytes}-byte packed output plus a bounded chunk"
    )
    del actual, packed


@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
@pytest.mark.parametrize("bits", [4, 8])
def test_marlin_zero_points_does_not_expand_on_gpu(bits):
    device = torch.device("cuda", torch.cuda.current_device())
    groups, size_n = 128, 11008
    pack_factor = 32 // bits
    logical = torch.randint(
        0, 1 << bits, (groups, size_n), dtype=torch.int32, device=device
    )
    output_bytes = groups * (size_n // pack_factor) * 4

    peak, actual = _peak_delta(
        device,
        partial(
            marlin_utils.marlin_zero_points, logical, groups, size_n, bits
        ),
    )
    assert actual.shape == (groups, size_n // pack_factor)
    assert peak <= output_bytes + 2 * MIB, (
        f"zero-point packing allocated {peak} bytes; expected at most "
        f"the {output_bytes}-byte packed output plus a bounded chunk"
    )
    del actual, logical


@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_marlin_scale_cast_check_is_chunked_on_gpu():
    device = torch.device("cuda", torch.cuda.current_device())
    scales = torch.randn(
        128, 11008, dtype=torch.float32, device=device
    ).to(torch.float16).to(torch.float32)
    assert scales.numel() * scales.element_size() == 128 * 11008 * 4

    peak, exact = _peak_delta(
        device,
        partial(marlin_utils.marlin_scale_cast_is_exact, scales, torch.float16),
    )
    assert exact is True
    assert peak <= 4 * MIB, (
        f"scale exactness check allocated {peak} bytes, expected bounded chunks"
    )
    del scales


@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_awq_marlin_post_init_bounds_staging_peak():
    device = torch.device("cuda", torch.cuda.current_device())
    bits, group_size = 4, 128
    in_features, out_features = 4096, 11008
    generator = torch.Generator().manual_seed(20261229)
    layer = AwqMarlinLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        dtype=torch.float16,
        backend=BACKEND.MARLIN,
        register_buffers=True,
    ).to(device)
    with torch.no_grad():
        layer.qweight.copy_(
            torch.randint(
                -(2**31),
                2**31 - 1,
                layer.qweight.shape,
                dtype=torch.int32,
                generator=generator,
            ).to(device)
        )
        layer.qzeros.copy_(
            torch.randint(
                -(2**31),
                2**31 - 1,
                layer.qzeros.shape,
                dtype=torch.int32,
                generator=generator,
            ).to(device)
        )
        layer.scales.copy_(
            (torch.rand(layer.scales.shape, generator=generator) * 0.01)
            .to(torch.float16)
            .to(device)
        )
        layer.bias.copy_(
            (torch.randn(layer.bias.shape, generator=generator) * 0.01)
            .to(torch.float16)
            .to(device)
        )

    pack_factor = 32 // bits
    repacked_bytes = (
        (in_features // 16)
        * (out_features * 16 // pack_factor)
        * 4
    )
    peak, _ = _peak_delta(device, layer.post_init)
    assert peak <= repacked_bytes + MIB, (
        f"post_init peak {peak} bytes exceeded repacked weight "
        f"({repacked_bytes} bytes) plus 1 MiB staging bound"
    )
    del layer


def _fallback_buffers(bits: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    in_features = out_features = 4096
    groups = in_features // GROUP_SIZE
    maxq = (1 << bits) - 1
    codes = torch.randint(
        0, maxq + 1, (in_features, out_features),
        generator=generator, dtype=torch.int32,
    )
    zeros = torch.randint(
        0, maxq + 1, (groups, out_features),
        generator=generator, dtype=torch.int32,
    )
    scales = torch.rand(
        (groups, out_features), generator=generator, dtype=torch.float32
    ) * 0.5 + 0.5
    # Make the FP32 scale table inexact in FP16 so Marlin selects its
    # checkpoint-precision fallback.
    scales[0, 0] = torch.nextafter(
        torch.tensor(0.5, dtype=torch.float32),
        torch.tensor(float("inf"), dtype=torch.float32),
    )
    return in_features, out_features, codes, zeros, scales


def _assert_awq_marlin_scale_fallback(bits: int, seed: int):
    device = torch.device("cuda", torch.cuda.current_device())
    in_features, out_features, codes, zeros, scales = _fallback_buffers(
        bits, seed
    )
    layer = AwqMarlinLinear(
        bits=bits,
        group_size=GROUP_SIZE,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        dtype=torch.float16,
        backend=BACKEND.MARLIN,
        register_buffers=True,
    ).to(device)
    generator = torch.Generator().manual_seed(seed + 1)
    qweight, qzeros = pack_awq(codes, zeros, bits)
    with torch.no_grad():
        layer.qweight.copy_(qweight.to(device))
        layer.qzeros.copy_(qzeros.to(device))
        layer.scales = torch.nn.Parameter(
            scales.to(device), requires_grad=False
        )
        layer.bias.copy_(
            torch.randn(
                out_features, generator=generator, dtype=torch.float16
            ).to(device)
        )
        layer.post_init()
    assert layer._marlin_scale_fallback
    x = torch.randn(
        64, in_features, generator=generator, dtype=torch.float16
    ).to(device)

    with torch.inference_mode():
        for _ in range(3):
            layer(x)
        peak, actual = _peak_delta(device, lambda: layer(x))
    assert peak <= 60 * MIB, (
        f"AWQ-Marlin scale fallback peaked at {peak / MIB:.1f} MiB"
    )
    expected = _fp64_affine_forward(
        x, codes.to(device), zeros.to(device), scales.to(device), layer.bias
    )
    relative = (
        (actual.double() - expected).norm() / expected.norm()
    ).item()
    assert relative <= 2e-3, f"AWQ-Marlin fallback relative error {relative}"


@_ADA_TILE_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_awq_marlin_scale_fallback_bounds_forward_scratch():
    _assert_awq_marlin_scale_fallback(4, 20261231)


@_ADA_TILE_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_awq_marlin_scale_fallback_bits8_bounds_forward_scratch():
    _assert_awq_marlin_scale_fallback(8, 20261237)


@_ADA_TILE_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_awq_marlin_scale_fallback_dequant_path(monkeypatch):
    monkeypatch.setattr(marlin_awq_module.awq_decode, "native_available", lambda device: False)
    _assert_awq_marlin_scale_fallback(4, 20261239)


@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_awq_marlin_fallback_promotes_fp64_bias():
    device = torch.device("cuda", torch.cuda.current_device())
    in_features = out_features = 512
    groups = in_features // GROUP_SIZE
    bits = 4
    generator = torch.Generator().manual_seed(20261241)
    maxq = (1 << bits) - 1
    codes = torch.randint(
        0, maxq + 1, (in_features, out_features),
        generator=generator, dtype=torch.int32,
    )
    zeros = torch.randint(
        0, maxq + 1, (groups, out_features),
        generator=generator, dtype=torch.int32,
    )
    scales = (
        torch.rand(
            (groups, out_features),
            generator=generator, dtype=torch.float32,
        ) * 0.5 + 0.5
    )
    scales[0, 0] = torch.nextafter(
        torch.tensor(0.5, dtype=torch.float32),
        torch.tensor(float("inf"), dtype=torch.float32),
    )
    layer = AwqMarlinLinear(
        bits=bits, group_size=GROUP_SIZE, desc_act=False, sym=False,
        in_features=in_features, out_features=out_features, bias=True,
        dtype=torch.float16, backend=BACKEND.MARLIN, register_buffers=True,
    ).to(device)
    qweight, qzeros = pack_awq(codes, zeros, bits)
    bias = torch.randn(out_features, generator=generator, dtype=torch.float64)
    with torch.no_grad():
        layer.qweight.copy_(qweight.to(device))
        layer.qzeros.copy_(qzeros.to(device))
        layer.scales = torch.nn.Parameter(
            scales.to(device), requires_grad=False
        )
        layer.bias = bias.to(device)
        layer.post_init()
    assert layer._marlin_scale_fallback
    x = torch.randn(
        8, in_features, generator=generator, dtype=torch.float16
    ).to(device)
    with torch.inference_mode():
        actual = layer(x)
    expected = _fp64_affine_forward(
        x, codes.to(device), zeros.to(device), scales.to(device), layer.bias
    )
    relative = (
        (actual.double() - expected).norm() / expected.norm()
    ).item()
    assert relative <= 2e-3, f"AWQ-Marlin FP64 bias relative error {relative}"


def _assert_gptq_marlin_fallback(bits: int, seed: int, *, sym: bool = False):
    device = torch.device("cuda", torch.cuda.current_device())
    in_features, out_features, codes, zeros, scales = _fallback_buffers(
        bits, seed
    )
    layer = MarlinLinear(
        bits=bits, group_size=GROUP_SIZE, desc_act=False, sym=sym,
        in_features=in_features, out_features=out_features, bias=True,
        dtype=torch.float16, backend=BACKEND.MARLIN,
    ).to(device)
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        layer.qweight.copy_(_pack_gptq_k(codes, bits).to(device))
        layer.qzeros.copy_(_pack_gptq_n(zeros, bits).to(device))
        layer.scales = torch.nn.Parameter(
            scales.to(device), requires_grad=False
        )
        layer.g_idx.copy_(
            (
                torch.arange(in_features, device=device, dtype=torch.int32)
                // GROUP_SIZE
            )
        )
        layer.bias.copy_(
            torch.randn(
                out_features, generator=generator, dtype=torch.float16
            ).to(device)
        )
        layer.qzero_format(format=2)
        layer.post_init()
    assert layer._marlin_scale_fallback
    x = torch.randn(
        64, in_features, generator=generator,
        dtype=torch.float16
    ).to(device)
    with torch.inference_mode():
        for _ in range(3):
            layer(x)
        peak, actual = _peak_delta(device, lambda: layer(x))
    assert peak <= 72 * MIB, (
        f"GPTQ-Marlin scale fallback peaked at {peak / MIB:.1f} MiB"
    )
    oracle_zeros = (
        torch.full_like(zeros, 1 << (bits - 1)) if sym else zeros
    )
    expected = _fp64_affine_forward(
        x, codes.to(device), oracle_zeros.to(device), scales.to(device),
        layer.bias,
    )
    relative = (
        (actual.double() - expected).norm() / expected.norm()
    ).item()
    assert relative <= 2e-3, (
        f"GPTQ-Marlin fallback relative error {relative} (sym={sym})"
    )


@_ADA_TILE_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_gptq_marlin_fallback_bounds_forward_scratch():
    _assert_gptq_marlin_fallback(4, 20261233)


@_ADA_TILE_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_gptq_marlin_fallback_unpack_path(monkeypatch):
    from gptqmodel.nn_modules.qlinear import _packed_cuda

    monkeypatch.setattr(_packed_cuda, "driver", None)
    monkeypatch.setattr(marlin_module, "triton_dequant", None)
    _assert_gptq_marlin_fallback(4, 20261243)


@_ADA_TILE_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_gptq_marlin_fallback_bits8_bounds_forward_scratch():
    _assert_gptq_marlin_fallback(8, 20261247)


@_ADA_TILE_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
@pytest.mark.parametrize("bits", [4, 8])
def test_gptq_marlin_fallback_symmetric_bounds_forward_scratch(bits):
    _assert_gptq_marlin_fallback(bits, 20261260 + bits, sym=True)


def _assert_awq_marlin_legacy_dispatch(bias_rows: int | None):
    device = torch.device("cuda", torch.cuda.current_device())
    in_features = out_features = 512
    groups = in_features // GROUP_SIZE
    bits = 4
    generator = torch.Generator().manual_seed(20261251)
    maxq = (1 << bits) - 1
    codes = torch.randint(
        0, maxq + 1, (in_features, out_features),
        generator=generator, dtype=torch.int32,
    )
    zeros = torch.randint(
        0, maxq + 1, (groups, out_features),
        generator=generator, dtype=torch.int32,
    )
    scales = (
        torch.rand(
            (groups, out_features),
            generator=generator, dtype=torch.float32,
        ) * 0.5 + 0.5
    )
    scales[0, 0] = torch.nextafter(
        torch.tensor(0.5, dtype=torch.float32),
        torch.tensor(float("inf"), dtype=torch.float32),
    )
    layer = AwqMarlinLinear(
        bits=bits, group_size=GROUP_SIZE, desc_act=False, sym=False,
        in_features=in_features, out_features=out_features, bias=True,
        dtype=torch.float16, backend=BACKEND.MARLIN, register_buffers=True,
    ).to(device)
    qweight, qzeros = pack_awq(codes, zeros, bits)
    with torch.no_grad():
        layer.qweight.copy_(qweight.to(device))
        layer.qzeros.copy_(qzeros.to(device))
        layer.scales = torch.nn.Parameter(
            scales.to(device), requires_grad=False
        )
        layer.bias.copy_(
            torch.randn(
                out_features, generator=generator, dtype=torch.float16
            ).to(device)
        )
        layer.post_init()
    assert layer._marlin_scale_fallback
    rows = 65 if bias_rows is None else bias_rows
    x = torch.randn(
        rows, in_features, generator=generator, dtype=torch.float16
    ).to(device)
    if bias_rows is not None:
        layer.bias = torch.randn(
            (rows, out_features),
            generator=generator,
            dtype=torch.float16,
        ).to(device)
    with torch.inference_mode():
        actual = layer(x)
    expected = _fp64_affine_forward(
        x, codes.to(device), zeros.to(device), scales.to(device), layer.bias
    )
    relative = (
        (actual.double() - expected).norm() / expected.norm()
    ).item()
    assert relative <= 2e-3, f"AWQ-Marlin legacy error {relative}"


@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_awq_marlin_fallback_rows_above_tile_limit_keep_full_path():
    _assert_awq_marlin_legacy_dispatch(bias_rows=None)


@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_awq_marlin_fallback_non_tileable_bias_keeps_full_path():
    _assert_awq_marlin_legacy_dispatch(bias_rows=8)


def _assert_gptq_marlin_legacy_dispatch(bias_rows: int | None):
    device = torch.device("cuda", torch.cuda.current_device())
    in_features = out_features = 512
    bits = 4
    groups = in_features // GROUP_SIZE
    generator = torch.Generator().manual_seed(20261253)
    maxq = (1 << bits) - 1
    codes = torch.randint(
        0, maxq + 1, (in_features, out_features),
        generator=generator, dtype=torch.int32,
    )
    zeros = torch.randint(
        0, maxq + 1, (groups, out_features),
        generator=generator, dtype=torch.int32,
    )
    scales = (
        torch.rand(
            (groups, out_features),
            generator=generator, dtype= torch.float32,
        ) * 0.5 + 0.5
    )
    scales[0, 0] = torch.nextafter(
        torch.tensor(0.5, dtype=torch.float32),
        torch.tensor(float("inf"), dtype=torch.float32),
    )
    layer = MarlinLinear(
        bits=bits, group_size=GROUP_SIZE, desc_act=False, sym=False,
        in_features=in_features, out_features=out_features, bias=True,
        dtype=torch.float16, backend=BACKEND.MARLIN,
    ).to(device)
    with torch.no_grad():
        layer.qweight.copy_(_pack_gptq_k(codes, bits).to(device))
        layer.qzeros.copy_(_pack_gptq_n(zeros, bits).to(device))
        layer.scales = torch.nn.Parameter(
            scales.to(device), requires_grad=False
        )
        layer.g_idx.copy_(
            (
                torch.arange(in_features, device=device, dtype=torch.int32)
                // GROUP_SIZE
            )
        )
        layer.bias.copy_(
            torch.randn(
                out_features, generator=generator, dtype= torch.float16
            ).to(device)
        )
        layer.qzero_format(format=2)
        layer.post_init()
    assert layer._marlin_scale_fallback
    rows = 65 if bias_rows is None else bias_rows
    x = torch.randn(
        rows, in_features, generator=generator, dtype= torch.float16
    ).to(device)
    if bias_rows is not None:
        layer.bias = torch.randn(
            (rows, out_features),
            generator=generator,
            dtype= torch.float16,
        ).to(device)
    with torch.inference_mode():
        actual = layer(x)
    expected = _fp64_affine_forward(
        x, codes.to(device), zeros.to(device), scales.to(device), layer.bias
    )
    relative = (
        (actual.double() - expected).norm() / expected.norm()
    ).item()
    assert relative <= 2e-3, f"GPTQ-Marlin legacy error {relative}"


@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_gptq_marlin_fallback_rows_above_tile_limit_keep_full_path():
    _assert_gptq_marlin_legacy_dispatch(bias_rows=None)


@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_gptq_marlin_fallback_non_tileable_bias_keeps_full_path():
    _assert_gptq_marlin_legacy_dispatch(bias_rows=8)
