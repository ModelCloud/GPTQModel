# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Memory-bounded Marlin/AWQ-Marlin zero-point and scale preparation."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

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


def _large_tile_skip_reason(allowed_families: tuple[str, ...]) -> str | None:
    reason = _skip_reason()
    if reason is not None:
        return reason
    family = tuning_family(torch.device("cuda", torch.cuda.current_device()))
    if family not in allowed_families:
        return (
            "Marlin fallback large-weight tiling is enabled on "
            f"{', '.join(allowed_families)} only; got tuning family {family!r}"
        )
    return None


_ADA_TILE_ONLY = pytest.mark.skipif(
    _ada_tile_skip_reason() is not None,
    reason=_ada_tile_skip_reason() or "",
)

_BLACKWELL_LARGE_TILE_ONLY = pytest.mark.skipif(
    _large_tile_skip_reason(("blackwell",)) is not None,
    reason=_large_tile_skip_reason(("blackwell",)) or "",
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


def _fallback_buffers(
    bits: int,
    seed: int,
    in_features: int = 4096,
    out_features: int = 4096,
):
    generator = torch.Generator().manual_seed(seed)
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


def _assert_awq_marlin_scale_fallback(
    bits: int,
    seed: int,
    *,
    in_features: int = 4096,
    out_features: int = 4096,
    rows: int = 64,
    peak_limit_mib: float = 60.0,
    check_determinism: bool = False,
    dtype: torch.dtype = torch.float16,
):
    device = torch.device("cuda", torch.cuda.current_device())
    in_features, out_features, codes, zeros, scales = _fallback_buffers(
        bits, seed, in_features=in_features, out_features=out_features
    )
    layer = AwqMarlinLinear(
        bits=bits,
        group_size=GROUP_SIZE,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        dtype=dtype,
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
                out_features, generator=generator, dtype=dtype
            ).to(device)
        )
        layer.post_init()
    assert layer._marlin_scale_fallback
    x = torch.randn(
        rows, in_features, generator=generator, dtype=dtype
    ).to(device)

    with torch.inference_mode():
        for _ in range(3):
            layer(x)
        peak, actual = _peak_delta(device, lambda: layer(x))
    assert peak <= peak_limit_mib * MIB, (
        f"AWQ-Marlin scale fallback peaked at {peak / MIB:.1f} MiB"
    )
    if check_determinism:
        with torch.inference_mode():
            repeated = layer(x)
        assert torch.equal(actual, repeated), "AWQ-Marlin fallback is not deterministic"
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


def _assert_gptq_marlin_fallback(
    bits: int,
    seed: int,
    *,
    sym: bool = False,
    in_features: int = 4096,
    out_features: int = 4096,
    rows: int = 64,
    peak_limit_mib: float = 72.0,
    check_determinism: bool = False,
    dtype: torch.dtype = torch.float16,
):
    device = torch.device("cuda", torch.cuda.current_device())
    in_features, out_features, codes, zeros, scales = _fallback_buffers(
        bits, seed, in_features=in_features, out_features=out_features
    )
    layer = MarlinLinear(
        bits=bits, group_size=GROUP_SIZE, desc_act=False, sym=sym,
        in_features=in_features, out_features=out_features, bias=True,
        dtype=dtype, backend=BACKEND.MARLIN,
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
                out_features, generator=generator, dtype=dtype
            ).to(device)
        )
        layer.qzero_format(format=2)
        layer.post_init()
    assert layer._marlin_scale_fallback
    x = torch.randn(
        rows, in_features, generator=generator,
        dtype=dtype
    ).to(device)
    with torch.inference_mode():
        for _ in range(3):
            layer(x)
        peak, actual = _peak_delta(device, lambda: layer(x))
    assert peak <= peak_limit_mib * MIB, (
        f"GPTQ-Marlin scale fallback peaked at {peak / MIB:.1f} MiB"
    )
    if check_determinism:
        with torch.inference_mode():
            repeated = layer(x)
        assert torch.equal(actual, repeated), "GPTQ-Marlin fallback is not deterministic"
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


@pytest.mark.parametrize(
    "in_features,out_features,rows,family,expected",
    [
        (512, 512, 64, "ada", 32 * MIB),
        (512, 512, 65, "ada", None),
        (4096, 8192, 1, "ada", 32 * MIB),
        (4096, 8192, 65, "ada", 48 * MIB),
        (4096, 8192, 128, "ada", 48 * MIB),
        (4096, 8192, 129, "ada", None),
        (4096, 8191, 128, "ada", None),
        (4096, 8192, 1, "blackwell", 48 * MIB),
        (4096, 8192, 128, "blackwell", 48 * MIB),
        (4096, 8192, 129, "blackwell", None),
        (4096, 8191, 128, "blackwell", None),
        (4096, 8192, 1, "hopper", None),
        (4096, 8192, 1, "other", None),
    ],
)
def test_marlin_fallback_tile_budget_boundaries(in_features, out_features, rows, family, expected):
    assert marlin_module._marlin_fallback_tile_budget(in_features, out_features, rows, family) == expected


@pytest.mark.parametrize(
    "in_features,out_features,rows,family,expected",
    [
        (512, 512, 64, "ada", 32 * MIB),
        (4096, 8192, 64, "ada", 32 * MIB),
        (4096, 8192, 65, "ada", None),
        (4096, 8192, 1, "blackwell", 64 * MIB),
        (512, 512, 1, "blackwell", None),
        (4096, 8192, 32, "blackwell", 64 * MIB),
        (512, 512, 32, "blackwell", None),
        (4096, 8191, 1, "blackwell", None),
        (4096, 8191, 32, "blackwell", None),
        (512, 512, 33, "blackwell", None),
        (4096, 8192, 33, "blackwell", None),
        (4096, 8192, 1, "hopper", None),
    ],
)
def test_awq_marlin_fallback_tile_budget_boundaries(in_features, out_features, rows, family, expected):
    assert marlin_awq_module._awq_marlin_fallback_tile_budget(in_features, out_features, rows, family) == expected


@pytest.mark.parametrize("family", ["ada", "blackwell"])
@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("rows", [1, 64, 128])
def test_gptq_marlin_large_weight_fallback_bounds_forward_scratch(rows, family, dtype):
    if tuning_family(torch.device("cuda", torch.cuda.current_device())) != family:
        pytest.skip(f"requires {family} tuning family")
    _assert_gptq_marlin_fallback(
        4,
        20261280 + rows,
        in_features=4096,
        out_features=8192,
        rows=rows,
        peak_limit_mib=112.0,
        check_determinism=True,
        dtype=dtype,
    )


@_BLACKWELL_LARGE_TILE_ONLY
@pytest.mark.cuda
@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("rows", [1, 16, 32])
def test_awq_marlin_large_weight_fallback_bounds_forward_scratch(rows, dtype):
    _assert_awq_marlin_scale_fallback(
        4,
        20261290 + rows,
        in_features=4096,
        out_features=8192,
        rows=rows,
        peak_limit_mib=128.0,
        check_determinism=True,
        dtype=dtype,
    )


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="NVIDIA CUDA required")
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("awq", [False, True])
def test_marlin_zero_points_single_scratch_tile(bits, awq):
    # Two full 256 KiB tiles and a short tail.
    groups, size_n = 129, 1024
    zeros = torch.randint(0, 1 << bits, (groups, size_n), dtype=torch.int32)
    expected = _marlin_zero_points_reference(zeros, size_n, bits)
    source = (_pack_awq_tensor(zeros, bits) if awq else zeros).cuda()
    prepare = marlin_utils.awq_to_marlin_zero_points if awq else marlin_utils.marlin_zero_points
    peak, result = _peak_delta(source.device, partial(prepare, source, groups, size_n, bits))
    assert torch.equal(result.cpu(), expected)
    # One expanded tile and the column maps, including allocator rounding.
    assert peak - result.nbytes <= 320 * 1024, peak - result.nbytes


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    pytest.mark.cuda, pytest.mark.skipif(not requires_nvidia_cuda(), reason="NVIDIA CUDA required")
])])
def test_gptq_marlin_packed_zero_points(bits, device):
    groups, size_n = 129, 1024
    zeros = torch.randint(0, 1 << bits, (groups, size_n), dtype=torch.int32)
    packed = _pack_gptq_n(zeros, bits)
    layer = SimpleNamespace(bits=bits, qzeros=packed.to(device), out_features=size_n,
                            in_features=groups * GROUP_SIZE)
    for extra in (0, 1):
        padded_n = size_n + extra * 64
        padded_k = (groups + extra) * GROUP_SIZE
        prepare = partial(MarlinLinear._marlin_zero_points, layer, GROUP_SIZE, padded_n, padded_k)
        if device == "cuda":
            peak, result = _peak_delta(layer.qzeros.device, prepare)
            if not extra:
                # The natural-order GPTQ codes must never expand beyond one tile and the column maps.
                assert peak - result.nbytes <= 320 * 1024, peak - result.nbytes
        else:
            result = prepare()
        logical = torch.nn.functional.pad(zeros, (0, padded_n - size_n, 0, extra))
        assert torch.equal(result.cpu(), _marlin_zero_points_reference(logical, padded_n, bits))
        assert torch.equal(layer.qzeros.cpu(), packed)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="CUDA peak allocation regression")
def test_marlin_unpack_gathers_into_weight(bits, sym):
    device = torch.device("cuda", torch.cuda.current_device())
    k, n, codes, zeros, scales = _fallback_buffers(bits, 723, 2304, 2304)
    layer = MarlinLinear(
        bits=bits, group_size=GROUP_SIZE, desc_act=False, sym=sym,
        in_features=k, out_features=n, bias=False, dtype=torch.float16,
        backend=BACKEND.MARLIN,
    ).to(device)
    layer.qweight.copy_(_pack_gptq_k(codes, bits).to(device))
    layer.qzeros.copy_(_pack_gptq_n(zeros, bits).to(device))
    layer.scales = torch.nn.Parameter(scales.to(device), requires_grad=False)
    groups = torch.arange(k, dtype=torch.int32).flip(0) // GROUP_SIZE
    columns = (128, 2176)  # Strided checkpoint slice and a short final row chunk.
    decode = partial(layer._unpack_checkpoint_weight, groups.to(device), columns)
    decode()
    peak, weight = _peak_delta(device, decode)
    offset = 1 << (bits - 1) if sym else zeros[groups]
    expected = ((codes - offset) * scales[groups])[:, slice(*columns)]
    assert torch.equal(weight.cpu(), expected)
    assert peak <= weight.nbytes + 17 * MIB
