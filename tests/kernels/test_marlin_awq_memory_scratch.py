# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Memory-bounded Marlin/AWQ-Marlin zero-point and scale preparation."""

from __future__ import annotations

from functools import partial

import pytest
import torch

from gptqmodel.nn_modules.qlinear.marlin_awq import (
    AwqMarlinLinear,
    marlin_import_exception,
)
from gptqmodel.utils import marlin as marlin_utils
from gptqmodel.utils.backend import BACKEND
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024 * 1024


def _skip_reason() -> str | None:
    if not requires_nvidia_cuda():
        return "NVIDIA CUDA required for the Marlin memory regression"
    if torch.cuda.get_device_capability() < (8, 0):
        return "Marlin requires NVIDIA CUDA compute capability >= 8.0"
    if marlin_import_exception is not None:
        return f"Marlin kernel unavailable: {marlin_import_exception}"
    return None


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
