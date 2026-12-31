# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Kernel oracle, dtype and storage tests for the AffineQuant Torch layer."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from gptqmodel.looper.affinequant_processor import AffineQuantQuantResult
from gptqmodel.nn_modules.qlinear.affinequant import AffineQuantLinear
from gptqmodel.quantization.affinequant_codec import encode_weight
from gptqmodel.quantization.config import FORMAT
from gptqmodel.utils.backend import BACKEND


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _payload(
    *,
    bits: int,
    group_size: int,
    sym: bool,
    in_features: int,
    out_features: int,
    with_bias: bool,
    seed: int = 7,
    device: str = "cpu",
):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randn((out_features, in_features), generator=generator, dtype=torch.float32)
    shift = torch.randn(in_features, generator=generator, dtype=torch.float32) * 0.1
    matrix = torch.eye(in_features, dtype=torch.float32) + 0.05 * torch.randn(
        (in_features, in_features), generator=generator, dtype=torch.float32
    )
    inverse = torch.linalg.inv(matrix.double()).float()
    bias = torch.randn(out_features, generator=generator, dtype=torch.float32) if with_bias else None
    transformed = weight @ matrix.T
    grid = encode_weight(transformed, bits=bits, group_size=group_size, sym=sym)
    folded = shift @ weight.T
    if bias is not None:
        folded = folded + bias
    result = AffineQuantQuantResult(
        codes=grid.codes,
        scales=grid.scales,
        zeros=grid.zeros_packed,
        inverse=inverse,
        shift=shift,
        bias=folded,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        group_size=group_size,
        sym=sym,
    )
    return weight, inverse, grid, folded, result


def _diagonal_payload(
    *,
    bits: int,
    group_size: int,
    sym: bool,
    in_features: int,
    out_features: int,
    with_bias: bool,
    seed: int = 11,
    layout_version: str = "affinequant-v2",
    square_inverse: bool = False,
):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randn((out_features, in_features), generator=generator, dtype=torch.float32)
    shift = torch.randn(in_features, generator=generator, dtype=torch.float32) * 0.1
    diagonal = torch.linspace(0.25, 1.5, in_features, dtype=torch.float32)
    diagonal[0] = 1e-4
    inverse = torch.reciprocal(diagonal)
    if square_inverse:
        inverse = torch.diag(inverse)
    bias = torch.randn(out_features, generator=generator, dtype=torch.float32) if with_bias else None
    transformed = weight * diagonal.unsqueeze(0)
    grid = encode_weight(transformed, bits=bits, group_size=group_size, sym=sym)
    folded = shift @ weight.T
    if bias is not None:
        folded = folded + bias
    result = AffineQuantQuantResult(
        codes=grid.codes,
        scales=grid.scales,
        zeros=grid.zeros_packed,
        inverse=inverse,
        shift=shift,
        bias=folded,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        group_size=group_size,
        sym=sym,
        layout_version=layout_version,
        use_matrix=False,
    )
    return weight, diagonal, inverse, grid, folded, result


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("sym", [True, False])
def test_affinequant_forward_matches_oracle(device, bits, sym):
    in_features, out_features, group_size = 17, 13, 4
    _, _, grid, folded, result = _payload(
        bits=bits,
        group_size=group_size,
        sym=sym,
        in_features=in_features,
        out_features=out_features,
        with_bias=False,
        device=device,
    )
    module = AffineQuantLinear(
        bits=bits,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        desc_act=False,
        sym=sym,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
    )
    module.pack(linear=None, affinequant_result=result)
    module = module.to(device)

    x = torch.randn((5, in_features), dtype=torch.float32, device=device)
    x_cpu = x.detach().cpu()
    with torch.inference_mode():
        actual = module(x).cpu()
    stored_shift = result.shift.to(torch.float16).float().double()
    stored_inverse = result.inverse.to(torch.float16).float().double()
    expected = ((x_cpu.double() - stored_shift) @ stored_inverse) @ grid.decoded.double().T + folded.double()
    torch.testing.assert_close(actual, expected.float(), rtol=1e-4, atol=1e-4)

    # Force the output-row tiling path with a small tile budget.
    original_tile = AffineQuantLinear.DECODE_TILE_VALUES
    AffineQuantLinear.DECODE_TILE_VALUES = 2 * in_features
    try:
        with torch.inference_mode():
            tiled = module(x).cpu()
    finally:
        AffineQuantLinear.DECODE_TILE_VALUES = original_tile
    torch.testing.assert_close(tiled, actual, rtol=1e-5, atol=1e-5)
    with torch.inference_mode():
        repeated = module(x).cpu()
    torch.testing.assert_close(repeated, actual, rtol=0, atol=0)
    assert module.bias is None
    assert module.aq_bias is not None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_affinequant_forward_dtypes_and_shapes(device, dtype):
    in_features, out_features, group_size = 12, 9, 4
    _, _, _, folded, result = _payload(
        bits=4,
        group_size=group_size,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        with_bias=True,
        device=device,
    )
    module = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        group_size=group_size,
        desc_act=False,
        sym=False,
        pack_dtype=torch.int32,
        dtype=dtype,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
    )
    module.pack(linear=None, affinequant_result=result)
    module = module.to(device)

    x = torch.randn((2, 3, in_features), dtype=dtype, device=device)
    with torch.inference_mode():
        actual = module(x)
    assert actual.dtype == dtype
    assert actual.shape == (2, 3, out_features)

    empty = torch.empty((0, in_features), dtype=dtype, device=device)
    with torch.inference_mode():
        empty_out = module(empty)
    assert empty_out.shape == (0, out_features)
    assert empty_out.dtype == dtype

    # The first eager forward fixes the activation dtype.
    other = torch.float16 if dtype != torch.float16 else torch.float32
    with pytest.raises(RuntimeError):
        module(torch.zeros((1, in_features), dtype=other, device=device))


@pytest.mark.parametrize("operand,storage_dtype", [("inverse", "float16"), ("bias", "float32")])
def test_affinequant_pack_rejects_unrepresentable_operands(operand, storage_dtype):
    in_features, out_features, group_size = 8, 4, 4
    _, _, _, folded, result = _payload(
        bits=4,
        group_size=group_size,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        with_bias=False,
    )
    value = 1e5 if operand == "inverse" else 1e100
    setattr(result, operand, torch.full_like(getattr(result, operand), value, dtype=torch.float64))
    module = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
    )
    with pytest.raises(ValueError, match=storage_dtype):
        module.pack(linear=None, affinequant_result=result)


@pytest.mark.parametrize("tile_values", [16, 1 << 20])
def test_affinequant_forward_retains_no_decoded_weight(tile_values):
    in_features, out_features, group_size = 16, 8, 8
    _, _, _, _, result = _payload(
        bits=4,
        group_size=group_size,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        with_bias=True,
    )
    module = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        group_size=group_size,
        desc_act=False,
        sym=False,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
    )
    module.pack(linear=None, affinequant_result=result)
    module.DECODE_TILE_VALUES = tile_values
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: saved.append(tensor) or tensor, lambda tensor: tensor):
        module(torch.randn((3, in_features), requires_grad=True))
    assert not saved
    keys = set(module.state_dict())
    assert keys == {
        "aq_codes",
        "aq_scales",
        "aq_zeros",
        "aq_inverse",
        "aq_shift",
        "bias",
    }
    assert "weight" not in keys
    for name in ("_decoded", "_weight_cache", "_effective_weight"):
        assert not hasattr(module, name)


def test_affinequant_effective_and_model_frame_weight():
    in_features, out_features, group_size = 12, 7, 4
    _, _, grid, _, result = _payload(
        bits=4,
        group_size=group_size,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        with_bias=False,
    )
    module = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
    )
    module.pack(linear=None, affinequant_result=result)
    inverse = result.inverse.to(torch.float16).float()
    expected = grid.decoded @ inverse.T
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = module.effective_weight(torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        module.model_frame_weight(dtype=torch.float32),
        expected,
        rtol=1e-5,
        atol=1e-5,
    )
    assert module.model_frame_weight(dtype=torch.float32).shape == (
        out_features,
        in_features,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_affinequant_diagonal_forward_and_effective_weight(device):
    in_features, out_features, group_size = 17, 13, 4
    _, _, _, grid, folded, result = _diagonal_payload(
        bits=4,
        group_size=group_size,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        with_bias=True,
    )
    assert torch.count_nonzero(result.shift) > 0
    assert torch.count_nonzero(folded) > 0
    module = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        group_size=group_size,
        desc_act=False,
        sym=False,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
        layout_version="affinequant-v2",
        use_matrix=False,
    )
    assert module.aq_inverse.shape == (in_features,)
    module.pack(linear=None, affinequant_result=result)
    module = module.to(device)
    assert module.aq_inverse.shape == (in_features,)
    assert module.aq_inverse.dtype == torch.float16

    x = torch.randn((5, in_features), dtype=torch.float32, device=device)
    x_cpu = x.detach().cpu()
    with torch.inference_mode():
        actual = module(x).cpu()
    stored_shift = result.shift.to(torch.float16).float().double()
    stored_inverse = result.inverse.to(torch.float16).float().double()
    expected = ((x_cpu.double() - stored_shift) * stored_inverse) @ grid.decoded.double().T + folded.double()
    torch.testing.assert_close(actual, expected.float(), rtol=1e-4, atol=1e-4)

    original_tile = AffineQuantLinear.DECODE_TILE_VALUES
    AffineQuantLinear.DECODE_TILE_VALUES = 2 * in_features
    try:
        with torch.inference_mode():
            tiled = module(x).cpu()
    finally:
        AffineQuantLinear.DECODE_TILE_VALUES = original_tile
    torch.testing.assert_close(tiled, actual, rtol=1e-5, atol=1e-5)

    stored_inverse_fp32 = result.inverse.to(torch.float16).float()
    expected_weight = grid.decoded * stored_inverse_fp32.unsqueeze(0)
    torch.testing.assert_close(
        module.effective_weight(torch.float32).cpu(),
        expected_weight,
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        module.model_frame_weight(dtype=torch.float32).cpu(),
        expected_weight,
        rtol=1e-5,
        atol=1e-5,
    )


def test_affinequant_diagonal_pack_rejects_unrepresentable_inverse():
    in_features, out_features, group_size = 8, 4, 4
    _, _, _, _, _, result = _diagonal_payload(
        bits=4,
        group_size=group_size,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        with_bias=False,
    )
    result = replace(result, inverse=torch.full((in_features,), 1e5, dtype=torch.float32))
    module = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
        layout_version="affinequant-v2",
        use_matrix=False,
    )
    with pytest.raises(ValueError, match="float16"):
        module.pack(linear=None, affinequant_result=result)


def test_affinequant_diagonal_legacy_square_and_inconsistent_metadata():
    in_features, out_features, group_size = 8, 4, 4
    _, _, _, _, _, vector_result = _diagonal_payload(
        bits=4,
        group_size=group_size,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        with_bias=False,
    )
    _, _, _, grid, folded, square_result = _diagonal_payload(
        bits=4,
        group_size=group_size,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        with_bias=False,
        layout_version="affinequant-v1",
        square_inverse=True,
    )

    legacy = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
        layout_version="affinequant-v1",
        use_matrix=False,
    )
    legacy.pack(linear=None, affinequant_result=square_result)
    assert legacy.aq_inverse.shape == (in_features, in_features)
    x = torch.randn((3, in_features), dtype=torch.float32)
    with torch.inference_mode():
        actual = legacy(x)
    stored_shift = square_result.shift.to(torch.float16).float().double()
    stored_inverse = square_result.inverse.to(torch.float16).float().double()
    expected = ((x.double() - stored_shift) @ stored_inverse) @ grid.decoded.double().T + folded.double()
    torch.testing.assert_close(actual, expected.float(), rtol=1e-4, atol=1e-4)

    diagonal = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
        layout_version="affinequant-v2",
        use_matrix=False,
    )
    square_v2 = replace(vector_result, inverse=torch.diag(vector_result.inverse))
    with pytest.raises(ValueError, match="inverse"):
        diagonal.pack(linear=None, affinequant_result=square_v2)

    matrix = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
        layout_version="affinequant-v2",
        use_matrix=True,
    )
    with pytest.raises(ValueError, match="inverse|use_matrix"):
        matrix.pack(linear=None, affinequant_result=vector_result)

    legacy_for_mismatch = AffineQuantLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.AFFINEQUANT_TORCH,
        format=FORMAT.AFFINEQUANT,
        layout_version="affinequant-v1",
        use_matrix=False,
    )
    with pytest.raises(ValueError, match="layout_version"):
        legacy_for_mismatch.pack(linear=None, affinequant_result=vector_result)

    diagonal.aq_inverse = torch.eye(in_features, dtype=torch.float16)
    with pytest.raises(ValueError, match="inverse"):
        diagonal.validate_decode_range()
