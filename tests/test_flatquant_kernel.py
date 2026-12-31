# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Kernel oracle, dtype and storage tests for the FlatQuant Torch layer."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.flatquant import FlatQuantLinear
from gptqmodel.quantization import flatquant_codec as codec
from gptqmodel.quantization.config import FORMAT
from gptqmodel.quantization.flatquant import FlatQuantQuantResult, factor_dims
from gptqmodel.utils.backend import BACKEND


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _oracle_decode(codes, scales, in_features, group_size, bits):
    """Decode packed unsigned codes without calling the codec decoder."""

    rows = codes.shape[0]
    offset = 1 << (bits - 1)
    step = in_features if group_size is None or group_size <= 0 else int(group_size)
    out = torch.empty((rows, in_features), dtype=torch.float32)
    for row in range(rows):
        byte_row = codes[row].tolist()
        for column in range(in_features):
            bit_start = column * bits
            value = 0
            for bit in range(bits):
                position = bit_start + bit
                if (byte_row[position // 8] >> (position % 8)) & 1:
                    value |= 1 << bit
            signed = value - offset
            group = column // step
            scale = float(scales[row, group].float())
            out[row, column] = scale * signed
    return out


def _build_result(
    *,
    weight,
    left,
    right,
    diag,
    bits,
    a_bits,
    group_size,
    bias,
    act_clip=(1.0, 1.0),
):
    # The packed layout stores the transform factors and activation clipping
    # in FP16, so the independent oracle uses the same quantized values.
    left = left.to(torch.float16).to(torch.float32)
    right = right.to(torch.float16).to(torch.float32)
    diag = diag.to(torch.float16).to(torch.float32)
    act_clip = torch.tensor(act_clip, dtype=torch.float32).to(torch.float16).to(torch.float32)
    kron = torch.kron(left, right)
    inverse_t = torch.linalg.inv(kron.double()).float().T
    transformed = (weight / diag) @ inverse_t
    grid = codec.encode_weight(transformed, bits=bits, group_size=group_size)
    return FlatQuantQuantResult(
        codes=grid.codes,
        scales=grid.scales,
        left=left,
        right=right,
        diag=diag,
        act_clip=act_clip,
        bias=bias,
        in_features=weight.shape[1],
        out_features=weight.shape[0],
        bits=bits,
        a_bits=a_bits,
        group_size=group_size,
    )


def _oracle_forward(x, result, decoded, bias):
    left = result.left.double()
    right = result.right.double()
    diag = result.diag.double()
    transformed = (x.double() * diag) @ torch.kron(left, right)
    if result.a_bits < 16:
        qmax = (1 << (result.a_bits - 1)) - 1
        low, high = result.act_clip.double().tolist()
        amin = transformed.amin(dim=-1, keepdim=True).clamp(max=0)
        amax = transformed.amax(dim=-1, keepdim=True).clamp(min=0)
        lower_bound = amin * low
        upper_bound = amax * high
        peak = torch.maximum(lower_bound.abs(), upper_bound.abs())
        scale = torch.where(peak == 0, torch.ones_like(peak), peak / qmax)
        codes = torch.round(transformed / scale).clamp(-(qmax + 1), qmax)
        transformed = codes * scale
    out = transformed @ decoded.double().T
    if bias is not None:
        out = out + bias.double()
    return out.float()


def _make_module(in_features, out_features, *, bits, a_bits, group_size, bias, dtype=torch.float32):
    return FlatQuantLinear(
        bits=bits,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        group_size=group_size,
        desc_act=False,
        sym=True,
        a_bits=a_bits,
        pack_dtype=torch.int32,
        dtype=dtype,
        backend=BACKEND.FLATQUANT_TORCH,
        format=FORMAT.FLATQUANT,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", codec.SUPPORTED_BITS)
@pytest.mark.parametrize("a_bits", codec.SUPPORTED_ACT_BITS)
@pytest.mark.parametrize("group_size", [-1, 4])
def test_flatquant_forward_matches_oracle(device, bits, a_bits, group_size):
    in_features, out_features = 12, 7
    generator = torch.Generator(device="cpu").manual_seed(17 + bits + a_bits)
    weight = torch.randn(out_features, in_features, generator=generator)
    r, s = factor_dims(in_features)
    left = torch.randn(r, r, generator=generator) + torch.eye(r) * 2.0
    right = torch.randn(s, s, generator=generator) + torch.eye(s) * 2.0
    diag = torch.rand(in_features, generator=generator) + 0.5
    bias = torch.randn(out_features, generator=generator)
    result = _build_result(
        weight=weight,
        left=left,
        right=right,
        diag=diag,
        bits=bits,
        a_bits=a_bits,
        group_size=group_size,
        bias=bias,
        act_clip=(0.9, 0.95),
    )
    module = _make_module(in_features, out_features, bits=bits, a_bits=a_bits, group_size=group_size, bias=True)
    module.pack(linear=None, flatquant_result=result)
    module = module.to(device)

    decoded = _oracle_decode(result.codes, result.scales, in_features, group_size, bits)
    x = torch.randn(5, in_features, generator=generator)
    expected = _oracle_forward(x, result, decoded, bias)
    with torch.inference_mode():
        actual = module(x.to(device)).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    # Force the output-row tiling path with a small tile budget.
    module.DECODE_TILE_VALUES = 2 * in_features
    with torch.inference_mode():
        tiled = module(x.to(device)).cpu()
    torch.testing.assert_close(tiled, expected, rtol=1e-4, atol=1e-4)
    del module.DECODE_TILE_VALUES
    with torch.inference_mode():
        repeated = module(x.to(device)).cpu()
    torch.testing.assert_close(repeated, actual, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_flatquant_forward_dtypes_and_shapes(device, dtype):
    in_features, out_features, group_size = 12, 9, 4
    generator = torch.Generator().manual_seed(23)
    weight = torch.randn(out_features, in_features, generator=generator)
    r, s = factor_dims(in_features)
    left = torch.randn(r, r, generator=generator) + torch.eye(r) * 2.0
    right = torch.randn(s, s, generator=generator) + torch.eye(s) * 2.0
    diag = torch.rand(in_features, generator=generator) + 0.5
    bias = torch.randn(out_features, generator=generator)
    result = _build_result(
        weight=weight,
        left=left,
        right=right,
        diag=diag,
        bits=4,
        a_bits=4,
        group_size=group_size,
        bias=bias,
    )
    module = _make_module(in_features, out_features, bits=4, a_bits=4, group_size=group_size, bias=True, dtype=dtype)
    module.pack(linear=None, flatquant_result=result)
    module = module.to(device=device, dtype=dtype)

    decoded = _oracle_decode(result.codes, result.scales, in_features, group_size, 4)
    x = torch.randn(3, 5, in_features, generator=generator)
    expected = _oracle_forward(x, result, decoded, bias)
    with torch.inference_mode():
        actual = module(x.to(device=device, dtype=dtype))
    assert actual.dtype == dtype
    assert actual.shape == (3, 5, out_features)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=tol, atol=tol)

    # Empty leading rows keep the dtype and shape contract.
    empty = torch.empty((0, in_features), dtype=dtype, device=device)
    with torch.inference_mode():
        empty_out = module(empty)
    assert empty_out.shape == (0, out_features)
    assert empty_out.dtype == dtype

    # The first eager forward fixes the activation dtype.
    if device == "cpu":
        with pytest.raises(RuntimeError):
            module(x.to(dtype=torch.float64))
        with pytest.raises(RuntimeError):
            module.to(torch.float64)


def test_flatquant_biasless_effective_weight_and_storage():
    in_features, out_features = 12, 7
    generator = torch.Generator().manual_seed(31)
    weight = torch.randn(out_features, in_features, generator=generator)
    r, s = factor_dims(in_features)
    left = torch.randn(r, r, generator=generator) + torch.eye(r) * 2.0
    right = torch.randn(s, s, generator=generator) + torch.eye(s) * 2.0
    diag = torch.rand(in_features, generator=generator) + 0.5
    result = _build_result(
        weight=weight,
        left=left,
        right=right,
        diag=diag,
        bits=4,
        a_bits=16,
        group_size=-1,
        bias=None,
        act_clip=(1.0, 1.0),
    )
    module = _make_module(in_features, out_features, bits=4, a_bits=16, group_size=-1, bias=False)
    module.pack(linear=None, flatquant_result=result)
    state = module.state_dict()
    assert "weight" not in state
    for key in (
        "fq_codes",
        "fq_scales",
        "fq_left",
        "fq_right",
        "fq_diag",
        "fq_act_clip",
    ):
        assert key in state
    assert "bias" not in state
    assert module.bias is None
    assert module.fq_codes.dtype == torch.uint8
    assert module.fq_scales.dtype == torch.float16
    assert module.fq_left.shape == (r, r) and module.fq_left.dtype == torch.float16
    assert module.fq_right.shape == (s, s) and module.fq_right.dtype == torch.float16
    assert module.fq_diag.shape == (in_features,) and module.fq_diag.dtype == torch.float16
    assert module.fq_act_clip.shape == (2,) and module.fq_act_clip.dtype == torch.float16

    decoded = _oracle_decode(result.codes, result.scales, in_features, -1, 4)
    expected_weight = (
        decoded.double() @ torch.kron(result.left.double(), result.right.double()).T * result.diag.double()
    ).float()
    effective = module.effective_weight()
    torch.testing.assert_close(effective, expected_weight, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(module.dequantize_weight(), decoded, rtol=1e-4, atol=1e-4)

    x = torch.randn(4, in_features, generator=generator)
    with torch.inference_mode():
        y = module(x)
    expected_y = x @ expected_weight.T
    torch.testing.assert_close(y, expected_y, rtol=1e-4, atol=1e-4)


def test_flatquant_kernel_validation_and_pack_checks():
    in_features, out_features = 12, 7
    r, s = factor_dims(in_features)
    generator = torch.Generator().manual_seed(41)
    weight = torch.randn(out_features, in_features, generator=generator)
    left = torch.eye(r)
    right = torch.eye(s)
    diag = torch.ones(in_features)
    result = _build_result(
        weight=weight,
        left=left,
        right=right,
        diag=diag,
        bits=4,
        a_bits=4,
        group_size=-1,
        bias=None,
    )
    module = _make_module(in_features, out_features, bits=4, a_bits=4, group_size=-1, bias=False)
    module.pack(linear=None, flatquant_result=result)
    for bad_bits in (1, 5, 16, True):
        with pytest.raises((NotImplementedError, ValueError, TypeError)):
            _make_module(12, 7, bits=bad_bits, a_bits=4, group_size=-1, bias=False)
    for bad_a_bits in (1, 5, 32, True):
        with pytest.raises((NotImplementedError, ValueError, TypeError)):
            _make_module(12, 7, bits=4, a_bits=bad_a_bits, group_size=-1, bias=False)


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_zero_clip_decodes_to_zero(device):
    weight = torch.ones(1, 2, device=device)
    bias = torch.tensor([0.25], device=device)
    result = _build_result(
        weight=weight,
        left=torch.ones(1, 1, device=device),
        right=torch.eye(2, device=device),
        diag=torch.ones(2, device=device),
        bits=4,
        a_bits=4,
        group_size=-1,
        bias=bias,
        act_clip=(0.0, 1.0),
    )
    module = _make_module(2, 1, bits=4, a_bits=4, group_size=-1, bias=True).to(device)
    module.pack(flatquant_result=result)
    out = module(torch.tensor([[-4.0, -3.0], [0.0, 0.0], [4.0, 3.0]], device=device))
    torch.testing.assert_close(out[:2], bias.expand(2, 1), rtol=0, atol=0)
    assert out[2, 0] > 6.0


@pytest.mark.parametrize("bias", [False, True])
def test_flatquant_pack_rejects_bias_mismatch(bias):
    result = _build_result(
        weight=torch.ones(1, 4), left=torch.eye(2), right=torch.eye(2), diag=torch.ones(4),
        bits=4, a_bits=16, group_size=-1, bias=None if bias else torch.ones(1),
    )
    module = _make_module(4, 1, bits=4, a_bits=16, group_size=-1, bias=bias)
    with pytest.raises(ValueError, match="bias"):
        module.pack(flatquant_result=result)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", ["pack", "load"])
def test_flatquant_rejects_singular_stored_factor(device, stage):
    result = _build_result(
        weight=torch.ones(1, 4), left=torch.eye(2), right=torch.eye(2), diag=torch.ones(4),
        bits=4, a_bits=16, group_size=-1, bias=None,
    )
    module = _make_module(4, 1, bits=4, a_bits=16, group_size=-1, bias=False).to(device)
    factor = torch.tensor([[1., 1.], [1., 1.0001]], device=device)
    if stage == "pack":
        result.left.copy_(factor)
        with pytest.raises(ValueError, match="singular"):
            module.pack(flatquant_result=result)
    else:
        module.pack(flatquant_result=result)
        state = module.state_dict()
        state["fq_right"] = factor.half()
        module.load_state_dict(state)
        with pytest.raises(ValueError, match="singular"):
            module(torch.ones(1, 4, device=device))
