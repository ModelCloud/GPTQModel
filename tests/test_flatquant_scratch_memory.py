# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded FlatQuant codec, forward and dequantization scratch.

The peak tests fail on the pre-change implementation: ``decode_weight``
materialized several full int64 row-chunk planes, the forward quantized and
concatenated whole activation/output planes, and ``dequantize_weight``
concatenated decoded tiles.  Parity tests pin bitwise outputs against the
pre-change forward path and an independent FP64 oracle.
"""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.flatquant import FlatQuantLinear
from gptqmodel.quantization import flatquant_codec as codec
from gptqmodel.quantization.config import FORMAT
from gptqmodel.quantization.flatquant import (
    FlatQuantQuantResult,
    _quantize_activation_rows,
    factor_dims,
    kron_right,
)
from gptqmodel.utils.backend import BACKEND


MIB = 1 << 20
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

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
        for pointer in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[pointer]

    def _track(self, result):
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in self._refs or pointer in self._ignore:
                continue
            self._refs[pointer] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _measure_peak_mib(fn, ignore=()):
    warm = fn()
    del warm
    gc.collect()
    probe = _LiveBytesProbe(ignore)
    with probe:
        output = fn()
    return probe.peak / MIB, output


def _make_result(
    in_features: int,
    out_features: int,
    *,
    bits: int = 4,
    a_bits: int = 4,
    group_size: int = 128,
    seed: int = 19,
    nonidentity: bool = False,
    bias: bool = True,
) -> FlatQuantQuantResult:
    generator = torch.Generator().manual_seed(seed)
    r, s = factor_dims(in_features)
    if nonidentity:
        left = torch.eye(r) + 0.1 * torch.randn((r, r), generator=generator)
        right = torch.eye(s) + 0.1 * torch.randn((s, s), generator=generator)
    else:
        left = torch.eye(r)
        right = torch.eye(s)
    left = left.to(torch.float16).float()
    right = right.to(torch.float16).float()
    diag = (torch.rand(in_features, generator=generator) * 0.5 + 0.75).to(torch.float16).float()
    act_clip = torch.tensor([0.9, 0.95], dtype=torch.float16).float()
    groups = codec.group_count(in_features, group_size)
    scales = (torch.rand((out_features, groups), generator=generator) * 0.1 + 0.1).to(torch.float16)
    upper = 1 << bits
    codes = torch.randint(0, upper, (out_features, in_features), generator=generator, dtype=torch.uint8)
    packed = codec.pack_codes(codes.to(torch.int64), bits)
    stored_bias = torch.randn(out_features, generator=generator) if bias else None
    return FlatQuantQuantResult(
        codes=packed,
        scales=scales,
        left=left,
        right=right,
        diag=diag,
        act_clip=act_clip,
        bias=stored_bias,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        a_bits=a_bits,
        group_size=group_size,
    )


def _make_module(result: FlatQuantQuantResult, device: torch.device) -> FlatQuantLinear:
    module = FlatQuantLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=result.bias is not None,
        group_size=result.group_size,
        desc_act=False,
        sym=True,
        a_bits=result.a_bits,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        backend=BACKEND.FLATQUANT_TORCH,
        format=FORMAT.FLATQUANT,
    )
    module.pack(flatquant_result=result)
    return module.to(device)


def _legacy_forward(module: FlatQuantLinear, x: torch.Tensor) -> torch.Tensor:
    """The pre-change full-plane forward, kept as a bitwise oracle."""

    rows = module.input_rows(x)
    dtype = x.dtype
    flat = x.reshape(rows, module.in_features)
    with torch.inference_mode():
        work = flat.to(torch.float32)
        diag = module.fq_diag.to(torch.float32)
        left = module.fq_left.to(torch.float32)
        right = module.fq_right.to(torch.float32)
        transformed = kron_right(work * diag, left, right)
        del work
        if module.a_bits < 16:
            clip = module.fq_act_clip.float()
            transformed = _quantize_activation_rows(transformed, module.a_bits, clip[0], clip[1])
        rows_per_tile = max(1, module.DECODE_TILE_VALUES // max(1, module.in_features))
        bias = getattr(module, "bias", None)
        chunks = []
        for start in range(0, module.out_features, rows_per_tile):
            stop = min(start + rows_per_tile, module.out_features)
            weight = module._decoded_rows(start, stop, dtype=torch.float32)
            y = torch.nn.functional.linear(transformed, weight)
            if bias is not None:
                y = y + bias[start:stop].to(torch.float32)
            chunks.append(y)
            del weight
        del transformed
        out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
        del chunks
    return out.reshape(*x.shape[:-1], module.out_features).to(dtype)


def _oracle_decode(codes, scales, in_features, group_size, bits):
    rows = codes.shape[0]
    offset = 1 << (bits - 1)
    step = in_features if group_size <= 0 or group_size >= in_features else group_size
    out = torch.empty((rows, in_features), dtype=torch.float32)
    for row in range(rows):
        byte_row = codes[row].cpu().tolist()
        scale_row = scales[row].cpu().float().tolist()
        for column in range(in_features):
            bit_start = column * bits
            value = 0
            for bit in range(bits):
                position = bit_start + bit
                if (byte_row[position // 8] >> (position % 8)) & 1:
                    value |= 1 << bit
            out[row, column] = scale_row[column // step] * (value - offset)
    return out


def _oracle_forward(module: FlatQuantLinear, x: torch.Tensor) -> torch.Tensor:
    rows = module.input_rows(x)
    flat = x.reshape(rows, module.in_features).double()
    left = module.fq_left.double()
    right = module.fq_right.double()
    diag = module.fq_diag.double()
    transformed = (flat * diag) @ torch.kron(left, right)
    if module.a_bits < 16:
        qmax = (1 << (module.a_bits - 1)) - 1
        low, high = module.fq_act_clip.double().tolist()
        amin = transformed.amin(dim=-1, keepdim=True).clamp(max=0)
        amax = transformed.amax(dim=-1, keepdim=True).clamp(min=0)
        peak = torch.maximum((-amin * low).abs(), (amax * high).abs())
        scale = torch.where(peak == 0, torch.ones_like(peak), peak / qmax)
        codes = torch.round(transformed / scale).clamp(-(qmax + 1), qmax)
        transformed = codes * scale
    decoded = (
        _oracle_decode(
            module.fq_codes,
            module.fq_scales,
            module.in_features,
            module.requested_group_size,
            module.bits,
        )
        .to(x.device)
        .double()
    )
    out = transformed @ decoded.T
    if module.bias is not None:
        out = out + module.bias.double()
    return out.float()


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_codec_peak_memory(device):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(11)
    weight = torch.randn((2048, 2048), generator=generator, dtype=torch.float32).to(device)

    encode_peak, grid = _measure_peak_mib(
        lambda: codec.encode_weight(weight, bits=4, group_size=128),
        ignore=(weight,),
    )
    assert encode_peak <= 60.0, f"encode peak {encode_peak:.1f} MiB"

    decode_peak, decoded = _measure_peak_mib(
        lambda: codec.decode_weight(
            grid.codes,
            grid.scales,
            in_features=2048,
            group_size=128,
            bits=4,
        ),
        ignore=(grid.codes, grid.scales),
    )
    assert decode_peak <= 55.0, f"decode peak {decode_peak:.1f} MiB"
    assert torch.equal(decoded, grid.decoded)


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_forward_peak_memory(device):
    device = torch.device(device)
    in_features = 2048 if device.type == "cpu" else 4096
    out_features = in_features
    rows_list = (1, 16, 512) if device.type == "cpu" else (1, 16, 2048)
    result = _make_result(in_features, out_features, group_size=128)
    module = _make_module(result, device)
    for rows in rows_list:
        x = torch.randn((rows, in_features), dtype=torch.float16, device=device)
        with torch.inference_mode():
            peak, output = _measure_peak_mib(
                lambda: module(x),
                ignore=(x,) + tuple(module.buffers()),
            )
        limit = 35.0 if rows <= 16 else (35.0 if device.type == "cpu" else 100.0)
        assert peak <= limit, f"rows={rows} forward peak {peak:.1f} MiB"
        assert output.shape == (rows, out_features)
        assert output.dtype == x.dtype


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("a_bits", [4, 16])
def test_flatquant_forward_matches_legacy_and_oracle(device, dtype, a_bits):
    in_features, out_features = 24, 17
    result = _make_result(
        in_features,
        out_features,
        bits=4,
        a_bits=a_bits,
        group_size=4,
        nonidentity=True,
    )
    module = _make_module(result, torch.device(device))
    module.DECODE_TILE_VALUES = 3 * in_features
    module.ACTIVATION_TILE_VALUES = 2 * in_features
    x = torch.randn((5, in_features), dtype=dtype, device=device)
    x_copy = x.clone()
    buffers = {name: tensor.clone() for name, tensor in module.named_buffers() if tensor is not None}
    with torch.inference_mode():
        actual = module(x)
        legacy = _legacy_forward(module, x)
        repeated = module(x)
    assert actual.dtype == dtype and actual.shape == (5, out_features)
    assert torch.equal(actual, legacy)
    assert torch.equal(actual, repeated)
    assert torch.equal(x, x_copy)
    for name, expected in buffers.items():
        assert torch.equal(getattr(module, name), expected), name

    oracle = _oracle_forward(module, x)
    tol = 1e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2e-2)
    torch.testing.assert_close(actual.float(), oracle, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_tiled_dequantize_weight_matches_cat(device):
    in_features, out_features = 32, 17
    result = _make_result(in_features, out_features, group_size=8, nonidentity=True)
    module = _make_module(result, torch.device(device))
    module.DECODE_TILE_VALUES = 2 * in_features
    with torch.inference_mode():
        actual = module.dequantize_weight()
        rows_per_tile = max(1, module.DECODE_TILE_VALUES // module.in_features)
        chunks = [
            module._decoded_rows(start, min(start + rows_per_tile, out_features))
            for start in range(0, out_features, rows_per_tile)
        ]
        expected = torch.cat(chunks, dim=0)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_flatquant_codec_decode_dtypes(device, dtype):
    device = torch.device(device)
    result = _make_result(64, 32, group_size=16, nonidentity=True)
    decoded = codec.decode_weight(
        result.codes.to(device),
        result.scales.to(device),
        in_features=result.in_features,
        group_size=result.group_size,
        bits=result.bits,
        dtype=dtype,
    )
    expected = _oracle_decode(
        result.codes,
        result.scales,
        result.in_features,
        result.group_size,
        result.bits,
    ).to(device=device, dtype=dtype)
    assert decoded.dtype == dtype
    assert torch.equal(decoded, expected)
