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
import math
import threading
import types
import weakref

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.flatquant_processor import FlatQuantProcessor
from gptqmodel.looper.input_cache import CapturedAttnMasks
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.flatquant import FlatQuantLinear
from gptqmodel.quantization import flatquant_codec as codec
from gptqmodel.quantization.config import FORMAT
from gptqmodel.quantization.flatquant import (
    FlatQuantBlockTrainer,
    FlatQuantQuantResult,
    FlatQuantTargetSpec,
    _quantize_activation_rows,
    factor_dims,
    fake_quant_activation,
    fake_quant_weight,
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


def _legacy_row_logit(logit, rows, reference):
    if logit is None:
        return None
    if logit.device != reference.device or logit.dtype != reference.dtype:
        logit = logit.to(device=reference.device, dtype=reference.dtype)
    if logit.numel() == 1:
        return logit.reshape(1, 1).expand(rows, 1)
    if tuple(logit.shape) == (rows, 1):
        return logit
    if tuple(logit.shape) == (rows,):
        return logit.reshape(rows, 1)
    raise ValueError("legacy row logit shape mismatch")


def _legacy_clip_weight_rows(weight, low_logit, up_logit):
    row_max = weight.amax(dim=1, keepdim=True).clamp_min(0) if up_logit is not None else None
    if low_logit is not None:
        row_min = weight.amin(dim=1, keepdim=True).clamp_max(0)
        weight = torch.maximum(weight, row_min * torch.sigmoid(low_logit))
    if row_max is not None:
        weight = torch.minimum(weight, row_max * torch.sigmoid(up_logit))
    return weight


def _legacy_fake_quant_weight(weight, *, bits, group_size, low_logit=None, up_logit=None):
    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    low = _legacy_row_logit(low_logit, rows, weight)
    up = _legacy_row_logit(up_logit, rows, weight)
    work = weight.to(torch.float32) if weight.dtype not in (torch.float32, torch.float64) else weight
    work = _legacy_clip_weight_rows(work, low, up)
    qmax = float((1 << (bits - 1)) - 1)
    lower = -(qmax + 1.0)
    if group_size <= 0 or group_size >= columns:
        peak = work.abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(peak, min=1e-5) / qmax
        quotient = work / scale
        codes = ((torch.round(quotient) - quotient).detach() + quotient).clamp(lower, qmax)
        return (codes * scale).to(dtype=weight.dtype)
    parts = []
    start = 0
    while start < columns:
        stop = min(start + group_size, columns)
        part = work[:, start:stop]
        peak = part.abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(peak, min=1e-5) / qmax
        quotient = part / scale
        codes = ((torch.round(quotient) - quotient).detach() + quotient).clamp(lower, qmax)
        parts.append(codes * scale)
        start = stop
    return torch.cat(parts, dim=1).to(dtype=weight.dtype)


def _legacy_fake_quant_activation(x, *, a_bits, low_logit=None, up_logit=None):
    if a_bits == 16:
        return x
    lead = x.shape[:-1]
    columns = int(x.shape[-1])
    rows = int(math.prod(lead)) if len(lead) else 1
    work = x.to(torch.float32) if x.dtype not in (torch.float32, torch.float64) else x
    flat = work.reshape(rows, columns)
    low = _legacy_row_logit(low_logit, rows, flat)
    up = _legacy_row_logit(up_logit, rows, flat)
    quantized = _quantize_activation_rows(
        flat,
        a_bits,
        torch.sigmoid(low) if low is not None else None,
        torch.sigmoid(up) if up is not None else None,
        ste=True,
    )
    return quantized.reshape(x.shape).to(dtype=x.dtype)


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_fake_quant_parity_legacy(device):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(23)
    for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
        weight = torch.randn((7, 11), generator=generator).to(device=device, dtype=dtype)
        low = torch.randn((7, 1), generator=generator).to(device=device, dtype=dtype)
        up = torch.randn((7, 1), generator=generator).to(device=device, dtype=dtype)
        for bits in (2, 4, 8):
            for group_size in (-1, 2, 5, 11, 16):
                for low_logit, up_logit in ((None, None), (low, up)):
                    expected = _legacy_fake_quant_weight(
                        weight,
                        bits=bits,
                        group_size=group_size,
                        low_logit=low_logit,
                        up_logit=up_logit,
                    )
                    actual = fake_quant_weight(
                        weight,
                        bits=bits,
                        group_size=group_size,
                        low_logit=low_logit,
                        up_logit=up_logit,
                    )
                    assert actual.dtype == expected.dtype
                    assert torch.equal(actual, expected), (dtype, bits, group_size)
        for shape in ((3, 13), (2, 3, 7), (0, 5), (2, 0, 5)):
            x = torch.randn(shape, generator=generator).to(device=device, dtype=dtype)
            rows = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
            for a_bits in (2, 4, 8, 16):
                for logit_kind in ("none", "scalar", "row"):
                    if logit_kind == "none":
                        low, up = None, None
                    elif logit_kind == "scalar":
                        low = torch.randn((1,), generator=generator).to(device=device, dtype=torch.float32)
                        up = torch.randn((1,), generator=generator).to(device=device, dtype=torch.float32)
                    else:
                        low = torch.randn((rows, 1), generator=generator).to(
                            device=device, dtype=torch.float32
                        )
                        up = torch.randn((rows, 1), generator=generator).to(
                            device=device, dtype=torch.float32
                        )
                    expected = _legacy_fake_quant_activation(x, a_bits=a_bits, low_logit=low, up_logit=up)
                    actual = fake_quant_activation(x, a_bits=a_bits, low_logit=low, up_logit=up)
                    assert actual.dtype == expected.dtype and actual.shape == expected.shape
                    assert torch.equal(actual, expected), (dtype, shape, a_bits, logit_kind)


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_fake_quant_chunk_boundaries(device):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(31)
    weight = torch.randn((3, 700_000), generator=generator).to(device=device, dtype=torch.float16)
    low = torch.randn((3, 1), generator=generator).to(device=device, dtype=torch.float32)
    up = torch.randn((3, 1), generator=generator).to(device=device, dtype=torch.float32)
    expected = _legacy_fake_quant_weight(
        weight, bits=4, group_size=128, low_logit=low, up_logit=up
    )
    actual = fake_quant_weight(weight, bits=4, group_size=128, low_logit=low, up_logit=up)
    assert torch.equal(actual, expected)

    x = torch.randn((4, 1_100_000), generator=generator).to(dtype=torch.float16, device=device)
    expected = _legacy_fake_quant_activation(x, a_bits=4)
    actual = fake_quant_activation(x, a_bits=4)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_fake_quant_gradient_parity(device):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(29)
    for dtype in (torch.float32, torch.float16):
        weight = torch.randn((5, 9), generator=generator).to(dtype=dtype)
        low = torch.randn((5, 1), generator=generator)
        up = torch.randn((5, 1), generator=generation_generator())
        for bits, group_size in ((4, 3), (4, -1)):
            expected_weight = weight.clone().to(device=device).detach().requires_grad_(True)
            actual_weight = weight.clone().to(device=device).detach().requires_grad_(True)
            expected_low = low.clone().to(device=device).detach().requires_grad_(True)
            actual_low = low.clone().to(device=device).detach().requires_grad_(True)
            expected_up = up.clone().to(device=device).detach().requires_grad_(True)
            actual_up = up.clone().to(device=device).detach().requires_grad_(True)
            expected = _legacy_fake_quant_weight(
                expected_weight,
                bits=bits,
                group_size=group_size,
                low_logit=expected_low,
                up_logit=expected_up,
            )
            actual = fake_quant_weight(
                actual_weight,
                bits=bits,
                group_size=group_size,
                low_logit=actual_low,
                up_logit=actual_up,
            )
            assert torch.equal(actual, expected)
            probe = torch.arange(expected.numel(), dtype=expected.dtype, device=device).reshape(expected.shape)
            (expected * probe).sum().backward()
            (actual * probe).sum().backward()
            assert torch.equal(actual_weight.grad, expected_weight.grad)
            assert torch.equal(actual_low.grad, expected_low.grad)
            assert torch.equal(actual_up.grad, expected_up.grad)

        x = torch.randn((4, 6), generator=generator).to(dtype=dtype)
        low = torch.randn((4, 1), generator=generation_generator())
        up = torch.randn((4, 1), generator=generation_generator())
        expected_x = x.clone().to(device=device).detach().requires_grad_(True)
        actual_x = x.clone().to(device=device).requires_grad_(True)
        expected_low = low.clone().to(device=device).requires_grad_(True)
        actual_low = low.clone().to(device=device).requires_grad_(True)
        expected_up = up.clone().to(device=device).requires_grad_(True)
        actual_up = up.clone().to(device=device).requires_grad_(True)
        expected = _legacy_fake_quant_activation(
            expected_x, a_bits=4, low_logit=expected_low, up_logit=expected_up
        )
        actual = fake_quant_activation(actual_x, a_bits=4, low_logit=actual_low, up_logit=actual_up)
        assert torch.equal(actual, expected)
        probe = torch.arange(expected.numel(), dtype=expected.dtype, device=device).reshape(expected.shape)
        (expected * probe).sum().backward()
        (actual * probe).sum().backward()
        assert torch.equal(actual_x.grad, expected_x.grad)
        assert torch.equal(actual_low.grad, expected_low.grad)
        assert torch.equal(actual_up.grad, expected_up.grad)


def generation_generator():
    return torch.Generator(device="cpu").manual_seed(29)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("kind", ["activation", "weight"])
def test_flatquant_fake_quant_grad_peak_memory(device, dtype, kind):
    device = torch.device(device)
    if kind == "activation":
        rows, columns = (2048, 4096) if device.type == "cpu" else (4096, 4096)
        x = torch.randn((rows, columns), device=device, dtype=dtype, requires_grad=True)

        def run():
            x.grad = None
            output = fake_quant_activation(x, a_bits=4)
            output.sum().backward()
            return output.detach()

        limit = 160.0 if device.type == "cpu" else 300.0
        ignore = (x,)
    else:
        rows, columns = (2048, 2048) if device.type == "cpu" else (4096, 4096)
        weight = torch.randn((rows, columns), device=device, dtype=dtype, requires_grad=True)

        def run():
            weight.grad = None
            output = fake_quant_weight(weight, bits=4, group_size=128)
            output.sum().backward()
            return output.detach()

        limit = 90.0 if device.type == "cpu" else 300.0
        ignore = (weight,)
    peak, _ = _measure_peak_mib(run, ignore=ignore)
    assert peak <= limit, f"{kind} {dtype} grad peak {peak:.1f} MiB > {limit:.1f} MiB"


def _make_block(hidden):
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(hidden, hidden, bias=True)

        def forward(self, x, attention_mask=None, position_ids=None):
            del attention_mask, position_ids
            return self.proj(x)

    return Block()


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_trainer_working_block_peak(device):
    device = torch.device(device)
    torch.manual_seed(3)
    block = _make_block(1024).to(device=device)
    spec = FlatQuantTargetSpec("proj", bits=4, a_bits=4, group_size=128)
    peak, _ = _measure_peak_mib(
        lambda: FlatQuantBlockTrainer(block, [spec], device=device, seed=0),
        ignore=tuple(block.parameters()),
    )
    assert peak <= 6.0, f"trainer construction peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_trainer_peak_memory(device):
    device = torch.device(device)
    torch.manual_seed(4)
    hidden, rows, batches = 512, 512, 2
    block = _make_block(hidden).to(device=device)
    spec = FlatQuantTargetSpec("proj", bits=4, a_bits=4, group_size=128)
    generator = torch.Generator(device="cpu").manual_seed(5)
    inputs = [
        [torch.randn((1, rows, hidden), generator=generator).to(device=device, dtype=torch.float32)]
        for _ in range(batches)
    ]
    with torch.no_grad():
        targets = [block(batch[0]) for batch in inputs]
    input_copies = [tensor.clone() for batch in inputs for tensor in batch]
    target_copies = [target.clone() for target in targets]

    def run():
        trainer = FlatQuantBlockTrainer(block, [spec], device=device, seed=0, diag_init="ones")
        return trainer.train(
            inputs=inputs,
            targets=targets,
            epochs=1,
            lr=1e-2,
            clip_lr=1e-2,
            micro_batch=2,
        )

    ignore = tuple(block.parameters()) + tuple(tensor for batch in inputs for tensor in batch) + tuple(targets)
    peak, results = _measure_peak_mib(run, ignore=ignore)
    assert peak <= 32.0, f"trainer peak {peak:.1f} MiB"
    assert torch.isfinite(results["proj"].codes.float()).all()
    for actual, expected in zip((t for b in inputs for t in b), input_copies):
        assert torch.equal(actual, expected)
    for actual, expected in zip(targets, target_copies):
        assert torch.equal(actual, expected)


def _make_processor_case(*, device, hidden, rows, batches, diag_init, use_masks=False):
    torch.manual_seed(6)
    pristine = _make_block(hidden).to(device=device)
    live = nn.Linear(hidden, hidden, bias=True).to(device=device)
    named = NamedModule(live, "proj", "proj", 0)
    named.state["projection_roles"] = ("o",)
    qcfg = types.SimpleNamespace(
        bits=4,
        a_bits=4,
        group_size=128,
        share_qkv=True,
        share_gate_up=True,
        diag_init=diag_init,
        alpha=0.3,
        seed=0,
        transform_init="identity",
        clip_init_logit=4.0,
        lwc=True,
        lac=True,
        epochs=1,
        lr=5e-3,
        clip_lr=5e-2,
        weight_decay=0.0,
        micro_batch=2,
        warmup_steps=0,
        pack_dtype=torch.int32,
    )
    generator = torch.Generator(device="cpu").manual_seed(7)
    inputs = [
        [torch.randn((1, rows, hidden), generator=generator).to(device=device, dtype=torch.float32)]
        for _ in range(batches)
    ]
    with torch.no_grad():
        targets = [pristine(batch[0]) for batch in inputs]
    masks = None
    resident = []
    if use_masks:
        masks = CapturedAttnMasks()
        for _ in range(batches):
            attention_mask = torch.ones((1, rows), dtype=torch.long)
            keep = torch.ones(rows, dtype=torch.bool)
            keep[: rows // 2] = False
            masks.capture(attention_mask, keep)
            resident.extend((attention_mask, keep))
    processor = object.__new__(FlatQuantProcessor)
    processor.gptq_model = None
    processor.tasks = {"proj": {"module": named, "qcfg": qcfg, "fwd_counter": 1}}
    processor._fq_pristine = {0: pristine}
    processor._fq_layer_state = {
        0: {
            "inputs": inputs,
            "kwargs": [{} for _ in inputs],
            "targets": targets,
            "layer": live,
            "position_ids": None,
            "attention_masks": masks,
        }
    }
    processor._fq_clean_layer_inputs = {0: inputs}
    processor._fq_results = {}
    processor._fq_lock = threading.Lock()
    processor._fq_clean_inputs = None
    processor.lock = threading.Lock()
    processor.qcfg_dynamic = qcfg
    return processor, pristine, live, inputs, targets, resident


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_replay_preserves_inputs_across_inplace_updates(device):
    def run(inplace):
        processor, block, _, inputs, targets, _ = _make_processor_case(
            device=torch.device(device), hidden=128, rows=32, batches=1, diag_init="smoothquant"
        )
        processor.qcfg_dynamic.epochs = 2
        original = inputs[0][0].clone()

        def scale_input(_block, args):
            (x,) = args
            return (x.mul_(2) if inplace else x * 2,)

        block.register_forward_pre_hook(scale_input)
        with torch.no_grad():
            targets[0] = block(original.clone())
        processor._optimize_and_prepare_layer(0)
        assert torch.equal(inputs[0][0], original)
        return processor._fq_results["proj"]

    expected = run(False)
    actual = run(True)
    for key in ("codes", "scales", "left", "right", "diag"):
        assert torch.equal(getattr(actual, key), getattr(expected, key)), key


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_processor_peak_memory(device):
    device = torch.device(device)
    processor, pristine, live, inputs, targets, resident = _make_processor_case(
        device=device,
        hidden=512,
        rows=512,
        batches=2,
        diag_init="smoothquant",
        use_masks=True,
    )
    ignore = (
        tuple(pristine.parameters())
        + tuple(live.parameters())
        + tuple(tensor for batch in inputs for tensor in batch)
        + tuple(targets)
        + tuple(resident)
    )
    peak, _ = _measure_peak_mib(lambda: processor._optimize_and_prepare_layer(0), ignore=ignore)
    result = processor._fq_results["proj"]
    assert result.codes.dtype == torch.uint8 and result.scales.dtype == torch.float16
    assert torch.isfinite(result.left).all() and torch.isfinite(result.right).all()
    assert peak <= 35.0, f"processor layer peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_processor_matches_direct_trainer(device):
    device = torch.device(device)
    processor, pristine, live, inputs, targets, _ = _make_processor_case(
        device=device,
        hidden=128,
        rows=64,
        batches=2,
        diag_init="ones",
        use_masks=False,
    )
    processor._optimize_and_prepare_layer(0)
    expected = processor._fq_results["proj"]
    trainer = FlatQuantBlockTrainer(
        pristine,
        [
            FlatQuantTargetSpec(
                "proj", bits=4, a_bits=4, group_size=128, transform_group="proj"
            )
        ],
        device=device,
        seed=0,
        transform_init="identity",
        clip_init_logit=4.0,
        diag_init="ones",
        diag_alpha=0.3,
        activation_peaks={},
        weight_peaks={},
        lwc=True,
        lac=True,
    )
    direct = trainer.train(
        inputs=inputs,
        targets=targets,
        batch_kwargs=[{} for _ in inputs],
        epochs=1,
        lr=5e-3,
        clip_lr=5e-2,
        weight_decay=0.0,
        micro_batch=2,
        warmup_steps=0,
    )["proj"]
    for field in ("codes", "scales", "left", "right", "diag", "act_clip"):
        assert torch.equal(getattr(expected, field), getattr(direct, field)), field
    assert live._fq_replay is not None


@pytest.mark.parametrize("device", DEVICES)
def test_flatquant_strided_activation_peak_memory(device):
    processor = object.__new__(FlatQuantProcessor)
    block = nn.Sequential(nn.Identity())
    x = torch.randn(4096, 4, 1024, dtype=torch.bfloat16, device=device).transpose(0, 1)
    keep = torch.arange(x.shape[0] * x.shape[1], device=device).reshape(x.shape[:2]) % 3 != 0
    x[~keep] = 100
    masks = CapturedAttnMasks()
    masks.capture(None, keep)

    def run():
        return processor._collect_activation_peaks(
            pristine=block, anchor_paths=["0"], clean_inputs=[[x]], batch_kwargs=[{}],
            attention_masks=masks, device=x.device,
        )

    peak, peaks = _measure_peak_mib(run, ignore=[x, keep])
    assert peak < 24, f"strided activation peak {peak:.1f} MiB"
    assert torch.equal(peaks["0"], x[keep].abs().amax(0).float())
