# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import struct

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel import FTQLinear


@pytest.mark.parametrize("rate", [9, 24, 35, 46, 53, 63, 64])
def test_ftq_coarse_ring_and_fine_plane_layout(rate):
    # Repeat a known word across the coarse ring. Extract the reference
    # state from a string so it covers both wraparound and cross-word windows.
    fine_bits = max(0, rate // 8 - 2)
    words = rate - fine_bits * 8
    coarse = 0xFEDCBA98
    payload = bytearray(coarse.to_bytes(4, "little") * words)
    payload.extend(b"\xff" * (4 * rate - len(payload)))
    lut = torch.arange(1024, dtype=torch.float16).repeat(2, 1).T.contiguous() / 128
    scales = torch.arange(1, 17, dtype=torch.float32)
    layer = FTQLinear(
        shape=(16, 16),
        rate_q3=rate,
        payload=torch.tensor(list(payload), dtype=torch.uint8),
        scales=scales,
        lut_kind=2,
        fine_delta=0.125,
        flags=8,
        lut=lut,
    )

    stream = f"{coarse:032b}" * words
    extended = stream[-16:] + stream
    expected = []
    for pair in range(1, 129):
        end = pair * len(stream) // 128
        state = int(extended[end : end + 16], 2)
        code = (state * 1640531527) % 2**32
        magnitude = (code // 2**21 % 1024) / 128
        residual = (2**fine_bits - 1) / 16
        expected.extend(
            ((-1 if code & 2**15 else 1) * magnitude + residual, (-1 if code & 2**31 else 1) * magnitude + residual)
        )
    expected = torch.tensor(expected).reshape(16, 16) * scales[:, None]
    torch.testing.assert_close(layer.dequantize_weight(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_ftq_linear_roundtrip(tmp_path, device, dtype):
    generator = torch.Generator().manual_seed(31)
    source = nn.Linear(29, 19)
    with torch.no_grad():
        source.weight.copy_(torch.randn(source.weight.shape, generator=generator))
        source.bias.copy_(torch.randn(source.bias.shape, generator=generator))
    linear = FTQLinear.from_linear(source.to(device), bits=4.125)
    x = torch.randn((2, 3, source.in_features), generator=generator).to(device=device, dtype=dtype)

    weight = linear.dequantize_weight()
    assert (weight - source.weight).square().mean() < source.weight.square().mean() * 0.06
    expected = F.linear(x.double(), weight.double(), source.bias.double()).to(dtype)
    torch.testing.assert_close(linear(x), expected, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(linear(x), expected, rtol=2e-3, atol=2e-3)

    path = tmp_path / "projection.safetensors"
    linear.save_safetensors(path, "projection.weight")
    reloaded = FTQLinear.from_safetensors(path, "projection.weight", device=device)
    torch.testing.assert_close(reloaded(x), linear(x), rtol=0, atol=0)
    assert all(tensor.shape != source.weight.shape for tensor in reloaded.buffers())
    for first, second in zip(linear.buffers(), reloaded.buffers()):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="activation dtype"):
        reloaded(x.to(torch.float32 if dtype != torch.float32 else torch.bfloat16))


def test_ftq_variable_rates_and_rotation():
    # A zero ring reads the first pair. All-one fine planes add half a step.
    band_bytes = [8 * 4 * rate for rate in (8, 24) * 4]
    records = []
    offset = 0
    tiles = []
    for band, size in enumerate(band_bytes):
        rate, delta = (24, 0.25) if band % 2 else (8, 0.0)
        records.append(struct.pack("<QfH2x", offset, delta, rate))
        tile = [0] * (64 if band % 2 else 32) + ([255] * 32 if band % 2 else [])
        tiles.extend(tile * 8)
        offset += size
    row_meta = torch.tensor([list(record) for record in records], dtype=torch.uint8)
    packed_signs = torch.tensor([0xA5] * 16, dtype=torch.uint8)
    lut = torch.zeros(512, 2, dtype=torch.float16)
    lut[0] = torch.tensor([1.0, 2.0])
    arguments = {
        "shape": (17, 21),
        "rate_q3": 8,
        "payload": torch.tensor(tiles, dtype=torch.uint8),
        "scales": torch.arange(1, 129, dtype=torch.float32) / 128,
        "lut_kind": 3,
        "fine_delta": 0,
        "flags": 15,
        "lut": lut,
        "row_meta": row_meta,
        "signs_in": packed_signs,
        "signs_out": packed_signs,
    }
    layer = FTQLinear(**arguments)

    hadamard = torch.ones(1, 1, dtype=torch.float64)
    for _ in range(7):
        hadamard = torch.kron(hadamard, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    signs = torch.tensor([-1, 1, -1, 1, 1, -1, 1, -1]).repeat(16)
    rotation = hadamard * signs / 128**0.5
    residual = torch.tensor([0.0, 0.125]).repeat_interleave(16).repeat(4)
    stored = (torch.tensor([1.0, 2.0]).repeat(64) + residual[:, None]) * arguments["scales"][:, None]
    expected = (rotation.T @ stored.double() @ rotation)[:17, :21]
    x = torch.arange(21, dtype=torch.float32)[None] / 21
    torch.testing.assert_close(layer.dequantize_weight(), expected.float(), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(layer(x), (x.double() @ expected.T).float(), atol=2e-6, rtol=2e-6)
    assert layer(x[:0]).shape == (0, 17)

    row_meta[1, 0] ^= 1
    with pytest.raises(ValueError, match="row_meta"):
        FTQLinear(**arguments)
