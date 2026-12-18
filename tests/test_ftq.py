# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import struct

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel import FTQGroupedLinear, FTQLinear
from gptqmodel.nn_modules.qlinear.ftq import FTQModelLinear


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


def _build_ftq_grouped_banks(device, *, rotated, gated):
    banks = []
    for _ in range(2 if gated else 1):
        experts = []
        for expert in range(3):
            bias = expert != 1
            source = nn.Linear(65, 35, bias=bias, device=device)
            if rotated:
                layer = FTQModelLinear(4, 65, 35, bias=bias, register_buffers=False)
                layer.pack_original(source)
                layer = layer.to(device)
            else:
                layer = FTQLinear.from_linear(source, bits=3.125, backend="torch")
            experts.append(layer)
        banks.append(experts)
    return banks


def _ftq_grouped_reference(x, counts, banks, gated):
    outputs = []
    start = 0
    for expert, count in enumerate(counts):
        if count:
            tokens = x[start : start + count].float()
            output = banks[0][expert](tokens)
            if gated:
                output = F.silu(output) * banks[1][expert](tokens)
            outputs.append(output)
        start += count
    return torch.cat(outputs).to(x.dtype)


def test_ftq_encode_batches_tiles(monkeypatch):
    from gptqmodel.nn_modules.qlinear import ftq as linear_ftq

    generator = torch.Generator().manual_seed(10374)
    weight = torch.randn((512, 512), generator=generator)
    rate = 8
    batches = []

    def fake_encode_tiles(tiles, *args, **kwargs):
        batches.append(tiles.shape[0])
        return torch.zeros((tiles.shape[0], 4 * rate), dtype=torch.uint8, device=tiles.device)

    monkeypatch.setattr(linear_ftq, "_encode_tiles", fake_encode_tiles)

    payload, scales, kind, delta = linear_ftq._encode_weight(weight, rate, "torch")

    assert sum(batches) == 1024
    assert len(batches) <= 2
    assert payload.numel() == 1024 * 4 * rate
    assert scales.shape == (512,)
    assert kind == 0
    assert delta == 0.0


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("rotated", [False, True])
def test_ftq_grouped_portable_matches_experts(device, gated, rotated):
    torch.manual_seed(10373)
    banks = _build_ftq_grouped_banks(device, rotated=rotated, gated=gated)
    counts = (3, 0, 5)
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        x = torch.randn(sum(counts), 65, device=device, dtype=dtype)
        grouped = FTQGroupedLinear(banks[0], up=banks[1] if gated else None, backend="torch")
        expected = _ftq_grouped_reference(x, counts, banks, gated)
        torch.testing.assert_close(grouped(x, counts), expected, rtol=1e-4, atol=1e-4)
    empty = torch.empty(0, 65, device=device, dtype=torch.float32)
    assert grouped(empty, (0, 0, 0)).shape == (0, 35)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_ftq_encode_reuses_emission_table_across_batches(monkeypatch, device):
    from gptqmodel.nn_modules.qlinear import ftq as linear_ftq
    from gptqmodel.quantization import ftq as codec_ftq

    generator = torch.Generator().manual_seed(10374)
    weight = torch.randn((128, 256), generator=generator).to(device)
    rate = 24
    _, fine_bits = codec_ftq._rate_layout(rate)
    assert fine_bits
    monkeypatch.setattr(linear_ftq, "_ENCODE_BATCH", 32)

    batches = []
    original_encode_tiles = linear_ftq._encode_tiles

    def tracking_encode_tiles(tiles, *args, **kwargs):
        batches.append(tiles.shape[0])
        return original_encode_tiles(tiles, *args, **kwargs)

    monkeypatch.setattr(linear_ftq, "_encode_tiles", tracking_encode_tiles)

    full_table_emits = []
    original_emit = codec_ftq._emit

    def tracking_emit(states, lut):
        if states.numel() == 1 << 16:
            full_table_emits.append(states.numel())
        return original_emit(states, lut)

    monkeypatch.setattr(codec_ftq, "_emit", tracking_emit)

    payload, scales, kind, delta = linear_ftq._encode_weight(weight, rate, "torch")

    assert sum(batches) == 128
    assert batches == [32, 32, 32, 32]
    assert len(full_table_emits) == 1
    assert payload.numel() == 128 * 4 * rate
    assert scales.shape == (128,)
    assert kind == 2
    assert delta == 0.5


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
@pytest.mark.parametrize("gated", [False, True])
def test_ftq_grouped_portable_does_not_rebuild_experts(device, gated, monkeypatch):
    torch.manual_seed(10373)
    banks = _build_ftq_grouped_banks(device, rotated=False, gated=gated)
    grouped = FTQGroupedLinear(banks[0], up=banks[1] if gated else None, backend="torch")
    counts = (4, 0, 4)
    x = torch.randn(sum(counts), 65, device=device, dtype=torch.bfloat16)
    expected = _ftq_grouped_reference(x, counts, banks, gated)

    constructions = []
    original_init = FTQLinear.__init__

    def tracked_init(self, *args, **kwargs):
        constructions.append(1)
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(FTQLinear, "__init__", tracked_init)
    for _ in range(2):
        torch.testing.assert_close(grouped(x, counts), expected, rtol=1e-4, atol=1e-4)
    assert constructions == []


def test_ftq_grouped_portable_coarse_codebook():
    torch.manual_seed(10373)
    experts = [
        FTQLinear.from_linear(nn.Linear(65, 35, bias=expert != 1), bits=2.0, backend="torch") for expert in range(2)
    ]
    assert experts[0]._lut_kind == 0
    assert experts[0].lut.dtype == torch.int8
    grouped = FTQGroupedLinear(experts, backend="torch")
    x = torch.randn(6, 65, dtype=torch.float16)
    expected = _ftq_grouped_reference(x, (2, 4), [experts], False)
    torch.testing.assert_close(grouped(x, (2, 4)), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("field", "match"),
    [
        ("scales", "scales"),
        ("lut", "codebook"),
    ],
)
def test_ftq_grouped_validates_packed_buffers_at_construction(field, match):
    torch.manual_seed(10373)
    experts = [
        FTQLinear.from_linear(nn.Linear(65, 35, bias=expert != 1), bits=4.125, backend="torch") for expert in range(2)
    ]
    if field == "scales":
        experts[0]._scales_wire.view(torch.float32)[0] = float("nan")
    else:
        experts[0]._lut_wire.view(torch.float16)[0, 0] = -1.0
    with pytest.raises(ValueError, match=match):
        FTQGroupedLinear(experts, backend="torch")


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
@pytest.mark.parametrize("rate", [8, 24, 63])
def test_ftq_encode_tiles_are_batch_invariant(device, rate):
    from gptqmodel.quantization import ftq as codec_ftq

    generator = torch.Generator().manual_seed(10374)
    tiles = torch.randn((6, 16, 16), generator=generator).to(device)
    _, fine_bits = codec_ftq._rate_layout(rate)
    lut = codec_ftq._builtin_lut(2 if fine_bits else 0, tiles.device)
    delta = 1 / (1 << fine_bits) if fine_bits else 0.0

    expected = codec_ftq._encode_tiles(tiles, rate, delta, lut)
    actual = torch.cat(
        [
            codec_ftq._encode_tiles(tiles[:2], rate, delta, lut),
            codec_ftq._encode_tiles(tiles[2:], rate, delta, lut),
        ]
    )
    assert torch.equal(actual, expected)
