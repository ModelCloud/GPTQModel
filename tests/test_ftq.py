# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import struct

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel import FTQGroupedLinear, FTQLinear
from gptqmodel.nn_modules.qlinear.ftq import _BANDS_PER_CHUNK, _ROT_IN, _ROT_OUT, FTQModelLinear
from gptqmodel.quantization.ftq import (
    _builtin_lut,
    _canonical_fine_delta,
    _decode_tiles,
    _emission_table,
    _encode_tiles,
    _rate_layout,
    _search_closed_path,
)
from gptqmodel.weight_loader import safe_open
from tests.memory_measurement import MIB, measure_peak_memory


def _zero_fine_payload(rate: int, device: str = "cpu") -> torch.Tensor:
    return torch.zeros(4 * rate, dtype=torch.uint8, device=device)


def _canonical_zero_fine_expected(rate: int, delta: float, scales: torch.Tensor) -> torch.Tensor:
    fine_bits = max(0, rate // 8 - 2)
    device = scales.device
    coarse = torch.tensor([0.5, 0.25], dtype=torch.float32, device=device).repeat(128).reshape(16, 16)
    midpoint = torch.tensor(((1 << fine_bits) - 1) / 2, dtype=torch.float32, device=device)
    return (coarse + torch.tensor(delta, dtype=torch.float32, device=device) * (-midpoint)) * scales[:, None]


def _custom_lut(device: str = "cpu") -> torch.Tensor:
    lut = torch.zeros((512, 2), dtype=torch.float16, device=device)
    lut[0] = torch.tensor([0.5, 0.25], dtype=torch.float16, device=device)
    return lut


def _zero_delta_layer(rate: int, fine_delta: float = 0.0) -> FTQLinear:
    return FTQLinear(
        shape=(16, 16),
        rate_q3=rate,
        payload=_zero_fine_payload(rate),
        scales=torch.ones(16, dtype=torch.float32),
        lut_kind=3,
        fine_delta=fine_delta,
        flags=8,
        lut=_custom_lut(),
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
@pytest.mark.parametrize(
    ("rate", "expected_delta"),
    [
        (24, 0.95),
        (25, 0.775),
        (28, 0.775),
        (29, 0.625),
        (31, 0.625),
        (33, 0.4125),
        (39, 0.35),
        (41, 0.24375),
        (47, 0.20625),
        (49, 0.140625),
        (55, 0.115625),
        (57, 0.078125),
        (63, 0.0640625),
    ],
)
def test_ftq_zero_fine_delta_uses_canonical_default(device, rate, expected_delta):
    scales = torch.linspace(0.5, 2.0, 16, dtype=torch.float32, device=device)
    payload = _zero_fine_payload(rate, device)
    lut = _custom_lut(device)
    layer = FTQLinear(
        shape=(16, 16),
        rate_q3=rate,
        payload=payload,
        scales=scales,
        lut_kind=3,
        fine_delta=0,
        flags=8,
        lut=lut,
    )
    expected = _canonical_zero_fine_expected(rate, expected_delta, scales)
    tiles = _decode_tiles(payload.reshape(1, -1), rate, 0.0, lut)
    torch.testing.assert_close(tiles[0] * scales[:, None], expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(layer.dequantize_weight(), expected, rtol=1e-6, atol=1e-6)

    x = torch.ones(2, 16, dtype=torch.float32, device=device)
    torch.testing.assert_close(layer(x), F.linear(x, expected), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("rate", [25, 33])
def test_ftq_explicit_fine_delta_overrides_canonical_default(rate):
    explicit_delta = 0.125
    scales = torch.ones(16, dtype=torch.float32)
    layer = _zero_delta_layer(rate, fine_delta=explicit_delta)
    expected = _canonical_zero_fine_expected(rate, explicit_delta, scales)
    torch.testing.assert_close(layer.dequantize_weight(), expected, rtol=1e-6, atol=1e-5)


def test_ftq_encode_tiles_zero_delta_uses_canonical_default():
    rate = 33
    delta = 0.4125
    lut = torch.zeros((512, 2), dtype=torch.float16)
    tiles = (torch.arange(4, dtype=torch.float32) - 1.5).mul(delta).repeat(64).reshape(1, 16, 16)
    # Each row stores four repetitions of the two-bit codes 0, 1, 2, 3.
    expected = torch.tensor([[0] * 68 + [0xE4] * 64], dtype=torch.uint8)

    torch.testing.assert_close(_encode_tiles(tiles, rate, delta, lut), expected, rtol=0, atol=0)
    payload = _encode_tiles(tiles, rate, 0.0, lut)
    torch.testing.assert_close(payload, expected, rtol=0, atol=0)
    torch.testing.assert_close(_decode_tiles(payload, rate, 0.0, lut), tiles, rtol=0, atol=0)


def test_ftq_variable_rate_zero_delta_uses_canonical_default():
    rate = 25
    expected_delta = 0.775
    record = struct.pack("<QfH2s", 0, 0.0, rate, b"\x00\x00")
    row_meta = torch.tensor(list(record), dtype=torch.uint8).reshape(1, 16)
    scales = torch.ones(16, dtype=torch.float32)
    layer = FTQLinear(
        shape=(16, 16),
        rate_q3=rate,
        payload=_zero_fine_payload(rate),
        scales=scales,
        lut_kind=3,
        fine_delta=0,
        flags=12,
        lut=_custom_lut(),
        row_meta=row_meta,
    )
    expected = _canonical_zero_fine_expected(rate, expected_delta, scales)
    torch.testing.assert_close(layer.dequantize_weight(), expected, rtol=1e-6, atol=1e-6)


def test_ftq_grouped_zero_delta_uses_canonical_default():
    rate = 25
    expected_delta = 0.775
    scales = torch.ones(16, dtype=torch.float32)
    experts = [_zero_delta_layer(rate) for _ in range(2)]
    grouped = FTQGroupedLinear(experts)
    expected_weight = _canonical_zero_fine_expected(rate, expected_delta, scales)
    x = torch.ones(2, 16, dtype=torch.float16)
    torch.testing.assert_close(grouped(x, (1, 1)), F.linear(x.float(), expected_weight).half(), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(("rate", "expected_delta"), [(25, 0.775), (31, 0.625), (33, 0.4125)])
def test_ftq_linear_native_path_uses_canonical_default(monkeypatch, rate, expected_delta):
    captured = {}

    class Native:
        def project(self, activation, payload, scales, lut, bias, *, out_features, rate, delta, output_dtype):
            captured["delta"] = delta
            return torch.zeros((activation.shape[0], out_features), dtype=output_dtype)

    monkeypatch.setattr("gptqmodel.nn_modules.qlinear.ftq._native_backend", lambda device, backend: Native())
    layer = _zero_delta_layer(rate)
    output = layer(torch.ones(2, 16))
    assert captured["delta"] == pytest.approx(expected_delta)
    assert output.shape == (2, 16)


def test_ftq_grouped_native_path_uses_canonical_default(monkeypatch):
    captured = {}

    class Native:
        def project(
            self,
            activation,
            payload,
            scales,
            lut,
            bias,
            *,
            out_features,
            rate,
            delta,
            output_dtype,
            groups,
            gated,
        ):
            captured["delta"] = delta
            captured["groups"] = groups
            return torch.zeros((activation.shape[0], out_features), dtype=output_dtype)

    monkeypatch.setattr("gptqmodel.nn_modules.qlinear.ftq._native_backend", lambda device, backend: Native())
    grouped = FTQGroupedLinear([_zero_delta_layer(25), _zero_delta_layer(25)])
    output = grouped(torch.ones(2, 16), (1, 1))
    assert captured["delta"] == pytest.approx(0.775)
    assert captured["groups"] == (1, 1)
    assert output.shape == (2, 16)


def test_ftq_default_key_round_trip(tmp_path):
    packed = FTQLinear.from_linear(nn.Linear(64, 16, bias=True), bits=4, backend="torch")
    path = tmp_path / "projection.safetensors"
    packed.save(dst=path)

    with safe_open(path, device="cpu") as reader:
        assert set(json.loads(reader.metadata()["ftq.manifest"])) == {"weight"}
        assert "bias" in reader.keys()

    loaded = FTQLinear.load(src=path, backend="torch")
    torch.testing.assert_close(loaded.bias, packed.bias, rtol=0, atol=0)
    torch.testing.assert_close(loaded.dequantize_weight(), packed.dequantize_weight(), rtol=0, atol=0)


def test_ftq_safetensors_zero_fine_delta_uses_canonical_default(tmp_path):
    rate = 25
    expected_delta = 0.775
    layer = _zero_delta_layer(rate)
    path = tmp_path / "projection.safetensors"
    layer.save(dst=path, key="projection.weight")
    with safe_open(path, device="cpu") as reader:
        manifest = json.loads(reader.metadata()["ftq.manifest"])["projection.weight"]
    assert manifest["fine_delta_bits"] == 0

    reloaded = FTQLinear.load(src=path, key="projection.weight")
    expected = _canonical_zero_fine_expected(rate, expected_delta, torch.ones(16, dtype=torch.float32))
    torch.testing.assert_close(reloaded.dequantize_weight(), expected, rtol=1e-3, atol=1e-3)
    x = torch.ones(2, 16, dtype=torch.float16)
    torch.testing.assert_close(reloaded(x), layer(x), rtol=0, atol=0)


def test_ftq_safetensors_preserves_legacy_fine_delta(tmp_path):
    rate = 33
    legacy_delta = 0.25
    layer = _zero_delta_layer(rate, fine_delta=legacy_delta)
    path = tmp_path / "legacy.safetensors"
    layer.save(dst=path, key="projection.weight")

    reloaded = FTQLinear.load(src=path, key="projection.weight")
    assert reloaded._fine_delta == pytest.approx(legacy_delta)
    torch.testing.assert_close(reloaded.dequantize_weight(), layer.dequantize_weight(), rtol=0, atol=0)


@pytest.mark.parametrize("rate", [32, 48, 64])
def test_ftq_from_linear_encodes_with_canonical_fine_step(tmp_path, rate):
    generator = torch.Generator().manual_seed(3)
    source = nn.Linear(64, 64, bias=False)
    with torch.no_grad():
        source.weight.copy_(torch.randn(source.weight.shape, generator=generator))

    layer = FTQLinear.from_linear(source, bits=rate / 8, backend="torch")
    canonical = _canonical_fine_delta(*_rate_layout(rate))
    assert layer._fine_delta == pytest.approx(canonical)

    tiles = (source.weight.detach() / layer.scales[:, None]).reshape(4, 16, 4, 16).transpose(1, 2).reshape(-1, 16, 16)
    legacy_delta = 1 / (1 << _rate_layout(rate)[1])
    legacy_payload = _encode_tiles(tiles, rate, legacy_delta, layer.lut).flatten()
    legacy = FTQLinear(
        shape=(64, 64),
        rate_q3=rate,
        payload=legacy_payload,
        scales=layer.scales,
        lut_kind=2,
        fine_delta=legacy_delta,
        backend="torch",
    )
    x = torch.randn(32, 64, generator=generator)
    reference = x @ source.weight.detach().T
    canonical_error = (layer(x) - reference).norm() / reference.norm()
    legacy_error = (legacy(x) - reference).norm() / reference.norm()
    assert canonical_error < legacy_error

    path = tmp_path / "canonical.safetensors"
    layer.save(dst=path, key="projection.weight")
    reloaded = FTQLinear.load(src=path, key="projection.weight", backend="torch")
    assert reloaded._fine_delta == pytest.approx(canonical)
    torch.testing.assert_close(reloaded(x), layer(x), rtol=0, atol=0)


def test_ftq_model_linear_uses_canonical_and_legacy_fine_steps():
    generator = torch.Generator().manual_seed(3)
    source = nn.Linear(64, 64, bias=False)
    with torch.no_grad():
        source.weight.copy_(torch.randn(source.weight.shape, generator=generator))

    canonical = FTQModelLinear(8, 64, 64, bias=False, register_buffers=False)
    legacy = FTQModelLinear(8, 64, 64, bias=False, register_buffers=False, fine_delta_mode="legacy")
    with pytest.raises(ValueError, match="fine_delta_mode"):
        FTQModelLinear(8, 64, 64, bias=False, register_buffers=False, fine_delta_mode="unknown")
    assert canonical._fine_delta == pytest.approx(_canonical_fine_delta(*_rate_layout(64)))
    assert legacy._fine_delta == pytest.approx(1 / 64)

    canonical.pack_original(source)
    legacy.pack_original(source)
    reference = source.weight.detach()
    canonical_error = (canonical.effective_weight() - reference).square().mean()
    legacy_error = (legacy.effective_weight() - reference).square().mean()
    assert canonical_error < legacy_error


def test_ftq_config_roundtrip_and_legacy_fine_delta_mode(tmp_path):
    from gptqmodel.quantization.config import FTQConfig, QuantizeConfig

    config = FTQConfig(bits=4)
    assert config.fine_delta_mode == "canonical"
    with pytest.raises(ValueError, match="fine_delta_mode"):
        FTQConfig(bits=4, fine_delta_mode="unknown")
    config.save(tmp_path)
    reloaded = QuantizeConfig.load(tmp_path)
    assert isinstance(reloaded, FTQConfig)
    assert reloaded.fine_delta_mode == "canonical"

    payload_path = tmp_path / "quantize_config.json"
    payload = json.loads(payload_path.read_text())
    del payload["fine_delta_mode"]
    payload_path.write_text(json.dumps(payload))
    legacy = QuantizeConfig.load(tmp_path)
    assert isinstance(legacy, FTQConfig)
    assert legacy.fine_delta_mode == "legacy"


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
    linear.save(dst=path, key="projection.weight")
    reloaded = FTQLinear.load(src=path, key="projection.weight", device=device)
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


def _variable_rate_layer(rates, *, device="cpu"):
    records = []
    offset = 0
    for rate in rates:
        records.append(list(struct.pack("<QfH2x", offset, 0.0, rate)))
        offset += 4 * rate
    payload = torch.arange(offset).to(torch.uint8).to(device)
    return FTQLinear(
        shape=(32, 16),
        rate_q3=32,
        payload=payload,
        scales=torch.ones(32, dtype=torch.float32, device=device),
        lut_kind=2,
        fine_delta=0.0,
        flags=4,
        row_meta=torch.tensor(records, dtype=torch.uint8, device=device),
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
@pytest.mark.parametrize("assign", [False, True])
def test_ftq_variable_rate_load_state_dict_refreshes_bands(tmp_path, device, assign):
    source = _variable_rate_layer([24, 40], device=device)
    target = _variable_rate_layer([40, 24], device=device)
    x = torch.eye(16, dtype=torch.float32, device=device)
    assert not torch.equal(source(x), _variable_rate_layer([40, 24], device=device)(x))

    result = target.load_state_dict(source.state_dict(), assign=assign)
    assert not result.missing_keys
    assert not result.unexpected_keys
    torch.testing.assert_close(target(x), source(x), rtol=0, atol=0)
    torch.testing.assert_close(target.dequantize_weight(), source.dequantize_weight(), rtol=0, atol=0)

    path = tmp_path / "variable-rate.safetensors"
    target.save(dst=path, key="projection.weight")
    reloaded = FTQLinear.load(src=path, key="projection.weight", device=device)
    torch.testing.assert_close(reloaded(x), source(x), rtol=0, atol=0)


@pytest.mark.parametrize("assign", [False, True])
def test_ftq_variable_rate_load_rejects_invalid_row_meta(assign):
    source = _variable_rate_layer([24, 40])
    target = _variable_rate_layer([40, 24])
    x = torch.eye(16, dtype=torch.float32)
    expected = _variable_rate_layer([40, 24])(x)
    state = source.state_dict()
    state["row_meta"] = state["row_meta"].clone()
    state["row_meta"][1, 0] ^= 1
    with pytest.raises(RuntimeError, match="row_meta"):
        target.load_state_dict(state, assign=assign)
    torch.testing.assert_close(target(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("assign", [False, True])
def test_ftq_variable_rate_load_rejects_payload_size_mismatch(assign):
    source = _variable_rate_layer([24, 40])
    target = _variable_rate_layer([24, 40])
    state = source.state_dict()
    state["payload"] = torch.cat([state["payload"], torch.zeros(1, dtype=torch.uint8)])
    with pytest.raises(RuntimeError, match="payload"):
        target.load_state_dict(state, assign=assign)


@pytest.mark.parametrize("assign", [False, True])
def test_ftq_variable_rate_load_rejects_different_payload_shape_without_mutation(assign):
    target = _variable_rate_layer([40, 24])
    original = _variable_rate_layer([40, 24])
    incompatible = _variable_rate_layer([8, 24])
    compatible = _variable_rate_layer([24, 40])
    state = incompatible.state_dict()
    state["_scales_wire"] = torch.full((32,), 2.0).view(torch.int32)
    with pytest.raises(RuntimeError, match="size mismatch for payload"):
        target.load_state_dict(state, assign=assign)
    torch.testing.assert_close(target.state_dict(), original.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(target.dequantize_weight(), original.dequantize_weight(), rtol=0, atol=0)

    target.load_state_dict(compatible.state_dict(), assign=assign)
    x = torch.eye(16, dtype=torch.float32)
    torch.testing.assert_close(target(x), compatible(x), rtol=0, atol=0)


@pytest.mark.parametrize("assign", [False, True])
def test_ftq_variable_rate_load_rejects_weight_replacement_after_forward(assign):
    target = _variable_rate_layer([40, 24])
    source = _variable_rate_layer([24, 40])
    x = torch.eye(16, dtype=torch.float32)
    expected = target(x)
    with pytest.raises(RuntimeError, match="after the module's first forward"):
        target.load_state_dict(source.state_dict(), assign=assign)
    torch.testing.assert_close(target(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize(
    ("scale_dtype", "error"),
    [
        pytest.param(torch.int32, "FTQ scales must be finite and nonnegative", id="nan"),
        pytest.param(torch.int64, "dtype torch.int32", id="wrong-dtype"),
    ],
)
def test_ftq_model_linear_load_rejects_invalid_scales(assign, scale_dtype, error):
    source = FTQModelLinear(4, 65, 35, bias=False, register_buffers=False)
    source.pack_original(nn.Linear(65, 35, bias=False))
    state = source.state_dict()
    invalid_scales = state["ftq_scales"].clone()
    invalid_scales.view(torch.float32)[0] = float("nan")
    invalid_state = {**state, "ftq_scales": invalid_scales.to(scale_dtype)}

    target = FTQModelLinear(4, 65, 35, bias=False, register_buffers=True)
    before = {name: tensor.clone() for name, tensor in target.state_dict().items()}
    with pytest.raises(RuntimeError) as exc:
        target.load_state_dict(invalid_state, assign=assign)
    assert "ftq_scales" in str(exc.value)
    assert error in str(exc.value)
    for name, tensor in target.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)

    target.load_state_dict(state, assign=assign)
    torch.testing.assert_close(target.ftq_scales, source.ftq_scales, rtol=0, atol=0)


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
@pytest.mark.parametrize("bits", [2.0, 2.5, 3.0])
def test_ftq_from_linear_preserves_tiny_nonzero_rows(device, bits, monkeypatch, tmp_path):
    from gptqmodel.nn_modules.qlinear import ftq as linear_ftq

    # Put the positive and negative rows in separate scale chunks.
    monkeypatch.setattr(linear_ftq, "_ENCODE_CHUNK_BYTES", 2 * 16 * 12)
    tiny = torch.tensor(2.0**-149, dtype=torch.float32, device=device)
    source = nn.Linear(16, 4, bias=False, device=device, dtype=torch.float32)
    with torch.no_grad():
        source.weight.zero_()
        source.weight[1, 0] = tiny
        source.weight[2, 0] = -tiny
        source.weight[3].fill_(1.0)

    layer = FTQLinear.from_linear(source, bits=bits, backend="torch")

    assert layer.scales[0] == 0
    torch.testing.assert_close(layer.scales[1:3], tiny.expand(2), rtol=0, atol=0)
    assert layer.scales[3] > 0.1
    assert torch.equal(layer.scales[4:], torch.zeros_like(layer.scales[4:]))

    path = tmp_path / "tiny-rows.safetensors"
    layer.save(dst=path, key="projection.weight")
    reloaded = FTQLinear.load(src=path, key="projection.weight", device=device, backend="torch")
    assert torch.equal(reloaded.scales.view(torch.int32), layer.scales.view(torch.int32))
    decoded = reloaded.dequantize_weight()
    assert torch.equal(decoded[0], torch.zeros_like(decoded[0]))
    assert decoded[1, 0] == tiny
    assert decoded[2, 0] == -tiny
    assert torch.equal(decoded[1, 1:], torch.zeros_like(decoded[1, 1:]))
    assert torch.equal(decoded[2, 1:], torch.zeros_like(decoded[2, 1:]))
    assert (decoded[3] > 0).all()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bits", [3, 4, 5, 8])
def test_ftq_from_linear_rejects_or_decodes_finite_extreme_weight(device, dtype, bits):
    source = nn.Linear(16, 16, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        source.weight.fill_(3.38e38)
    identity = torch.eye(16, device=device)

    try:
        layer = FTQLinear.from_linear(source, bits=bits, backend="torch")
    except ValueError as error:
        assert "FP32" in str(error)
    else:
        weight = layer.dequantize_weight()
        assert torch.isfinite(weight).all()
        assert torch.isfinite(layer(identity)).all()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_ftq_from_linear_accepts_representable_extreme_weight(device):
    source = nn.Linear(16, 16, bias=False, device=device)
    with torch.no_grad():
        source.weight.fill_(2e38)
    layer = FTQLinear.from_linear(source, bits=4, backend="torch")
    weight = layer.dequantize_weight()
    assert torch.isfinite(weight).all()
    assert torch.isfinite(layer(torch.eye(16, device=device))).all()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
@pytest.mark.parametrize("overflow", [False, True], ids=["representable", "overflow"])
def test_ftq_fine_reconstruction_uses_fp32_with_float64_default(device, overflow):
    source = nn.Linear(16, 16, bias=False, device=device, dtype=torch.float32)
    with torch.no_grad():
        source.weight.fill_(3.38e38 if overflow else 2e38)
    identity = torch.eye(16, device=device, dtype=torch.float32)
    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        if overflow:
            with pytest.raises(ValueError, match="reconstructed weights exceed FP32 range"):
                FTQLinear.from_linear(source, bits=4, backend="torch")
        else:
            layer = FTQLinear.from_linear(source, bits=4, backend="torch")
            weight = layer.dequantize_weight()
            assert weight.dtype == torch.float32
            assert torch.isfinite(weight).all()
            torch.testing.assert_close(layer(identity), weight.T, rtol=0, atol=0)
    finally:
        torch.set_default_dtype(default_dtype)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_ftq_from_linear_checks_extreme_row_in_later_chunk(device):
    source = nn.Linear(16, 129, bias=False, device=device)
    with torch.no_grad():
        source.weight.fill_(1.0)
        source.weight[-1].fill_(3.38e38)
    with pytest.raises(ValueError, match="FP32"):
        FTQLinear.from_linear(source, bits=4, backend="torch")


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
    assert delta == 0.95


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_ftq_beam_batch_avoids_host_sized_nonzero():
    lut = _builtin_lut(0, torch.device("cuda"))
    emissions = _emission_table(lut)
    targets = torch.randn(1024, 128, 2, device="cuda")
    _search_closed_path(targets, 16, 0, lut, emissions=emissions)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        _search_closed_path(targets, 16, 0, lut, emissions=emissions)

    nonzero = [event.key for event in profile.key_averages() if "nonzero" in event.key]
    assert not nonzero


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_ftq_from_linear_peak_allocation_is_bounded():
    device = torch.device("cuda")
    torch.manual_seed(10515)
    source = nn.Linear(2048, 2048, device=device, dtype=torch.float16, bias=False)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    layer = FTQLinear.from_linear(source, bits=4.0, backend="torch")
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    assert layer.scales.shape == (2048,)
    assert layer.payload.numel() == (2048 // 16) ** 2 * 4 * 32
    assert peak < 64 * 1024 * 1024, f"FTQ encoding allocated {peak} incremental bytes"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
@pytest.mark.parametrize(("rows", "cols"), [(2048, 2048), (33, 131073)])
def test_ftq_pre_tile_peak_allocation_is_bounded(monkeypatch, rows, cols):
    from gptqmodel.nn_modules.qlinear import ftq as linear_ftq

    monkeypatch.setattr(
        linear_ftq,
        "_encode_tiles",
        lambda tiles, rate, delta, lut, **kwargs: torch.zeros(
            (tiles.shape[0], 4 * rate), dtype=torch.uint8, device=tiles.device
        ),
    )
    device = torch.device("cuda")
    torch.manual_seed(10515)
    source = nn.Linear(cols, rows, device=device, dtype=torch.float16, bias=False)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    layer = FTQLinear.from_linear(source, bits=4.0, backend="torch")
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    assert layer.scales.shape == ((rows + 15) // 16 * 16,)
    output_bytes = layer.payload.nbytes + layer.scales.nbytes
    assert peak - output_bytes < 16 * 1024 * 1024, f"FTQ pre-tile encoding allocated {peak} incremental bytes"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_ftq_encode_scales_match_fp64_reference(monkeypatch, device):
    from gptqmodel.nn_modules.qlinear import ftq as linear_ftq
    from gptqmodel.quantization.ftq import _builtin_lut

    generator = torch.Generator().manual_seed(10515)
    weight = torch.randn((300, 4096), generator=generator).to(device)
    weight[::37] *= 1e30
    monkeypatch.setattr(
        linear_ftq,
        "_encode_tiles",
        lambda tiles, rate, delta, lut, **kwargs: torch.zeros(
            (tiles.shape[0], 4 * rate), dtype=torch.uint8, device=tiles.device
        ),
    )
    payload, scales, kind, delta = linear_ftq._encode_weight(weight, 8, "torch")

    lut = _builtin_lut(kind, weight.device)
    lut_values = lut.double() / 64 if lut.dtype == torch.int8 else lut.double()
    expected = (weight.double().square().mean(dim=1).sqrt() / lut_values.square().mean().sqrt()).float()
    expected = F.pad(expected, (0, -weight.shape[0] % 16))
    assert torch.equal(scales, expected)
    assert payload.numel() == 19 * 256 * 4 * 8


@pytest.mark.parametrize("bad_row", [0, 299])
def test_ftq_encode_rejects_nonfinite_weights_in_any_chunk(monkeypatch, bad_row):
    from gptqmodel.nn_modules.qlinear import ftq as linear_ftq

    weight = torch.zeros((300, 4096))
    weight[bad_row, -1] = float("nan")
    monkeypatch.setattr(
        linear_ftq,
        "_encode_tiles",
        lambda tiles, rate, delta, lut, **kwargs: torch.zeros(
            (tiles.shape[0], 4 * rate), dtype=torch.uint8, device=tiles.device
        ),
    )
    with pytest.raises(ValueError, match="finite weights representable in FP32"):
        linear_ftq._encode_weight(weight, 8, "torch")


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("rate", [8, 24])
@pytest.mark.parametrize("tile_budget", [3, 11])
def test_ftq_encode_matches_dense_tile_reference(monkeypatch, dtype, rate, tile_budget):
    from gptqmodel.nn_modules.qlinear import ftq as linear_ftq
    from gptqmodel.quantization.ftq import _builtin_lut, _encode_tiles, _rate_layout

    generator = torch.Generator().manual_seed(10515)
    weight = torch.randn((69, 37), generator=generator).to(dtype).T
    weight[0].zero_()
    batch_size = 7
    monkeypatch.setattr(linear_ftq, "_ENCODE_CHUNK_BYTES", tile_budget * 16**3)
    monkeypatch.setattr(linear_ftq, "_ENCODE_BATCH", batch_size)
    payload, scales, kind, delta = linear_ftq._encode_weight(weight, rate, "torch")

    fine_bits = _rate_layout(rate)[1]
    expected_kind = 2 if fine_bits else 0
    expected_delta = _canonical_fine_delta(*_rate_layout(rate))
    fp32 = weight.float()
    lut = _builtin_lut(expected_kind, weight.device)
    lut_values = lut.double() / 64 if lut.dtype == torch.int8 else lut.double()
    expected_scales = (fp32.double().square().mean(dim=1).sqrt() / lut_values.square().mean().sqrt()).float()
    normalizer = torch.where(expected_scales == 0, 1, expected_scales)
    dense = F.pad(fp32 / normalizer[:, None], (0, -weight.shape[1] % 16, 0, -weight.shape[0] % 16))
    tiles = dense.reshape(dense.shape[0] // 16, 16, dense.shape[1] // 16, 16).transpose(1, 2).reshape(-1, 16, 16)
    expected_payload = torch.cat(
        [_encode_tiles(batch, rate, expected_delta, lut) for batch in tiles.split(batch_size)]
    ).flatten()

    assert kind == expected_kind
    assert delta == expected_delta
    assert torch.equal(scales, F.pad(expected_scales, (0, -weight.shape[0] % 16)))
    assert torch.equal(payload, expected_payload)


def _portable_ftq_layer(out_features, in_features, *, flags=0, device="cpu", bias=False):
    generator = torch.Generator().manual_seed(10502)
    row_align = 128 if flags & _ROT_OUT else 16
    col_align = 128 if flags & _ROT_IN else 16
    padded_rows = (out_features + row_align - 1) // row_align * row_align
    padded_cols = (in_features + col_align - 1) // col_align * col_align
    tile_rows = padded_rows // 16
    tile_cols = padded_cols // 16
    payload = torch.randint(0, 256, (tile_rows * tile_cols * 64,), generator=generator).to(torch.uint8)
    scales = torch.linspace(0.5, 1.5, padded_rows, dtype=torch.float32)
    signs_in = (
        torch.randint(0, 256, (padded_cols // 8,), generator=generator).to(torch.uint8)
        if flags & _ROT_IN
        else None
    )
    signs_out = (
        torch.randint(0, 256, (padded_rows // 8,), generator=generator).to(torch.uint8)
        if flags & _ROT_OUT
        else None
    )
    bias_tensor = (
        (torch.randn(out_features, generator=generator) * 0.1).to(torch.float32) if bias else None
    )
    return FTQLinear(
        shape=(out_features, in_features),
        rate_q3=16,
        payload=payload.to(device),
        scales=scales.to(device),
        lut_kind=0,
        fine_delta=0,
        flags=flags,
        signs_in=None if signs_in is None else signs_in.to(device),
        signs_out=None if signs_out is None else signs_out.to(device),
        bias=None if bias_tensor is None else bias_tensor.to(device),
        backend="torch",
    )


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
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize(
    ("out_features", "flags"),
    [
        (1, 0),
        (17, 0),
        (16, 0),
        (17, _ROT_OUT),
        (128, _ROT_OUT),
        (17, _ROT_IN | _ROT_OUT),
        (129, 0),
        (129, _ROT_OUT),
    ],
)
@pytest.mark.parametrize("batch_shape", [(), (1, 1), (5,)], ids=["vector", "single-token", "batch"])
def test_ftq_forward_owns_logical_output_storage(device, dtype, bias, out_features, flags, batch_shape):
    layer = _portable_ftq_layer(out_features, 64, flags=flags, device=device, bias=bias)
    generator = torch.Generator().manual_seed(10502)
    x = torch.randn((*batch_shape, 64), generator=generator).to(device=device, dtype=dtype)

    weight = layer.dequantize_weight().double()
    expected_bias = None if layer.bias is None else layer.bias.double()
    expected = F.linear(x.double(), weight, expected_bias).to(dtype)

    y = layer(x)
    torch.testing.assert_close(y, expected, rtol=2e-3, atol=2e-3)
    assert y.shape == (*batch_shape, out_features)
    assert y.dtype == dtype
    storage_bytes = y.untyped_storage().nbytes()
    assert storage_bytes == y.nbytes


def test_ftq_forward_peak_does_not_hold_padded_columns():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    if torch.version.hip is not None:
        pytest.skip("HIP matmul workspace dominates absolute peak allocation")
    device = "cuda"
    out_features = 8192
    layer = _portable_ftq_layer(out_features, 128, device=device)
    x = torch.ones(4096, 128, dtype=torch.float32, device=device)

    layer(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    y = layer(x)
    peak = torch.cuda.max_memory_allocated() - baseline

    assert y.shape == (4096, out_features)
    assert y.untyped_storage().nbytes() == y.numel() * y.element_size()
    assert peak < y.nbytes * 3 // 2


def _setup_ftq_portable_matmul(rows, in_features, out_features, device):
    # The portable forward projects one decoded row band at a time in FP32.
    chunk_rows = min(16 * _BANDS_PER_CHUNK, out_features)
    activation = torch.zeros((rows, in_features), dtype=torch.float32, device=device)
    weight = torch.zeros((chunk_rows, in_features), dtype=torch.float32, device=device)
    out = torch.empty((rows, chunk_rows), dtype=torch.float32, device=device)

    def run():
        torch.mm(activation, weight.T, out=out)

    return run


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_ftq_rotated_forward_peak_does_not_hold_fp32_output_or_rotation_copies():
    device = "cuda"
    out_features, in_features, rows = 4096, 4096, 2048
    layer = _portable_ftq_layer(out_features, in_features, flags=_ROT_IN, device=device, bias=True)
    x = torch.ones(rows, in_features, dtype=torch.float16, device=device)

    def validate(y):
        assert y.shape == (rows, out_features)
        assert y.dtype == torch.float16
        assert y.untyped_storage().nbytes() == y.nbytes

    report = measure_peak_memory(
        lambda: layer(x),
        validate=validate,
        baseline_setup=lambda: _setup_ftq_portable_matmul(rows, in_features, out_features, device),
        device=device,
    )
    allowance = 44 * MIB if torch.version.hip is not None else 68 * MIB
    report.assert_within(allowance, label="FTQ rotated forward")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_ftq_grouped_portable_peak_does_not_hold_concatenated_fp32_results():
    device = "cuda"
    out_features, in_features, rows = 4096, 128, 2048
    experts = [
        _portable_ftq_layer(out_features, in_features, device=device, bias=True)
        for _ in range(2)
    ]
    grouped = FTQGroupedLinear(experts, backend="torch")
    counts = (rows // 2, rows // 2)
    x = torch.ones(rows, in_features, dtype=torch.float16, device=device)

    def validate(y):
        assert y.shape == (rows, out_features)
        assert y.dtype == torch.float16
        assert y.untyped_storage().nbytes() == y.nbytes

    report = measure_peak_memory(
        lambda: grouped(x, counts),
        validate=validate,
        baseline_setup=lambda: _setup_ftq_portable_matmul(
            counts[0], in_features, out_features, device
        ),
        device=device,
    )
    report.assert_within(8 * MIB, label="FTQ grouped forward")


@pytest.mark.parametrize("bad_value", [1.0 + 2.0**-30, 1e300, 1e-300])
def test_ftq_pack_original_rejects_inexact_fp64_bias(bad_value):
    torch.manual_seed(10532)
    linear = nn.Linear(32, 4, bias=True)
    linear.bias = nn.Parameter(torch.full((4,), bad_value, dtype=torch.float64), requires_grad=False)

    module = FTQModelLinear(4, 32, 4, bias=True, register_buffers=True)
    before_payload = module.ftq_payload.clone()
    before_bias = module.bias.clone()

    with pytest.raises(ValueError, match="cannot be stored exactly as float32"):
        module.pack_original(linear)

    assert torch.equal(module.ftq_payload, before_payload)
    assert torch.equal(module.bias, before_bias)


@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_ftq_pack_original_accepts_exact_bias(bias_dtype):
    torch.manual_seed(10532)
    linear = nn.Linear(32, 4, bias=True)
    exact = torch.tensor([1.5, -0.25, 0.0, 2.0], dtype=bias_dtype)
    linear.bias = nn.Parameter(exact, requires_grad=False)

    module = FTQModelLinear(4, 32, 4, bias=True, register_buffers=False)
    module.pack_original(linear)

    assert module.bias.dtype == torch.float32
    assert torch.equal(module.bias.to(torch.float64), exact.to(torch.float64))


def test_ftq_checks_cuda_ordinal_before_importing_triton(monkeypatch):
    import builtins

    from gptqmodel.nn_modules.qlinear import ftq

    original = builtins.__import__
    attempts = []

    def without_gb10(name, globals=None, locals=None, fromlist=(), level=0):
        if "ftq_gb10" in (fromlist or ()):
            attempts.append(name)
            raise ImportError("Triton unavailable")
        return original(name, globals, locals, fromlist, level)

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, device.index))
    monkeypatch.setattr(builtins, "__import__", without_gb10)
    ftq._is_gb10.cache_clear()
    try:
        assert ftq._native_backend(torch.device("cuda:0"), "auto") is None
        with pytest.raises(ValueError, match="GB10"):
            ftq._native_backend(torch.device("cuda:0"), "gb10")
        assert not attempts
        assert ftq._native_backend(torch.device("cuda:1"), "auto") is None
        assert len(attempts) == 1
    finally:
        ftq._is_gb10.cache_clear()


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_ftq_forward_keeps_extreme_finite_activation_finite(device, dtype):
    layer = _portable_ftq_layer(16, 128, flags=_ROT_IN | _ROT_OUT, device=device)
    # All-positive rotation signs make the constant row sign-aligned.
    layer.signs_in.zero_()
    layer.signs_out.zero_()
    # Both the input and the rotated pre-output peak exceed the unnormalized
    # butterfly range while the final inverse-rotated activation stays finite.
    layer.scales.fill_(0.05)
    x = torch.full((8, 128), 2.0**123, dtype=dtype, device=device)

    weight = layer.dequantize_weight().to(device=device, dtype=torch.float64)
    expected = x.double() @ weight.t()
    assert torch.isfinite(expected).all()

    with torch.inference_mode():
        actual = layer(x)
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    rel = ((actual.double() - expected).norm() / expected.norm()).item()
    assert rel < (1e-4 if dtype == torch.float32 else 2e-2), rel


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_ftq_export_streams_decoded_rows(device):
    layer = _portable_ftq_layer(4096, 1024, device=device)
    expected = torch.cat(tuple(layer._stored_rows()))
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    actual = layer.dequantize_weight()
    if device == "cuda":
        # The result occupies 16 MiB. Retaining all chunks for cat needs 32 MiB.
        assert torch.cuda.max_memory_allocated() - baseline < 28 * MIB
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_ftq_closed_path_compact_history():
    lut = _builtin_lut(0, torch.device("cuda"))
    emissions = _emission_table(lut)
    targets = torch.zeros(1024, 128, 2, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    symbols = _search_closed_path(targets, 8, 0, lut, emissions=emissions)
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak < 24 * MIB, f"Beam search allocated {peak} incremental bytes"
    assert symbols.dtype == torch.int64
    assert torch.equal(symbols, symbols[:1].expand_as(symbols))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_ftq_fine_beam_scratch():
    lut = _builtin_lut(0, torch.device("cuda"))
    emissions = _emission_table(lut)
    targets = torch.zeros(1024, 128, 2, device="cuda")
    delta = _canonical_fine_delta(*_rate_layout(31))
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    symbols = _search_closed_path(targets, 31, delta, lut, emissions=emissions)
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak < 34 * MIB, f"Fine beam search allocated {peak} incremental bytes"
    assert torch.equal(symbols, symbols[:1].expand_as(symbols))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_ftq_fine_residual_scratch():
    lut = _builtin_lut(2, torch.device("cuda"))
    emissions = _emission_table(lut)
    # Avoid the extra ranking scratch for tied candidates on all-zero tiles.
    generator = torch.Generator(device="cuda").manual_seed(44)
    targets = torch.randn(1024, 128, 2, device="cuda", generator=generator)
    delta = _canonical_fine_delta(*_rate_layout(31))
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    symbols = _search_closed_path(targets, 31, delta, lut, emissions=emissions)
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak < 27 * MIB, f"Fine beam search allocated {peak} incremental bytes"
    expected = _search_closed_path(targets[:1], 31, delta, lut, emissions=emissions)
    assert torch.equal(symbols[:1], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_ftq_wide_beam_candidate_storage():
    lut = _builtin_lut(0, torch.device("cuda"))
    emissions = _emission_table(lut)
    targets = torch.zeros(1024, 128, 2, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    symbols = _search_closed_path(targets, 23, 0, lut, emissions=emissions)
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak < 27 * MIB, f"Six-bit candidate steps allocated {peak} incremental bytes"
    assert symbols.dtype == torch.int64
    assert torch.equal(symbols, symbols[:1].expand_as(symbols))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")),
    ],
)
def test_ftq_underflowing_fine_step_preserves_exact_emission(device):
    lut = _builtin_lut(2, torch.device(device))
    emissions = _emission_table(lut)
    targets = emissions[0].repeat(128).view(1, 128, 2)
    symbols = _search_closed_path(targets, 31, 1e-46, lut, emissions=emissions)
    assert torch.equal(symbols, torch.zeros_like(symbols))


@pytest.mark.parametrize("rate", [23, 31])
def test_ftq_beam_scoring_preserves_shared_inputs(rate):
    lut = _builtin_lut(2, torch.device("cpu"))
    emissions = _emission_table(lut)
    targets = torch.linspace(-2, 2, 256).reshape(1, 128, 2).expand(3, -1, -1)
    original_targets = targets.clone()
    original_emissions = emissions.clone()
    delta = _canonical_fine_delta(*_rate_layout(rate))
    _search_closed_path(targets, rate, delta, lut, emissions=emissions)
    assert torch.equal(targets, original_targets)
    assert torch.equal(emissions, original_emissions)
