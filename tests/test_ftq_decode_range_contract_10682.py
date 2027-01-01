# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Issue #10682: unified decode-range validation across FTQ encode, restore, and post_init."""

from __future__ import annotations

import struct

import pytest
import torch
from datashoal import SafeTensors
from torch import nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.nn_modules.qlinear import ftq as ftq_mod
from gptqmodel.nn_modules.qlinear.ftq import FTQLinear, FTQModelLinear
from gptqmodel.utils.model import _post_init_offloaded
from gptqmodel.weight_loader import AlignDevicesHook, safe_open
from tests.test_qlinear_decode_finite_validation_10630 import (
    _FP32_MAX,
    _clone_state,
    _ftq_fixed_overflow,
    _ftq_variable_overflow,
    _variable_ftq_layer,
)


def _assert_state_equal(module: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    for name, expected in snapshot.items():
        actual = module.state_dict()[name]
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def _fixed_ftq_layer(*, bias: torch.Tensor | None = None, scales: torch.Tensor | None = None) -> FTQLinear:
    return FTQLinear(
        shape=(16, 16),
        rate_q3=40,
        payload=torch.zeros(160, dtype=torch.uint8),
        scales=torch.ones(16, dtype=torch.float32) if scales is None else scales,
        lut_kind=2,
        fine_delta=0.0,
        bias=bias,
    )


def _overwrite_safetensors_tensor(path, key: str, value: torch.Tensor) -> None:
    with safe_open(path, device="cpu") as reader:
        metadata = dict(reader.metadata() or {})
        tensors = {k: reader.get_tensor(k) for k in reader.keys()}
    tensors[key] = value.cpu().contiguous()
    SafeTensors.save(path, tensors, metadata=metadata, durable=True)


def test_ftq_init_and_from_linear_enforce_shared_validator():
    # Overflowing fixed init rejected (nonzero codes required); valid neighbor decodes finite.
    with pytest.raises(ValueError, match="FP32"):
        FTQLinear(
            shape=(16, 16),
            rate_q3=40,
            payload=torch.full((160,), 0xFF, dtype=torch.uint8),
            scales=torch.full((16,), _FP32_MAX, dtype=torch.float32),
            lut_kind=2,
            fine_delta=0.0,
        )
    safe_fixed = FTQLinear(
        shape=(16, 16),
        rate_q3=40,
        payload=torch.ones(160, dtype=torch.uint8),
        scales=torch.ones(16, dtype=torch.float32),
        lut_kind=2,
        fine_delta=0.0,
    )
    assert torch.isfinite(safe_fixed.dequantize_weight()).all()

    # Overflowing variable init rejected; valid neighbor decodes finite.
    with pytest.raises(ValueError, match="FP32"):
        _variable_ftq_layer(scales=torch.full((32,), _FP32_MAX, dtype=torch.float32))
    safe_var = _variable_ftq_layer()
    assert torch.isfinite(safe_var.dequantize_weight()).all()

    # from_linear: valid succeeds and decodes finite; overflowing input rejected.
    linear = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(16, 16) * 0.1)
    encoded = FTQLinear.from_linear(linear, bits=4.0, backend="torch")
    assert torch.isfinite(encoded.dequantize_weight()).all()

    bad_linear = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        bad_linear.weight.fill_(float("inf"))
    with pytest.raises(ValueError, match="FP32"):
        FTQLinear.from_linear(bad_linear, bits=4.0, backend="torch")


@pytest.mark.parametrize("variable", [False, True], ids=["fixed", "variable"])
def test_ftq_load_validates_safe_and_overflow_payloads(tmp_path, variable):
    source = _variable_ftq_layer() if variable else _fixed_ftq_layer()
    path = tmp_path / f"ftq_{'var' if variable else 'fix'}.safetensors"
    source.save(dst=path, key="proj")

    loaded = FTQLinear.load(src=path, key="proj", backend="torch")
    assert torch.isfinite(loaded.dequantize_weight()).all()

    # Force a nonzero payload code so max-scale overflow trips reconstruction check.
    _overwrite_safetensors_tensor(path, "proj.ftq.payload", torch.full_like(source.payload, 0xFF))
    _overwrite_safetensors_tensor(path, "proj.ftq.scales", torch.full_like(source.scales, _FP32_MAX))
    with pytest.raises(ValueError, match="FP32"):
        FTQLinear.load(src=path, key="proj", backend="torch")


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_ftq_fixed_overflow, id="ftq-model-fixed"),
        pytest.param(_ftq_variable_overflow, id="ftq-variable"),
    ],
)
@pytest.mark.parametrize("assign", [False, True], ids=["copy", "assign"])
def test_ftq_load_routes_reject_before_mutating_existing_buffers(factory, assign):
    target, bad_state, match = factory()
    # Seed destination with nonzero codes so a partial scale-only load genuinely overflows.
    if "ftq_payload" in bad_state:
        target.ftq_payload.copy_(bad_state["ftq_payload"])
    before = _clone_state(target)
    before_bands = getattr(target, "_bands", None)

    with pytest.raises(RuntimeError, match=match):
        target.load_state_dict(bad_state, assign=assign)

    _assert_state_equal(target, before)
    assert getattr(target, "_bands", None) == before_bands

    # Partial load replacing only the scale wire buffer must also preserve state.
    scale_key = "_scales_wire" if "_scales_wire" in bad_state else "ftq_scales"
    with pytest.raises(RuntimeError, match=match):
        target.load_state_dict({scale_key: bad_state[scale_key]}, strict=False, assign=assign)

    _assert_state_equal(target, before)
    assert getattr(target, "_bands", None) == before_bands


def test_ftq_fixed_load_state_dict_preserves_buffers_and_accepts_neighbor():
    target = _fixed_ftq_layer(bias=torch.zeros(16, dtype=torch.float32))
    before = _clone_state(target)

    bad_state = _clone_state(target)
    bad_state["payload"].fill_(0xFF)
    bad_state["_scales_wire"].view(torch.float32).fill_(_FP32_MAX)

    with pytest.raises(RuntimeError, match="FP32"):
        target.load_state_dict(bad_state)
    _assert_state_equal(target, before)

    good_state = _clone_state(target)
    good_state["payload"].fill_(0x01)
    good_state["_scales_wire"].view(torch.float32).fill_(0.5)
    target.load_state_dict(good_state)
    assert torch.isfinite(target.dequantize_weight()).all()


@pytest.mark.parametrize("variant", ["fixed", "variable", "model"])
def test_ftq_bias_fp32_value_rejected_on_fp16_copy_and_kept_on_assign(variant):
    if variant == "fixed":
        target = _fixed_ftq_layer(bias=torch.ones(16, dtype=torch.float16))
        expected_shape = (16,)
    elif variant == "variable":
        target = _variable_ftq_layer()
        target.register_buffer("bias", torch.ones(32, dtype=torch.float16))
        expected_shape = (32,)
    else:
        target = FTQModelLinear(4, 32, 4, bias=True, register_buffers=True)
        target.register_buffer("bias", torch.ones(4, dtype=torch.float16))
        expected_shape = (4,)

    before = _clone_state(target)
    state = _clone_state(target)
    state["bias"] = torch.full(expected_shape, 65536.0, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="bias"):
        target.load_state_dict(state, assign=False)
    _assert_state_equal(target, before)

    target.load_state_dict(state, assign=True)
    assert target.bias.dtype == torch.float32
    torch.testing.assert_close(target.bias, state["bias"], rtol=0, atol=0)


@pytest.mark.parametrize("variable", [False, True], ids=["fixed", "variable"])
def test_ftq_incoming_lut_validated_against_valid_builtin_destination(variable):
    target = _variable_ftq_layer() if variable else _fixed_ftq_layer()
    before = _clone_state(target)

    # Non-finite incoming codebook entry.
    nan_state = _clone_state(target)
    nan_state["_lut_wire"].view(torch.float16).fill_(float("nan"))
    with pytest.raises(RuntimeError, match="codebook"):
        target.load_state_dict(nan_state)
    _assert_state_equal(target, before)

    # Finite incoming codebook entry that overflows FP32 when combined with finite scales.
    overflow_state = _clone_state(target)
    overflow_state["payload"].fill_(0xFF)
    overflow_state["_lut_wire"].view(torch.float16).fill_(65504.0)
    overflow_state["_scales_wire"].view(torch.float32).fill_(1e37)
    with pytest.raises(RuntimeError, match="FP32"):
        target.load_state_dict(overflow_state)
    _assert_state_equal(target, before)


def test_ftq_model_pack_meta_and_offloaded_post_init(monkeypatch):
    # Pack original checks the shared validator before installing buffers.
    model = FTQModelLinear(4, 32, 4, bias=True, register_buffers=False)
    linear = nn.Linear(32, 4, bias=True)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(4, 32) * 0.1)
        linear.bias.copy_(torch.linspace(-1.0, 1.0, 4))
    model.pack_original(linear)
    model.post_init()
    assert torch.isfinite(model.dequantize_weight()).all()

    # Meta template accepts structural checks without unpacking or failing.
    meta_mod = FTQModelLinear(4, 32, 4, bias=False, register_buffers=True).to("meta")
    assert meta_mod.checkpoint_payload_is_meta() is True
    meta_mod.post_init()

    # Inside _post_init_offloaded materialization scope, overflowing payload is rejected.
    target, bad_state, match = _ftq_fixed_overflow()
    resident_buffers = {name: bad_state[name].clone() for name in ("ftq_payload", "ftq_scales", "ftq_signs_in")}
    meta_target = FTQModelLinear(4, 32, 4, bias=False, register_buffers=True).to("meta")
    events = []

    class _StubHook(AlignDevicesHook):
        def __init__(self):
            super().__init__(offload=True, place_submodules=False)

        def pre_forward(self, module, *args, **kwargs):
            events.append("pre_forward")
            for name, tensor in resident_buffers.items():
                module.register_buffer(name, tensor)
            return args, kwargs

        def post_forward(self, module, output):
            events.append("post_forward")
            for name in resident_buffers:
                module.register_buffer(name, torch.empty_like(resident_buffers[name], device="meta"))
            return output

    meta_target._placement_hook = _StubHook()
    monkeypatch.setattr(FTQModelLinear, "SUPPORTS", FTQModelLinear.SUPPORTS | {KERNEL_FEATURE.CPU_OFFLOAD})
    with pytest.raises(ValueError, match=match):
        _post_init_offloaded(meta_target)
    assert events == ["pre_forward", "post_forward"]
    assert meta_target.checkpoint_payload_is_meta() is True


def test_ftq_safe_path_skips_unpack_and_fallback_scratch_stays_bounded(monkeypatch):
    decode_calls: list[int] = []
    real_decode_tiles = ftq_mod._decode_tiles

    def spy_decode_tiles(tiles, *args, **kwargs):
        decode_calls.append(int(tiles.shape[0]))
        return real_decode_tiles(tiles, *args, **kwargs)

    monkeypatch.setattr(ftq_mod, "_decode_tiles", spy_decode_tiles)

    # Safe fixed, variable, and model paths must skip _decode_tiles completely.
    _fixed_ftq_layer()
    _variable_ftq_layer()
    linear = nn.Linear(32, 4, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(4, 32) * 0.1)
    model_mod = FTQModelLinear(4, 32, 4, bias=False, register_buffers=False)
    model_mod.pack_original(linear)
    model_mod.post_init()
    FTQLinear.from_linear(linear, bits=4.0, backend="torch")
    assert decode_calls == []

    # At-risk zero-code payloads validate finite and keep tile scratch bounded as rows grow.
    tile_cols = 32 // 16
    fixed_max_tiles = {}
    for rows in (128, 512):
        decode_calls.clear()
        payload = torch.zeros((rows // 16) * tile_cols * 4 * 40, dtype=torch.uint8)
        scales = torch.full((rows,), _FP32_MAX, dtype=torch.float32)
        FTQLinear(shape=(rows, 32), rate_q3=40, payload=payload, scales=scales, lut_kind=2, fine_delta=0.0)
        assert decode_calls
        assert max(decode_calls) <= ftq_mod._BANDS_PER_CHUNK * tile_cols
        fixed_max_tiles[rows] = max(decode_calls)
    assert fixed_max_tiles[128] == fixed_max_tiles[512]

    var_max_tiles = {}
    for rows in (128, 512):
        decode_calls.clear()
        records = []
        offset = 0
        for idx in range(rows // 16):
            rate = 24 if idx % 2 == 0 else 40
            records.append(list(struct.pack("<QfH2x", offset, 0.0, rate)))
            offset += tile_cols * 4 * rate
        payload = torch.zeros(offset, dtype=torch.uint8)
        scales = torch.full((rows,), _FP32_MAX, dtype=torch.float32)
        FTQLinear(
            shape=(rows, 32),
            rate_q3=32,
            payload=payload,
            scales=scales,
            lut_kind=2,
            fine_delta=0.0,
            flags=4,
            row_meta=torch.tensor(records, dtype=torch.uint8),
        )
        assert decode_calls
        assert max(decode_calls) <= tile_cols
        var_max_tiles[rows] = max(decode_calls)
    assert var_max_tiles[128] == var_max_tiles[512]
