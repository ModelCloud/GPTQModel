# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pre-write payload validation for TWLA and MACaQ packing (#11854)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.quantization.macaq import macaq_quantize_weight
from tests.test_twla import _make_kernel as _make_twla_kernel
from tests.test_twla import _synthetic_layer, pack_trits


def _snapshot(module: nn.Module) -> dict[str, tuple[torch.Size, torch.dtype, torch.Tensor | None]]:
    return {
        name: (
            (tensor.shape, tensor.dtype, tensor.detach().clone())
            if tensor is not None
            else (torch.Size(), torch.float32, None)
        )
        for name, tensor in module._buffers.items()
    }


def _assert_snapshot_unchanged(
    module: nn.Module,
    before: dict[str, tuple[torch.Size, torch.dtype, torch.Tensor | None]],
) -> None:
    assert set(module._buffers.keys()) == set(before.keys())
    for name, (shape, dtype, value) in before.items():
        actual = module._buffers[name]
        if value is None:
            assert actual is None, name
            continue
        assert actual is not None, name
        assert actual.shape == shape, name
        assert actual.dtype == dtype, name
        assert torch.equal(actual, value), name


def _assert_modules_match(actual: nn.Module, expected: nn.Module) -> None:
    assert set(actual._buffers.keys()) == set(expected._buffers.keys())
    for name, ref in expected._buffers.items():
        val = actual._buffers[name]
        if ref is None:
            assert val is None, name
        else:
            assert val is not None, name
            assert val.dtype == ref.dtype, name
            assert val.shape == ref.shape, name
            assert torch.equal(val, ref), name


def _twla_payload(seed: int, *, in_features: int = 32, out_features: int = 4, group_size: int = 16):
    trits, scales, shifts, idx, linear, left, right = _synthetic_layer(
        in_features, out_features, group_size=group_size, seed=seed
    )
    return linear, {
        "qweight": pack_trits(trits),
        "scales": scales,
        "shifts": shifts,
        "g_idx": idx,
        "left": left,
        "right": right,
        "dim_l": left.shape[0],
        "dim_r": right.shape[0],
        "kotms_enabled": True,
        "act_bits": 4,
        "act_clip": 0.5,
    }


def _twla_meta(module: nn.Module) -> tuple[int, float, bool]:
    return (module._act_bits_int, module._act_clip_float, module._kotms_enabled)


def _macaq_source_and_result(
    *,
    seed: int,
    in_features: int = 32,
    out_features: int = 4,
    bias: bool = True,
    rotation: str = "hadamard",
    pre_mode: str = "balance",
):
    gen = torch.Generator().manual_seed(seed)
    linear = nn.Linear(in_features, out_features, bias=bias)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(out_features, in_features, generator=gen))
        if bias:
            linear.bias.copy_(torch.randn(out_features, generator=gen))
    hessian = torch.eye(in_features) + 0.05 * torch.ones((in_features, in_features)) / in_features
    result = macaq_quantize_weight(
        linear.weight.detach(),
        hessian,
        float(in_features),
        rotation=rotation,
        pre_mode=pre_mode,
        do_flip=False,
        exp_screen=False,
    )
    return linear, result


def _macaq_target(
    *,
    in_features: int = 32,
    out_features: int = 4,
    bias: bool = True,
    rotation: str = "hadamard",
    pre_mode: str = "balance",
    register_buffers: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> MacaqLinear:
    return MacaqLinear(
        bits=4,
        group_size=32,
        in_features=in_features,
        out_features=out_features,
        rotation=rotation,
        pre_mode=pre_mode,
        activation_precision="w4a16",
        dtype=dtype,
        bias=bias,
        register_buffers=register_buffers,
    )


def _twla_invalid_cases():
    cases = [
        ("right_truncated", "twla_r", lambda lin, p: (lin, {**p, "right": p["right"][:-1]})),
        ("left_truncated", "twla_l", lambda lin, p: (lin, {**p, "left": p["left"][:-1]})),
        ("right_singleton", "twla_r", lambda lin, p: (lin, {**p, "right": p["right"][:1]})),
        ("left_singleton", "twla_l", lambda lin, p: (lin, {**p, "left": p["left"][:1]})),
        ("scales_singleton", "scales", lambda lin, p: (lin, {**p, "scales": p["scales"][:1]})),
        ("shifts_singleton", "shifts", lambda lin, p: (lin, {**p, "shifts": p["shifts"][:1]})),
        ("bias_singleton", "bias", lambda lin, p: (
            type("Src", (), {"bias": lin.bias[:1]})(),
            p,
        )),
        ("qweight_dtype", "qweight", lambda lin, p: (lin, {**p, "qweight": p["qweight"].to(torch.int16)})),
        ("g_idx_dtype", "g_idx", lambda lin, p: (lin, {**p, "g_idx": p["g_idx"].to(torch.int64)})),
        ("scales_dtype", "scales", lambda lin, p: (lin, {**p, "scales": p["scales"].to(torch.int32)})),
        ("scales_fp16_overflow", "scales", lambda lin, p: (
            lin,
            {**p, "scales": torch.full_like(p["scales"], 1e5, dtype=torch.float32)},
        )),
        ("shifts_fp16_overflow", "shifts", lambda lin, p: (
            lin,
            {**p, "shifts": torch.full_like(p["shifts"], 1e5, dtype=torch.float32)},
        )),
        ("twla_r_non_orthogonal", "twla_r", lambda lin, p: (lin, {**p, "right": p["right"] * 2.0})),
        ("qweight_code_3", "qweight", lambda lin, p: (
            lin,
            {**p, "qweight": p["qweight"] | 0x3},
        )),
        ("scales_nonfinite", "scales", lambda lin, p: (
            lin,
            {**p, "scales": torch.full_like(p["scales"], float("nan"))},
        )),
        ("shifts_nonfinite", "shifts", lambda lin, p: (
            lin,
            {**p, "shifts": torch.full_like(p["shifts"], float("inf"))},
        )),
        ("bias_nonfinite", "bias", lambda lin, p: (
            type("Src", (), {"bias": torch.full_like(lin.bias, float("nan"))})(),
            p,
        )),
        ("act_bits_invalid", "act_bits", lambda lin, p: (lin, {**p, "act_bits": 3})),
        ("act_bits_bool", "act_bits", lambda lin, p: (lin, {**p, "act_bits": True})),
        ("act_clip_zero", "act_clip", lambda lin, p: (lin, {**p, "act_clip": 0.0})),
        ("act_clip_fp32_underflow", "act_clip", lambda lin, p: (lin, {**p, "act_clip": 1e-50})),
        ("act_clip_nan", "act_clip", lambda lin, p: (lin, {**p, "act_clip": float("nan")})),
        ("act_clip_bool", "act_clip", lambda lin, p: (lin, {**p, "act_clip": True})),
        ("dim_l_mismatch", "dim_l", lambda lin, p: (lin, {**p, "dim_l": p["dim_l"] + 1})),
        ("dim_r_bool", "dim_r", lambda lin, p: (lin, {**p, "dim_r": True})),
        ("left_only", "left", lambda lin, p: (lin, {**p, "right": None})),
        ("right_only", "right", lambda lin, p: (lin, {**p, "left": None})),
        ("meta_qweight", "qweight", lambda lin, p: (lin, {**p, "qweight": p["qweight"].to("meta")})),
    ]
    if hasattr(torch, "float8_e4m3fn"):
        cases.extend([
            ("scales_float8", "scales", lambda lin, p: (
                lin,
                {**p, "scales": p["scales"].to(torch.float8_e4m3fn)},
            )),
            ("twla_l_float8", "twla_l", lambda lin, p: (
                lin,
                {**p, "left": p["left"].to(torch.float8_e4m3fn)},
            )),
        ])
    return cases


@pytest.mark.parametrize("packed", [False, True], ids=["deferred", "packed"])
@pytest.mark.parametrize("case_name,field_name,corrupt", _twla_invalid_cases(), ids=[c[0] for c in _twla_invalid_cases()])
def test_twla_pack_rejects_invalid_payload_without_partial_writes(
    packed: bool, case_name: str, field_name: str, corrupt
) -> None:
    del case_name
    lin_a, payload_a = _twla_payload(22)
    lin_b, payload_b = _twla_payload(23)
    assert not torch.equal(payload_a["qweight"], payload_b["qweight"])

    target = _make_twla_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    if packed:
        target.pack(lin_a, **payload_a)

    before = _snapshot(target)
    before_meta = _twla_meta(target)
    bad_lin, bad_payload = corrupt(lin_b, payload_b)

    with pytest.raises(ValueError, match=field_name):
        target.pack(bad_lin, **bad_payload)

    _assert_snapshot_unchanged(target, before)
    assert _twla_meta(target) == before_meta

    target.pack(lin_b, **payload_b)
    control = _make_twla_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    control.pack(lin_b, **payload_b)
    _assert_modules_match(target, control)
    assert _twla_meta(target) == _twla_meta(control)
    x = torch.randn(3, 32, dtype=torch.float32, generator=torch.Generator().manual_seed(91))
    with torch.inference_mode():
        assert torch.equal(target(x), control(x))


def test_twla_pack_preserves_identity_defaults_and_supplied_rotations() -> None:
    lin, payload = _twla_payload(29)
    default_payload = {**payload, "left": None, "right": None}
    default_kernel = _make_twla_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    default_kernel.pack(lin, **default_payload)
    assert torch.equal(default_kernel.twla_l, torch.eye(default_kernel.dim_l))
    assert torch.equal(default_kernel.twla_r, torch.eye(default_kernel.dim_r))

    rotated_kernel = _make_twla_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    rotated_kernel.pack(lin, **payload)
    assert not torch.equal(rotated_kernel.twla_l, torch.eye(rotated_kernel.dim_l))
    assert torch.equal(rotated_kernel.twla_l, payload["left"])
    assert torch.equal(rotated_kernel.twla_r, payload["right"])


def test_twla_pack_identity_defaults_use_qweight_device_under_meta_default() -> None:
    lin, payload = _twla_payload(30)
    default_payload = {**payload, "left": None, "right": None}
    target = _make_twla_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    with torch.device("meta"):
        target.pack(lin, **default_payload)
    assert target.twla_l.device == payload["qweight"].device
    assert target.twla_r.device == payload["qweight"].device
    assert torch.equal(target.twla_l, torch.eye(target.dim_l))
    assert torch.equal(target.twla_r, torch.eye(target.dim_r))


@pytest.mark.parametrize("packed", [False, True], ids=["deferred", "packed"])
def test_twla_pack_rejects_bias_fp16_overflow_without_partial_writes(packed: bool) -> None:
    lin_a, payload_a = _twla_payload(33)
    lin_b, payload_b = _twla_payload(34)
    target = _make_twla_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float16)
    if packed:
        target.pack(lin_a, **payload_a)

    before = _snapshot(target)
    before_meta = _twla_meta(target)
    overflow_src = type("Src", (), {"bias": torch.full((4,), 1e5, dtype=torch.float32)})()

    with pytest.raises(ValueError, match="bias"):
        target.pack(overflow_src, **payload_b)

    _assert_snapshot_unchanged(target, before)
    assert _twla_meta(target) == before_meta


def test_twla_pack_rejects_act_clip_underflow_on_live_fp16_buffer() -> None:
    lin_a, payload_a = _twla_payload(35)
    lin_b, payload_b = _twla_payload(36)
    target = _make_twla_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    target.pack(lin_a, **payload_a)
    target.register_buffer("act_clip", torch.tensor(0.5, dtype=torch.float16))
    before = _snapshot(target)
    before_meta = _twla_meta(target)

    with pytest.raises(ValueError, match="act_clip"):
        target.pack(lin_b, **{**payload_b, "act_clip": 1e-9})

    _assert_snapshot_unchanged(target, before)
    assert _twla_meta(target) == before_meta


def test_twla_pack_rejects_repack_after_forward_without_mutation() -> None:
    lin_a, payload_a = _twla_payload(31)
    lin_b, payload_b = _twla_payload(37)
    target = _make_twla_kernel(in_features=32, out_features=4, group_size=16, dtype=torch.float32)
    target.pack(lin_a, **payload_a)
    x = torch.randn(2, 32, dtype=torch.float32, generator=torch.Generator().manual_seed(41))
    with torch.inference_mode():
        expected = target(x)
    before = _snapshot(target)
    before_meta = _twla_meta(target)

    with pytest.raises(RuntimeError, match="first forward"):
        target.pack(lin_b, **payload_b)

    _assert_snapshot_unchanged(target, before)
    assert _twla_meta(target) == before_meta
    with torch.inference_mode():
        assert torch.equal(target(x), expected)


def _macaq_invalid_cases():
    return [
        ("scales_empty", "W_scales", lambda bias, r: (bias, replace(r, W_scales=r.W_scales[:0]))),
        ("scales_singleton", "W_scales", lambda bias, r: (bias, replace(r, W_scales=r.W_scales[:1]))),
        ("packed_singleton", "W_packed", lambda bias, r: (bias, replace(r, W_packed=r.W_packed[:1]))),
        ("bh_singleton", "BH", lambda bias, r: (bias, replace(r, BH=r.BH[:1]))),
        ("pre_scale_singleton", "pre_scale", lambda bias, r: (bias, replace(r, pre_scale=r.pre_scale[:1]))),
        ("bias_singleton", "bias", lambda bias, r: (bias[:1], r)),
        ("packed_dtype", "W_packed", lambda bias, r: (bias, replace(r, W_packed=r.W_packed.to(torch.int16)))),
        ("scales_dtype_fp32", "W_scales", lambda bias, r: (bias, replace(r, W_scales=r.W_scales.to(torch.float32)))),
        ("scales_dtype_int32", "W_scales", lambda bias, r: (bias, replace(r, W_scales=r.W_scales.to(torch.int32)))),
        ("bh_dtype", "BH", lambda bias, r: (bias, replace(r, BH=r.BH.to(torch.int32)))),
        ("pre_scale_dtype", "pre_scale", lambda bias, r: (bias, replace(r, pre_scale=r.pre_scale.to(torch.int32)))),
        ("scales_reserved_nan", "W_scales", lambda bias, r: (
            bias,
            replace(r, W_scales=torch.full(r.W_scales.shape, 255, dtype=torch.uint8)),
        )),
        ("decoded_overflow", "non-finite", lambda bias, r: (
            bias,
            replace(
                r,
                W_packed=torch.full_like(r.W_packed, 0x77),
                W_scales=torch.full(r.W_scales.shape, 254, dtype=torch.uint8).view(r.W_scales.dtype),
            ),
        )),
        ("bh_non_orthogonal", "BH", lambda bias, r: (bias, replace(r, BH=r.BH * 2.0))),
        ("pre_scale_zero", "pre_scale", lambda bias, r: (bias, replace(r, pre_scale=torch.zeros_like(r.pre_scale)))),
        ("pre_scale_nan", "pre_scale", lambda bias, r: (bias, replace(r, pre_scale=torch.full_like(r.pre_scale, float("nan"))))),
        ("bias_nan", "bias", lambda bias, r: (torch.full_like(bias, float("nan")), r)),
        ("in_features_mismatch", "in_features", lambda bias, r: (bias, replace(r, in_features=64))),
        ("out_features_mismatch", "out_features", lambda bias, r: (bias, replace(r, out_features=8))),
        ("block_size_bool", "block_size", lambda bias, r: (bias, replace(r, block_size=True))),
        ("meta_packed", "W_packed", lambda bias, r: (bias, replace(r, W_packed=r.W_packed.to("meta")))),
    ]


@pytest.mark.parametrize("entry", ["pack", "load_quant_result"])
@pytest.mark.parametrize("packed", [False, True], ids=["deferred", "packed"])
@pytest.mark.parametrize("case_name,field_name,corrupt", _macaq_invalid_cases(), ids=[c[0] for c in _macaq_invalid_cases()])
def test_macaq_rejects_invalid_payload_without_partial_writes(
    entry: str, packed: bool, case_name: str, field_name: str, corrupt
) -> None:
    del case_name
    lin_a, res_a = _macaq_source_and_result(seed=51)
    lin_b, res_b = _macaq_source_and_result(seed=57)
    assert not torch.equal(res_a.W_packed, res_b.W_packed)

    target = _macaq_target(register_buffers=False)
    if packed:
        # Use a finite extreme E8M0 scale on payload A so `_packed_range_fits_by_dtype`
        # differs between payload A (FP16=False) and payload B (FP16=True).
        res_a = replace(
            res_a,
            W_packed=torch.full_like(res_a.W_packed, 0x11),
            W_scales=torch.full(res_a.W_scales.shape, 250, dtype=torch.uint8).view(res_a.W_scales.dtype),
        )
        target.pack(lin_a, macaq_result=res_a)
        assert target._packed_range_fits_by_dtype[torch.float16] is False

    before = _snapshot(target)
    before_fits = getattr(target, "_packed_range_fits_by_dtype", None)
    before_fits = None if before_fits is None else dict(before_fits)
    bad_bias, bad_res = corrupt(lin_b.bias, res_b)

    with pytest.raises(ValueError, match=field_name):
        if entry == "pack":
            bad_lin = nn.Linear(32, bad_bias.shape[0], bias=True)
            with torch.no_grad():
                bad_lin.bias.copy_(bad_bias)
            target.pack(bad_lin, macaq_result=bad_res)
        else:
            target.load_quant_result(bad_res, bias=bad_bias)

    _assert_snapshot_unchanged(target, before)
    after_fits = getattr(target, "_packed_range_fits_by_dtype", None)
    assert (None if after_fits is None else dict(after_fits)) == before_fits

    control = _macaq_target(register_buffers=False)
    if entry == "pack":
        target.pack(lin_b, macaq_result=res_b)
        control.pack(lin_b, macaq_result=res_b)
    else:
        target.load_quant_result(res_b, bias=lin_b.bias)
        control.load_quant_result(res_b, bias=lin_b.bias)

    _assert_modules_match(target, control)
    assert target._packed_range_fits_by_dtype == control._packed_range_fits_by_dtype
    if packed:
        assert target._packed_range_fits_by_dtype[torch.float16] is True
    x = torch.randn(3, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(61))
    with torch.inference_mode():
        assert torch.equal(target(x), control(x))


@pytest.mark.parametrize("entry", ["pack", "load_quant_result"])
def test_macaq_rejects_rotated_bh_and_prescale_for_plain_layer_before_allocating(entry: str) -> None:
    lin_rot, res_rot = _macaq_source_and_result(seed=67, rotation="hadamard", pre_mode="balance")
    plain = _macaq_target(rotation="none", pre_mode="none", register_buffers=False)
    before = _snapshot(plain)

    def _invoke(res):
        if entry == "pack":
            plain.pack(lin_rot, macaq_result=res)
        else:
            plain.load_quant_result(res, bias=lin_rot.bias)

    with pytest.raises(ValueError, match="rotated result"):
        _invoke(replace(res_rot, pre_scale=None))
    _assert_snapshot_unchanged(plain, before)

    eye = torch.eye(32, dtype=res_rot.BH.dtype)
    with pytest.raises(ValueError, match="pre-scale"):
        _invoke(replace(res_rot, BH=eye))
    _assert_snapshot_unchanged(plain, before)

    if hasattr(torch, "float8_e8m0fnu"):
        with pytest.raises(ValueError, match="BH"):
            _invoke(replace(res_rot, BH=eye.to(torch.float8_e8m0fnu), pre_scale=None))
        _assert_snapshot_unchanged(plain, before)


def test_macaq_load_respects_live_buffer_dtypes_after_to() -> None:
    lin, res = _macaq_source_and_result(seed=73)
    target_fp16 = _macaq_target(dtype=torch.bfloat16, register_buffers=False).to(torch.float16)
    assert target_fp16.compute_dtype == torch.bfloat16
    assert target_fp16.pre_scale.dtype == torch.float16
    before = _snapshot(target_fp16)
    before_fits = target_fp16._packed_range_fits_by_dtype

    with pytest.raises(ValueError, match="pre_scale"):
        target_fp16.load_quant_result(
            replace(res, pre_scale=torch.full((32,), 1e-10, dtype=torch.float32)),
            bias=lin.bias,
        )
    _assert_snapshot_unchanged(target_fp16, before)
    assert target_fp16._packed_range_fits_by_dtype == before_fits

    target_fp32 = _macaq_target(dtype=torch.bfloat16, register_buffers=False).to(torch.float32)
    assert target_fp32.compute_dtype == torch.bfloat16
    assert target_fp32.BH.dtype == torch.float32
    gen = torch.Generator().manual_seed(79)
    bh32, _ = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float32, generator=gen))
    target_fp32.load_quant_result(replace(res, BH=bh32), bias=lin.bias)
    assert torch.equal(target_fp32.BH, bh32)


@pytest.mark.parametrize("packed", [False, True], ids=["deferred", "packed"])
def test_macaq_load_rejects_missing_bias_for_biased_layer(packed: bool) -> None:
    lin, res = _macaq_source_and_result(seed=83, bias=True)
    target = _macaq_target(bias=True, register_buffers=False)
    if packed:
        target.load_quant_result(res, bias=lin.bias)
    before = _snapshot(target)
    before_fits = dict(target._packed_range_fits_by_dtype) if target._packed_range_fits_by_dtype is not None else None

    with pytest.raises(ValueError, match="bias"):
        target.load_quant_result(res, bias=None)

    _assert_snapshot_unchanged(target, before)
    after_fits = dict(target._packed_range_fits_by_dtype) if target._packed_range_fits_by_dtype is not None else None
    assert after_fits == before_fits


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="float8_e8m0fnu unavailable")
def test_macaq_validate_loaded_state_rejects_float8_e8m0_reserved_nan() -> None:
    lin, res = _macaq_source_and_result(seed=89)
    target = _macaq_target(register_buffers=False)
    target.load_quant_result(res, bias=lin.bias)
    state = target.state_dict()
    state["W_scales"] = torch.full(target.W_scales.shape, 255, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    target.load_state_dict(state, assign=True)
    with pytest.raises(ValueError, match="W_scales"):
        target._validate_loaded_state()


def test_macaq_allows_zero_sample_prescale_fallback_extreme_zero_codes_and_wide_bias() -> None:
    lin, res = _macaq_source_and_result(seed=71)
    # Zero codes with E8M0 exponent 254 decode cleanly to zero (positive control).
    zero_extreme = replace(
        res,
        W_packed=torch.zeros_like(res.W_packed),
        W_scales=torch.full(res.W_scales.shape, 254, dtype=torch.uint8).view(res.W_scales.dtype),
        pre_scale=None,
    )
    target = _macaq_target(register_buffers=False, dtype=torch.bfloat16)
    wide_bias = torch.full((4,), -257.0, dtype=torch.float32)
    target.load_quant_result(zero_extreme, bias=wide_bias)

    assert torch.equal(target.pre_scale, torch.ones(32, dtype=target.compute_dtype))
    assert target.bias.dtype == torch.float32
    assert torch.equal(target.bias, wide_bias)
