# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tetra quantizer, rotation and configuration coverage."""

import math

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    TETRA_EXPORT_FORMATS,
    Fallback,
    QuantizeConfig,
    TetraConfig,
)
from gptqmodel.quantization.tetra import (
    Tetra,
    TetraRotation,
    _pack_codes,
    fit_gain_centroids,
    recover_damped_hessian_factor,
)
from gptqmodel.quantization.tetra_codec import (
    TETRA_MAX_ROTATION_K,
    tetra_rotation_factors,
)


def _spd(width: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(width, width, generator=generator)
    return matrix @ matrix.t() / width + torch.eye(width)


@pytest.mark.parametrize("width", (24, 48, 120, 125, 576))
def test_rotation_is_orthogonal(width):
    rotation = TetraRotation(width, seed=7)
    identity = torch.eye(width)
    forward = rotation.apply_rows(identity)
    torch.testing.assert_close(forward @ forward.t(), identity, rtol=1e-5, atol=1e-5)
    # apply_rows is Q @ x^T; unrotate_rows is Q^T.
    vector = torch.randn(width)
    torch.testing.assert_close(rotation.unrotate_rows(rotation.apply_rows(vector)), vector, rtol=1e-5, atol=1e-5)
    # Q H Q^T keeps symmetry and the trace.
    hessian = _spd(width, 3)
    rotated = rotation.rotate_hessian(hessian)
    torch.testing.assert_close(rotated, rotated.t(), rtol=1e-5, atol=1e-5)
    assert math.isclose(float(rotated.trace()), float(hessian.trace()), rel_tol=1e-5)


def test_rotation_shape_and_power_of_two_split():
    rotation = TetraRotation(576, seed=1)
    assert rotation.m == 64
    assert rotation.k == 9
    assert rotation.signs.shape == (576,)
    assert rotation.small.shape == (9, 9)
    rotation = TetraRotation(24, seed=1)
    assert rotation.m == 8 and rotation.k == 3


@pytest.mark.parametrize("width", (1, 2, 3, 5, 7, 24, 576, 1008))
def test_rotation_supported_widths_stay_small(width):
    m, k = tetra_rotation_factors(width)
    assert width == m * k
    assert k <= TETRA_MAX_ROTATION_K

    rotation = TetraRotation(width, seed=11)
    assert (rotation.m, rotation.k) == (m, k)
    assert rotation.small.shape == (k, k)


def test_rotation_factors_bound_the_odd_part():
    # 4080 = 16 * 255 is the largest odd factor the rotation accepts; 4096 is
    # a power of two and needs no dense factor at all.
    assert TETRA_MAX_ROTATION_K == 255
    assert tetra_rotation_factors(4080) == (16, 255)
    assert tetra_rotation_factors(4096) == (4096, 1)


def test_rotation_accepts_the_maximum_odd_factor():
    rotation = TetraRotation(255, seed=3)
    assert (rotation.m, rotation.k) == (1, 255)
    assert rotation.small.shape == (255, 255)
    identity = torch.eye(255)
    forward = rotation.apply_rows(identity)
    torch.testing.assert_close(forward @ forward.t(), identity, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("width", (257, 511, 1023, 4095))
def test_rotation_rejects_an_oversized_odd_factor(width):
    with pytest.raises(ValueError, match=rf"in_features={width} has odd rotation factor k="):
        TetraRotation(width, seed=7)


def test_rejected_rotation_never_runs_qr(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("TetraRotation ran QR for a rejected width")

    monkeypatch.setattr(torch.linalg, "qr", fail)
    with pytest.raises(ValueError, match="odd rotation factor"):
        TetraRotation(4095, seed=7)


def test_quantizer_rejects_an_oversized_odd_factor_before_calibration():
    layer = nn.Linear(4095, 4, bias=False)
    with pytest.raises(ValueError, match=r"Tetra: `Linear`.*odd rotation factor"):
        Tetra(layer, TetraConfig(search_effort="fast", offload_to_disk=False))


def test_gain_centroids_are_sorted_and_positive():
    torch.manual_seed(0)
    weight = torch.randn(64, 240)
    row_scales = torch.sqrt((weight * weight).sum(dim=1) / 10.0)
    centroids = fit_gain_centroids(weight, row_scales)
    assert centroids.shape == (2,)
    assert bool((centroids > 0).all())
    assert float(centroids[0]) <= float(centroids[1])


def test_gain_centroids_are_reproducible_above_sample_limit():
    torch.manual_seed(0)
    weight = torch.randn(64, 2400)
    row_scales = torch.sqrt((weight * weight).sum(dim=1) / 100.0)
    sample_limit = 128
    # 64 * (2400 // 24) = 6400 gains, so the fit must take the sample branch.
    assert weight.numel() // 24 > sample_limit

    first = fit_gain_centroids(weight, row_scales, sample_limit=sample_limit)
    # A different global RNG state must not change a deterministic fit.
    torch.manual_seed(1234)
    second = fit_gain_centroids(weight, row_scales, sample_limit=sample_limit)

    assert torch.equal(first, second)


def test_quantize_weight_shapes_and_tail():
    width, height = 120, 32
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 64
    result, loss = task.quantize_weight(layer.weight.data.float(), _spd(width, 5))
    assert result.codes.shape == (height, width // 24, 6)
    assert result.codes.dtype == torch.uint8
    assert result.row_scales.shape == (height,)
    assert result.gain_centroids.shape == (2,)
    assert result.tail.shape == (height, 0)
    assert result.rotation_signs.shape == (width,)
    # width 120 = 8 * 15, so the small orthogonal block is 15 x 15.
    assert result.rotation_small.shape == (15, 15)
    assert result.quantized_weight.shape == (height, width)
    assert result.quantized_weight.dtype == torch.float32
    assert 0.0 <= loss < 1.0
    # The packed bytes reproduce the stored words.
    words = torch.zeros((height, width // 24), dtype=torch.int64)
    for index in range(6):
        words |= result.codes[..., index].to(torch.int64) << (8 * index)
    assert torch.equal(_pack_codes(words), result.codes)


def test_quantize_weight_keeps_a_remainder_exact():
    width, height = 125, 16
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 64
    result, _ = task.quantize_weight(layer.weight.data.float(), _spd(width, 6))
    assert result.tail.shape == (height, 5)
    rotation = TetraRotation(width, int(task.qcfg.rotation_seed))
    # The tail is never quantized: the rotated reconstruction reproduces the
    # stored tail exactly, and that tail absorbed the earlier block errors.
    quantized_rotated = rotation.apply_rows(result.quantized_weight.float())
    torch.testing.assert_close(
        quantized_rotated[:, width - 5 :], result.tail, rtol=0, atol=1e-5
    )
    assert not torch.equal(result.tail, rotation.apply_rows(layer.weight.data.float())[:, width - 5 :])


@pytest.mark.parametrize("width", [48, 50])
def test_quantize_returns_compact_cpu_tail(width):
    linear = nn.Linear(width, 4, bias=False)
    task = Tetra(linear, TetraConfig(search_effort="fast", offload_to_disk=False))
    result, _ = task.quantize_weight(linear.weight.detach(), _spd(width, 17))

    assert result.tail.shape == (4, width % 24)
    assert result.tail.is_contiguous()
    storage_bytes = result.tail.untyped_storage().nbytes()
    assert storage_bytes == result.tail.numel() * result.tail.element_size()


def test_quantize_large_finite_weights_retain_their_scale():
    width = 24
    layer = nn.Linear(width, 2, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast", offload_to_disk=False))
    weight = torch.arange(1, 2 * width + 1, dtype=torch.float32).reshape(2, width) / 32
    hessian = _spd(width, 42)
    scale = 2.0**70
    baseline, baseline_loss = task.quantize_weight(weight, hessian)
    result, loss = task.quantize_weight(weight * scale, hessian)

    rms = (weight.double() * scale).norm(dim=1).float()
    torch.testing.assert_close(result.row_scales, rms, rtol=1e-6, atol=0)
    torch.testing.assert_close(result.codes, baseline.codes, rtol=0, atol=0)
    torch.testing.assert_close(result.quantized_weight / scale, baseline.quantized_weight, rtol=1e-6, atol=1e-6)
    assert loss == pytest.approx(baseline_loss, rel=1e-6)


def test_dead_hessian_falls_back_to_identity():
    width, height = 48, 8
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 0
    result, loss = task.quantize_weight(
        layer.weight.data.float(), torch.zeros(width, width)
    )
    assert task.fallback_used
    assert math.isfinite(loss)


def test_fallback_threshold_skips_hessian_compensation(monkeypatch):
    width, height = 48, 8
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.fallback = Fallback()
    task.expected_nsamples = 10000.0
    task.nsamples = 1

    calls = []
    original = recover_damped_hessian_factor

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr("gptqmodel.quantization.tetra.recover_damped_hessian_factor", record)
    result, loss = task.quantize_weight(layer.weight.data.float(), _spd(width, 13))

    assert result.stats["fallback"] is True
    assert task.fallback_used is True
    assert calls == []
    assert math.isfinite(loss)
    assert float(result.quantized_weight.abs().max()) > 0

    # The fallback payload must still pack into the Tetra runtime.
    from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear

    module = TetraLinear(bits=2, in_features=width, out_features=height, bias=False)
    module.pack(layer, tetra_result=result)
    x = torch.randn(4, width)
    expected = torch.nn.functional.linear(x, result.quantized_weight.float())
    torch.testing.assert_close(module(x), expected, rtol=1e-5, atol=1e-5)


def test_fallback_threshold_keeps_hessian_path_when_covered(monkeypatch):
    width, height = 48, 8
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.fallback = Fallback()
    task.expected_nsamples = 10000.0
    task.nsamples = 9000

    calls = []
    original = recover_damped_hessian_factor

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr("gptqmodel.quantization.tetra.recover_damped_hessian_factor", record)
    result, loss = task.quantize_weight(layer.weight.data.float(), _spd(width, 13))

    assert result.stats["fallback"] is False
    assert task.fallback_used is False
    assert len(calls) == 1
    assert math.isfinite(loss)


def test_tail_absorbs_block_error():
    # The unquantized tail must receive the earlier blocks' error feedback:
    # the Hessian-weighted loss is lower than with the original tail.
    width, height = 125, 16
    layer = nn.Linear(width, height, bias=False)
    weight = layer.weight.data.float()
    hessian = _spd(width, 6)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 64
    result, _ = task.quantize_weight(weight, hessian)
    rotation = TetraRotation(width, int(task.qcfg.rotation_seed))

    rotated_recon = rotation.apply_rows(result.quantized_weight.float()).to(torch.float64)
    rotated_source = rotation.apply_rows(weight).to(torch.float64)
    rotated_hessian = rotation.rotate_hessian(hessian).to(torch.float64)
    delta = rotated_recon - rotated_source

    def weighted_loss(error: torch.Tensor) -> float:
        return float((error @ rotated_hessian * error).sum())

    compensated = weighted_loss(delta)
    uncompensated = weighted_loss(delta.masked_fill(torch.arange(width) >= width - 5, 0.0))
    assert compensated < uncompensated


def test_config_rejects_incompatible_options():
    with pytest.raises(ValueError):
        TetraConfig(bits=4)
    with pytest.raises(ValueError):
        TetraConfig(group_size=128)
    with pytest.raises(ValueError):
        TetraConfig(desc_act=True)
    with pytest.raises(ValueError):
        TetraConfig(sym=False)
    with pytest.raises(ValueError):
        TetraConfig(search_effort="turbo")
    with pytest.raises(ValueError):
        TetraConfig(percdamp=1.5)
    config = TetraConfig()
    assert config.method is METHOD.TETRA
    assert config.format is FORMAT.TETRA
    assert config.bits == 2
    assert FORMAT.TETRA in TETRA_EXPORT_FORMATS
    kwargs = config.quant_linear_init_kwargs()
    assert kwargs["rotation_seed"] == config.rotation_seed
    assert kwargs["search_effort"] == config.search_effort
    assert "topk" not in kwargs


@pytest.mark.parametrize(
    "override", [{"sym": False}, {"desc_act": True}, {"group_size": 32}, {"search_effort": "paper"}],
)
def test_config_rejects_unused_dynamic_overrides(override):
    with pytest.raises(ValueError, match=r"dynamic overrides.*proj"):
        TetraConfig(dynamic={"+:proj": override}, offload_to_disk=False)


def test_config_allows_dynamic_exclusion():
    config = TetraConfig(dynamic={"-:proj": {}}, offload_to_disk=False)
    assert config.resolve_module_config("proj").excluded
    assert not config.resolve_module_config("other").excluded


def test_checkpoint_config_drops_legacy_tetra_overrides():
    payload = TetraConfig(offload_to_disk=False).to_dict()
    payload["dynamic"] = {
        "+:keep_proj": {"search_effort": "paper"},
        "+:skip_proj": {"percdamp": 0.15},
        "-:skip_proj": {},
    }
    config = TetraConfig.from_quant_config(payload)

    keep = config.resolve_module_config("keep_proj")
    assert not keep.excluded
    assert keep.source_pattern == "+:keep_proj"
    assert keep.get("search_effort", None) is None
    assert config.resolve_module_config("skip_proj").excluded


def test_llvq_method_dispatch_and_checkpoint_round_trip():
    config = QuantizeConfig(method="llvq", rotation_seed=99)
    assert type(config) is TetraConfig
    payload = config.to_dict()
    restored = QuantizeConfig.from_quant_config(payload)
    assert type(restored) is TetraConfig
    assert restored.method == METHOD.TETRA and restored.format == FORMAT.TETRA
    assert restored.rotation_seed == 99


def test_config_round_trip_preserves_fields():
    config = TetraConfig(search_effort="paper", rotation_seed=99, percdamp=0.02)
    payload = config.to_dict()
    restored = TetraConfig(**payload)
    assert restored.search_effort == "paper"
    assert restored.rotation_seed == 99
    assert restored.percdamp == 0.02


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_config_rejects_a_non_finite_rotation_seed(bad):
    with pytest.raises((ValueError, TypeError, OverflowError)):
        TetraConfig(rotation_seed=bad, offload_to_disk=False)


def test_run_plan_declares_tetra_checkpointing():
    from gptqmodel.models import ProcessorStep
    from gptqmodel.models.quantization_run_plan import QuantizationRunPlan

    config = TetraConfig(offload_to_disk=False)
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.TETRA,
        pack_backend=None,
        loop_backend=None,
        batch_size=1,
        needs_lora=False,
    )

    assert plan.processors == (ProcessorStep.TETRA,)
    assert plan.checkpoint_supported


def test_save_warning_names_gptqmodel_for_tetra():
    from gptqmodel.models.writer import hf_compat_warnings

    warnings = hf_compat_warnings(TetraConfig(offload_to_disk=False), FORMAT.TETRA)
    refused = [message for message in warnings if "GPT-QModel-only layout" in message]

    assert len(refused) == 1
    assert "`GPTQModel.load`" in refused[0]
