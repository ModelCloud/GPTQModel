# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Qronos is nested inside GPTQConfig like the other GPTQ solver options."""

import json

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import (
    ADMMQConfig,
    FOEMConfig,
    G2PTQConfig,
    GPTAQConfig,
    GPTQConfig,
    GSQConfig,
    JointQConfig,
    MagRConfig,
    QronosConfig,
    QuantizeConfig,
    native_correction_config_for_module,
    native_correction_requested,
)


def _json_round_trip(config):
    return QuantizeConfig.from_quant_config(json.loads(json.dumps(config.to_dict())))


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        (False, None),
        (True, QronosConfig()),
        (
            {"damp_alpha": 0.25, "power_iterations": 7, "device": "cpu"},
            QronosConfig(damp_alpha=0.25, power_iterations=7, device="cpu"),
        ),
    ],
    ids=["none", "false", "true", "dict"],
)
def test_qronos_accepts_nested_shapes(value, expected):
    config = GPTQConfig(bits=4, group_size=128, qronos=value)

    if expected is None:
        assert config.qronos is None
    else:
        assert isinstance(config.qronos, QronosConfig)
        assert config.qronos.damp_alpha == expected.damp_alpha
        assert config.qronos.power_iterations == expected.power_iterations
        assert config.qronos.device == expected.device


def test_qronos_instance_is_preserved():
    nested = QronosConfig(damp_alpha=0.5, power_iterations=5)
    config = GPTQConfig(bits=3, group_size=-1, qronos=nested)
    assert config.qronos is nested


def test_qronos_rejects_unknown_shape():
    with pytest.raises(
        ValueError, match="`qronos` must be a QronosConfig, dict, boolean, or None"
    ):
        GPTQConfig(bits=4, qronos="paper")


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"damp_alpha": -0.1}, "non-negative"),
        ({"damp_alpha": float("nan")}, "finite"),
        ({"damp_alpha": float("inf")}, "finite"),
        ({"damp_alpha": True}, "number"),
        ({"power_iterations": 0}, "integer >= 1"),
        ({"power_iterations": 1.5}, "integer >= 1"),
        ({"power_iterations": True}, "integer >= 1"),
        ({"device": ""}, "non-empty"),
        ({"device": 1}, "string or torch.device"),
    ],
    ids=[
        "negative-alpha",
        "nan-alpha",
        "inf-alpha",
        "bool-alpha",
        "zero-iterations",
        "float-iterations",
        "bool-iterations",
        "empty-device",
        "invalid-device",
    ],
)
def test_qronos_option_validation(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        QronosConfig(**kwargs)


def test_qronos_serializes_into_meta_and_reloads():
    nested = QronosConfig(damp_alpha=0.37, power_iterations=11, device="cpu")
    config = GPTQConfig(bits=4, group_size=128, qronos=nested)

    payload = config.to_dict()["meta"]["qronos"]
    assert payload == nested.meta_payload()

    restored = _json_round_trip(config)
    assert isinstance(restored, GPTQConfig)
    assert restored.qronos == nested


def test_qronos_absent_from_meta_when_disabled():
    payload = GPTQConfig(bits=4, group_size=128, qronos=None).to_dict()
    assert "qronos" not in payload["meta"]


def test_qronos_meta_payload_renders_device_as_text():
    nested = QronosConfig(device=torch.device("cpu"))
    assert nested.meta_payload()["device"] == "cpu"


def test_qronos_writer_stamps_meta_and_reloads():
    from gptqmodel.models.writer import _stamp_save_meta

    nested = QronosConfig(damp_alpha=0.21, power_iterations=9, device="cpu")
    config = GPTQConfig(bits=4, group_size=128, qronos=nested)
    _stamp_save_meta(config)
    assert config.meta["qronos"] == nested.meta_payload()

    restored = _json_round_trip(config)
    assert restored.qronos == nested


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"gptaq": GPTAQConfig()}, "gptaq"),
        ({"foem": FOEMConfig()}, "foem"),
        ({"g2ptq": G2PTQConfig()}, "g2ptq"),
        ({"jointq": JointQConfig()}, "jointq"),
        ({"magr": MagRConfig()}, "magr"),
        ({"rescomp": True}, "rescomp"),
        ({"gsq": GSQConfig(enabled=True)}, "GSQ"),
        ({"mock_quantization": True}, "mock"),
    ],
    ids=["gptaq", "foem", "g2ptq", "jointq", "magr", "rescomp", "gsq", "mock"],
)
def test_qronos_rejects_unsupported_combinations(kwargs, fragment):
    options = {"bits": 4, "group_size": 128, "qronos": QronosConfig()}
    options.update(kwargs)
    with pytest.raises(ValueError, match=fragment):
        GPTQConfig(**options)


def test_qronos_requires_gptq_method():
    with pytest.raises(ValueError, match="gptq"):
        ADMMQConfig(bits=4, group_size=128, qronos=QronosConfig())


def test_qronos_native_capture_requested_globally_and_by_dynamic_rule():
    assert native_correction_requested(GPTQConfig(bits=4, qronos=True))
    assert not native_correction_requested(GPTQConfig(bits=4))

    dynamic = GPTQConfig(
        bits=4,
        dynamic={"model.layers.0.self_attn.q_proj": {"qronos": True}},
    )
    assert native_correction_requested(dynamic)
    config, device = native_correction_config_for_module(
        dynamic, "model.layers.0.self_attn.q_proj"
    )
    assert isinstance(config, QronosConfig)
    assert device == "auto"


def test_qronos_native_capture_honors_dynamic_device_and_exclusion():
    config = GPTQConfig(
        bits=4,
        qronos=QronosConfig(device="cpu"),
        dynamic={
            "model.layers.0.self_attn.q_proj": {
                "qronos": {"device": "cpu"}
            },
            "-:model.layers.0.mlp.down_proj": {},
        },
    )
    resolved, device = native_correction_config_for_module(
        config, "model.layers.0.self_attn.q_proj"
    )
    assert isinstance(resolved, QronosConfig)
    assert device == "cpu"
    assert native_correction_config_for_module(
        config, "model.layers.0.mlp.down_proj"
    ) == (None, None)


def test_qronos_dynamic_none_disables_native_consumer_for_module():
    layer = "model.layers.0.self_attn.q_proj"
    config = GPTQConfig(
        bits=4,
        qronos=QronosConfig(),
        dynamic={layer: {"qronos": None}},
    )
    assert native_correction_config_for_module(config, layer) == (None, None)


def test_qronos_dynamic_override_is_applied_by_processor_clone():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    layer = "model.layers.0.self_attn.q_proj"
    config = GPTQConfig(
        bits=4,
        group_size=128,
        qronos=QronosConfig(damp_alpha=0.1),
        dynamic={layer: {"qronos": {"damp_alpha": 0.5, "power_iterations": 9}}},
    )
    clone = clone_gptq_config_for_module(config, layer)
    assert isinstance(clone.qronos, QronosConfig)
    assert clone.qronos.damp_alpha == pytest.approx(0.5)
    assert clone.qronos.power_iterations == 9


@pytest.mark.parametrize("value", [False, None])
def test_qronos_dynamic_override_can_disable_run_level_option(value):
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    layer = "model.layers.0.self_attn.q_proj"
    config = GPTQConfig(
        bits=4,
        group_size=128,
        qronos=QronosConfig(),
        dynamic={layer: {"qronos": value}},
    )
    clone = clone_gptq_config_for_module(config, layer)
    assert clone.qronos is None


def test_qronos_dynamic_override_conflicts_with_run_level_gptaq():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    layer = "model.layers.0.attn.q"
    config = GPTQConfig(
        bits=4,
        group_size=128,
        gptaq=GPTAQConfig(),
        dynamic={layer: {"qronos": True}},
    )
    with pytest.raises(ValueError, match="qronos"):
        clone_gptq_config_for_module(config, layer)


def test_qronos_dynamic_override_conflicts_with_run_level_rescomp():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    layer = "model.layers.0.proj"
    config = GPTQConfig(
        rescomp=True, dynamic={"+:.*proj$": {"qronos": True}}, offload=OffloadConfig(enabled=False)
    )
    with pytest.raises(ValueError, match="qronos.*rescomp"):
        clone_gptq_config_for_module(config, layer)
