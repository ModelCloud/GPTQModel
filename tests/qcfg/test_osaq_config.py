# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""OSAQ is nested inside GPTQConfig and AWQConfig like other solver options."""

import json

import pytest

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import (
    ADMMQConfig,
    AWQConfig,
    DRQConfig,
    GPTQConfig,
    OSAQConfig,
    QQQConfig,
    QuantEaseConfig,
    QuantizeConfig,
)


LAYER = "model.layers.0.self_attn.v_proj"


def _json_round_trip(config):
    return QuantizeConfig.from_quant_config(json.loads(json.dumps(config.to_dict())))


def _config_pairs():
    return [
        (GPTQConfig, {"bits": 4, "group_size": 128}),
        (AWQConfig, {"bits": 4, "group_size": 128}),
    ]


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        (False, None),
        (True, OSAQConfig()),
        (
            {"gamma": 0.25, "temperature": 0.5, "mu1": 0.2, "mu2": 0.3},
            OSAQConfig(gamma=0.25, temperature=0.5, mu1=0.2, mu2=0.3),
        ),
    ],
    ids=["none", "false", "true", "dict"],
)
def test_osaq_accepts_the_nested_shapes(config_cls, base_kwargs, value, expected):
    config = config_cls(**base_kwargs, osaq=value)

    if expected is None:
        assert config.osaq is None
    else:
        assert isinstance(config.osaq, OSAQConfig)
        assert config.osaq == expected


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_osaq_instance_is_preserved(config_cls, base_kwargs):
    nested = OSAQConfig(gamma=0.5, temperature=0.2)

    config = config_cls(**base_kwargs, osaq=nested)

    assert config.osaq is nested


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_osaq_rejects_unknown_shape(config_cls, base_kwargs):
    with pytest.raises(ValueError, match="`osaq` must be an OSAQConfig, dict, boolean, or None"):
        config_cls(**base_kwargs, osaq="paper")


def test_osaq_config_defaults_and_meta_payload():
    config = OSAQConfig()

    assert config.gamma == 1e-4
    assert config.temperature == 0.1
    assert config.mu1 == 1e-3
    assert config.mu2 == 1e-3
    assert config.dtype == "float64"
    assert config.device == "auto"
    assert config.solver == "gptq"
    assert config.meta_payload() == {
        "gamma": 1e-4,
        "temperature": 0.1,
        "mu1": 1e-3,
        "mu2": 1e-3,
        "dtype": "float64",
        "device": "auto",
        "solver": "gptq",
    }


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"gamma": 0.0}, "gamma"),
        ({"gamma": 1.0}, "gamma"),
        ({"gamma": float("nan")}, "gamma"),
        ({"gamma": True}, "gamma"),
        ({"temperature": 0.0}, "temperature"),
        ({"temperature": -0.1}, "temperature"),
        ({"temperature": float("inf")}, "temperature"),
        ({"mu1": 0.0}, "mu1"),
        ({"mu1": -1.0}, "mu1"),
        ({"mu1": float("nan")}, "mu1"),
        ({"mu2": 0.0}, "mu2"),
        ({"mu2": -1.0}, "mu2"),
        ({"mu2": float("inf")}, "mu2"),
        ({"dtype": "float16"}, "dtype"),
        ({"solver": "awq"}, "solver"),
        ({"device": ""}, "device"),
    ],
)
def test_osaq_option_validation(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        OSAQConfig(**kwargs)


def test_osaq_accepts_boundary_values():
    config = OSAQConfig(
        gamma=0.999,
        temperature=1e-6,
        mu1=1e-9,
        mu2=1e-9,
        dtype="float32",
        solver="rtn",
        device="cpu",
    )

    assert config.gamma == 0.999
    assert config.solver == "rtn"


@pytest.mark.parametrize("solver", ["gptq", "rtn"])
def test_gptq_osaq_disables_default_act_group_aware(solver):
    config = GPTQConfig(
        bits=4,
        group_size=128,
        osaq=OSAQConfig(solver=solver),
    )

    assert config.desc_act is False
    assert config.static_groups is False
    assert config.act_group_aware is False


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_osaq_serializes_into_meta_and_reloads(config_cls, base_kwargs):
    nested = OSAQConfig(
        gamma=0.37,
        temperature=0.4,
        mu1=0.5,
        mu2=0.6,
        dtype="float32",
        device="cpu",
    )
    config = config_cls(**base_kwargs, osaq=nested)

    payload = config.to_dict()
    assert payload["meta"]["osaq"] == nested.meta_payload()

    restored = _json_round_trip(config)
    assert isinstance(restored, config_cls)
    assert restored.osaq == nested

    restored_from = QuantizeConfig.from_quant_config(
        json.loads(json.dumps(payload))
    )
    assert isinstance(restored_from, config_cls)
    assert restored_from.osaq == nested


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_osaq_absent_from_meta_when_disabled(config_cls, base_kwargs):
    payload = config_cls(**base_kwargs, osaq=None).to_dict()

    assert "osaq" not in payload["meta"]


@pytest.mark.parametrize("value,expected", [(True, OSAQConfig()), (False, None)])
def test_from_quant_config_normalizes_legacy_bool_osaq(value, expected):
    payload = GPTQConfig(bits=4, group_size=-1).to_dict()
    payload["meta"]["osaq"] = value

    restored = GPTQConfig.from_quant_config(payload)
    if expected is None:
        assert restored.osaq is None
    else:
        assert restored.osaq == expected

    factory = QuantizeConfig.from_quant_config(json.loads(json.dumps(payload)))
    if expected is None:
        assert factory.osaq is None
    else:
        assert factory.osaq == expected


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"gptaq": object()}, "gptaq"),
        ({"drq": DRQConfig()}, "drq"),
        ({"desc_act": True}, "desc_act"),
        ({"static_groups": True}, "static_groups"),
        ({"act_group_aware": True}, "act_group_aware"),
        ({"mock_quantization": True}, "mock"),
    ],
)
def test_gptq_osaq_rejects_incompatible_options(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        GPTQConfig(bits=4, group_size=128, osaq=OSAQConfig(), **kwargs)


@pytest.mark.parametrize("solver", ["gptq", "rtn"])
@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"desc_act": True}, "desc_act"),
        ({"static_groups": True}, "static_groups"),
        ({"act_group_aware": True}, "act_group_aware"),
    ],
)
def test_gptq_osaq_requires_natural_column_order_for_both_solvers(
    solver, kwargs, fragment
):
    with pytest.raises(ValueError, match=fragment):
        GPTQConfig(
            bits=4,
            group_size=128,
            osaq=OSAQConfig(solver=solver),
            **kwargs,
        )


def test_admmq_rejects_osaq():
    with pytest.raises(ValueError, match="osaq"):
        ADMMQConfig(bits=4, group_size=128, osaq=OSAQConfig())


@pytest.mark.parametrize("config_cls", [QQQConfig, QuantEaseConfig])
def test_other_gptq_subclasses_reject_osaq(config_cls):
    with pytest.raises(ValueError, match="osaq"):
        config_cls(bits=4, group_size=128, osaq=OSAQConfig())


def test_non_gptq_awq_methods_drop_osaq():
    config = QuantizeConfig(
        method="paro",
        bits=4,
        group_size=128,
        osaq=OSAQConfig(),
    )

    assert not hasattr(config, "osaq")


def test_legacy_unsupported_method_checkpoint_drops_osaq():
    payload = QQQConfig(bits=4, group_size=128).to_dict()
    payload["meta"]["osaq"] = OSAQConfig().meta_payload()

    restored = QuantizeConfig.from_quant_config(payload)

    assert isinstance(restored, QQQConfig)
    assert "osaq" not in restored.to_dict()["meta"]


def test_unsupported_method_dynamic_osaq_is_rejected():
    with pytest.raises(ValueError, match="osaq"):
        QQQConfig(bits=4, group_size=128, dynamic={LAYER: {"osaq": True}})


def test_osaq_dynamic_override_is_normalized_by_the_processor():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        osaq=OSAQConfig(),
        dynamic={LAYER: {"osaq": {"gamma": 0.15, "temperature": 0.2}}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    assert isinstance(clone.osaq, OSAQConfig)
    assert clone.osaq.gamma == pytest.approx(0.15)
    assert clone.osaq.temperature == pytest.approx(0.2)


@pytest.mark.parametrize("value", [True, False, None])
def test_osaq_dynamic_override_accepts_switches(value):
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        osaq=OSAQConfig(),
        dynamic={LAYER: {"osaq": value}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    if value:
        assert isinstance(clone.osaq, OSAQConfig)
    else:
        assert clone.osaq is None


def test_osaq_dynamic_override_enables_one_module_only():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        dynamic={LAYER: {"osaq": True}},
    )

    assert config.osaq is None
    clone = clone_gptq_config_for_module(config, LAYER)
    assert isinstance(clone.osaq, OSAQConfig)
    assert clone.act_group_aware is False
    assert clone_gptq_config_for_module(config, "model.layers.0.mlp.down_proj").osaq is None


def test_osaq_dynamic_only_preserves_effective_order_after_reload():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4, group_size=128, dynamic={LAYER: {"osaq": True}}, offload=OffloadConfig(enabled=False)
    )
    restored = QuantizeConfig.from_quant_config(config.to_dict())
    assert config.dynamic == {LAYER: {"osaq": True}}

    for candidate in (config, restored):
        selected = clone_gptq_config_for_module(candidate, LAYER)
        assert selected.osaq == OSAQConfig()
        assert selected.act_group_aware is False
        sibling = clone_gptq_config_for_module(candidate, "model.layers.0.mlp.down_proj")
        assert sibling.osaq is None
        assert sibling.act_group_aware is True


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_disabled_osaq_stays_disabled_when_resaving_loaded_config(config_cls, base_kwargs):
    original = config_cls(**base_kwargs, osaq=True, offload=OffloadConfig(enabled=False))
    restored = QuantizeConfig.from_quant_config(original.to_dict())
    assert restored.osaq == OSAQConfig()
    restored.osaq = None

    payload = restored.to_dict()
    assert "osaq" not in payload["meta"]
    assert QuantizeConfig.from_quant_config(payload).osaq is None


def test_osaq_dynamic_override_is_revalidated():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        osaq=OSAQConfig(solver="rtn"),
        dynamic={LAYER: {"desc_act": True}},
    )

    with pytest.raises(ValueError, match="desc_act"):
        clone_gptq_config_for_module(config, LAYER)


def test_osaq_dynamic_override_explicit_act_group_aware_is_rejected():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        dynamic={LAYER: {"osaq": True, "act_group_aware": True}},
    )

    with pytest.raises(ValueError, match="act_group_aware"):
        clone_gptq_config_for_module(config, LAYER)


def test_osaq_writer_stamps_meta_only_when_enabled():
    from gptqmodel.models.writer import _stamp_save_meta

    nested = OSAQConfig(gamma=0.25, temperature=0.5, mu1=0.2, mu2=0.3)
    enabled = GPTQConfig(bits=4, group_size=128, osaq=nested)
    _stamp_save_meta(enabled)

    assert enabled.meta["osaq"] == nested.meta_payload()

    disabled = GPTQConfig(bits=4, group_size=-1)
    _stamp_save_meta(disabled)

    assert "osaq" not in disabled.meta


def test_osaq_dynamic_override_serializes():
    config = GPTQConfig(
        bits=4,
        group_size=128,
        osaq=OSAQConfig(),
        dynamic={LAYER: {"osaq": {"gamma": 0.15}}},
    )

    payload = config.to_dict()

    assert payload["dynamic"] == {LAYER: {"osaq": {"gamma": 0.15}}}
    assert _json_round_trip(config).dynamic == payload["dynamic"]
