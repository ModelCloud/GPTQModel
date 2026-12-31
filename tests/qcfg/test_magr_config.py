# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MagR is nested inside GPTQConfig like the other GPTQ solver options.

The option must accept the same shapes (instance, dict, bool), serialize into
``meta.magr``, reload through both config factories, and reject combinations
the GPTQ preprocessor cannot honor.
"""

import json

import pytest
import torch

from gptqmodel.quantization.config import (
    ADMMQConfig,
    FOEMConfig,
    GPTAQConfig,
    GPTQConfig,
    GSQConfig,
    JointQConfig,
    MagRConfig,
    QuantizeConfig,
)


def _json_round_trip(config):
    return QuantizeConfig.from_quant_config(json.loads(json.dumps(config.to_dict())))


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        (False, None),
        (True, MagRConfig()),
        (
            {"alpha": 0.25, "iterations": 7, "solver": "rtn", "dtype": "float64"},
            MagRConfig(alpha=0.25, iterations=7, solver="rtn", dtype="float64"),
        ),
    ],
    ids=["none", "false", "true", "dict"],
)
def test_magr_accepts_the_nested_shapes(value, expected):
    config = GPTQConfig(bits=4, group_size=128, magr=value)

    if expected is None:
        assert config.magr is None
    else:
        assert isinstance(config.magr, MagRConfig)
        assert config.magr.alpha == expected.alpha
        assert config.magr.iterations == expected.iterations
        assert config.magr.solver == expected.solver
        assert config.magr.dtype == expected.dtype


def test_magr_instance_is_preserved():
    nested = MagRConfig(alpha=0.5, iterations=4)

    config = GPTQConfig(bits=3, group_size=-1, magr=nested)

    assert config.magr is nested


def test_magr_rejects_unknown_shape():
    with pytest.raises(ValueError, match="`magr` must be a MagRConfig, dict, boolean, or None"):
        GPTQConfig(bits=4, magr="paper")


def test_magr_serializes_every_option_into_meta_and_reloads():
    nested = MagRConfig(
        alpha=0.37,
        iterations=11,
        solver="rtn",
        dtype="float64",
        device="cpu",
    )
    config = GPTQConfig(bits=4, group_size=128, magr=nested)

    payload = config.to_dict()["meta"]["magr"]
    assert payload == nested.meta_payload()

    restored = _json_round_trip(config)
    assert isinstance(restored, GPTQConfig)
    assert restored.magr == nested


def test_magr_absent_from_meta_when_disabled():
    payload = GPTQConfig(bits=4, group_size=128, magr=None).to_dict()

    assert "magr" not in payload["meta"]


def test_magr_meta_payload_renders_device_as_text():
    nested = MagRConfig(device=torch.device("cpu"))

    assert nested.meta_payload()["device"] == "cpu"


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"alpha": -0.1}, "non-negative"),
        ({"alpha": float("nan")}, "finite"),
        ({"alpha": float("inf")}, "finite"),
        ({"iterations": 0}, "integer >= 1"),
        ({"iterations": 1.5}, "integer >= 1"),
        ({"solver": "awq"}, "`gptq` or `rtn`"),
        ({"dtype": "float16"}, "`float32` or `float64`"),
        ({"device": ""}, "non-empty"),
    ],
    ids=[
        "negative-alpha",
        "nan-alpha",
        "inf-alpha",
        "zero-iterations",
        "float-iterations",
        "unknown-solver",
        "dtype",
        "empty-device",
    ],
)
def test_magr_option_validation(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        MagRConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"gptaq": GPTAQConfig()}, "gptaq"),
        ({"foem": FOEMConfig()}, "foem"),
        ({"jointq": JointQConfig()}, "jointq"),
        ({"gsq": GSQConfig(enabled=True)}, "GSQ"),
        ({"mock_quantization": True}, "mock"),
        ({"moequant": True}, "moequant"),
    ],
    ids=["gptaq", "foem", "jointq", "gsq", "mock", "moequant"],
)
def test_magr_rejects_incompatible_solver_options(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        GPTQConfig(bits=4, group_size=128, magr=MagRConfig(), **kwargs)


def test_admmq_rejects_magr():
    with pytest.raises(ValueError, match="magr"):
        ADMMQConfig(bits=4, group_size=128, magr=MagRConfig())


LAYER = "model.layers.0.self_attn.v_proj"


def test_magr_dynamic_override_is_normalized_by_the_processor():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        magr=MagRConfig(),
        dynamic={LAYER: {"magr": {"alpha": 0.15, "iterations": 3}}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    assert isinstance(clone.magr, MagRConfig)
    assert clone.magr.alpha == pytest.approx(0.15)
    assert clone.magr.iterations == 3


@pytest.mark.parametrize("value", [True, False, None])
def test_magr_dynamic_override_accepts_switches(value):
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        magr=MagRConfig(),
        dynamic={LAYER: {"magr": value}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    if value:
        assert isinstance(clone.magr, MagRConfig)
    else:
        assert clone.magr is None


def test_magr_dynamic_override_enables_one_module_only():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        dynamic={LAYER: {"magr": True}},
    )

    assert config.magr is None
    assert isinstance(clone_gptq_config_for_module(config, LAYER).magr, MagRConfig)
    assert clone_gptq_config_for_module(config, "model.layers.0.mlp.down_proj").magr is None


def test_magrs_dynamic_override_is_revalidated():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        magr=MagRConfig(solver="rtn"),
        dynamic={LAYER: {"desc_act": True}},
    )

    with pytest.raises(ValueError, match="desc_act"):
        clone_gptq_config_for_module(config, LAYER)


def test_magrs_dynamic_override_serializes():
    config = GPTQConfig(
        bits=4,
        group_size=128,
        magr=MagRConfig(),
        dynamic={LAYER: {"magr": {"alpha": 0.15}}},
    )

    payload = config.to_dict()

    assert payload["dynamic"] == {LAYER: {"magr": {"alpha": 0.15}}}
    assert _json_round_trip(config).dynamic == payload["dynamic"]
