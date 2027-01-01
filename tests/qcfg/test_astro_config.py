# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Astro is nested inside GPTQConfig like the other GPTQ solver options.

The option must accept the same shapes (instance, dict, bool), serialize into
``meta.astro``, reload through both config factories, and reject combinations
the GPTQ preprocessor cannot honor.
"""

import json

import pytest
import torch

from gptqmodel.quantization.config import (
    ADMMQConfig,
    AstroConfig,
    CDQuantConfig,
    DRQConfig,
    FeedConfig,
    FOEMConfig,
    G2PTQConfig,
    GPTAQConfig,
    GPTQConfig,
    GPTVQConfig,
    GSQConfig,
    JointQConfig,
    KronQConfig,
    LPCDConfig,
    MagRConfig,
    MoEQuantConfig,
    OmniQuantConfig,
    OstQuantConfig,
    OWQConfig,
    QEPConfig,
    QronosConfig,
    QuantEaseConfig,
    QuantizeConfig,
    ReCastConfig,
    ResCompConfig,
    RPTQConfig,
    SignRoundConfig,
    TesseraQConfig,
    TSGOConfig,
    TWLAConfig,
    VQRoundConfig,
)


def _json_round_trip(config):
    return QuantizeConfig.from_quant_config(json.loads(json.dumps(config.to_dict())))


def test_astro_defaults_match_the_paper():
    config = AstroConfig()

    assert config.beta == pytest.approx(3e-5)
    assert config.iterations == 200
    assert config.solver == "gptq"
    assert config.dtype == "float32"
    assert config.device == "auto"


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        (False, None),
        (True, AstroConfig()),
        (
            {"beta": 0.25, "iterations": 7, "solver": "rtn", "dtype": "float64"},
            AstroConfig(beta=0.25, iterations=7, solver="rtn", dtype="float64"),
        ),
    ],
    ids=["none", "false", "true", "dict"],
)
def test_astro_accepts_the_nested_shapes(value, expected):
    config = GPTQConfig(bits=4, group_size=128, astro=value)

    if expected is None:
        assert config.astro is None
    else:
        assert isinstance(config.astro, AstroConfig)
        assert config.astro.beta == pytest.approx(expected.beta)
        assert config.astro.iterations == expected.iterations
        assert config.astro.solver == expected.solver
        assert config.astro.dtype == expected.dtype


def test_astro_instance_is_preserved():
    nested = AstroConfig(beta=0.5, iterations=4)

    config = GPTQConfig(bits=3, group_size=-1, astro=nested)

    assert config.astro is nested


def test_astro_rejects_unknown_shape():
    with pytest.raises(ValueError, match="`astro` must be an AstroConfig, dict, boolean, or None"):
        GPTQConfig(bits=4, astro="paper")


def test_astro_serializes_every_option_into_meta_and_reloads():
    nested = AstroConfig(
        beta=0.37,
        iterations=11,
        solver="rtn",
        dtype="float64",
        device="cpu",
    )
    config = GPTQConfig(bits=4, group_size=128, astro=nested)

    payload = config.to_dict()["meta"]["astro"]
    assert payload == nested.meta_payload()

    restored = _json_round_trip(config)
    assert isinstance(restored, GPTQConfig)
    assert restored.astro == nested


def test_astro_absent_from_meta_when_disabled():
    payload = GPTQConfig(bits=4, group_size=128, astro=None).to_dict()

    assert "astro" not in payload["meta"]


def test_astro_meta_payload_renders_device_as_text():
    nested = AstroConfig(device=torch.device("cpu"))

    assert nested.meta_payload()["device"] == "cpu"


def test_astro_writer_stamps_meta_and_reloads():
    from gptqmodel.models.writer import _stamp_save_meta

    nested = AstroConfig(beta=0.21, iterations=9, device="cpu")
    config = GPTQConfig(bits=4, group_size=128, astro=nested)
    _stamp_save_meta(config)

    assert config.meta["astro"] == nested.meta_payload()
    restored = _json_round_trip(config)
    assert restored.astro == nested


def test_astro_config_is_exported_from_public_packages():
    from gptqmodel import AstroConfig as PublicAstroConfig
    from gptqmodel.quantization import AstroConfig as QuantizationAstroConfig

    assert PublicAstroConfig is AstroConfig
    assert QuantizationAstroConfig is AstroConfig


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"beta": -0.1}, "non-negative"),
        ({"beta": float("nan")}, "finite"),
        ({"beta": float("inf")}, "finite"),
        ({"beta": True}, "number"),
        ({"iterations": 0}, "integer >= 1"),
        ({"iterations": 1.5}, "integer >= 1"),
        ({"iterations": True}, "integer >= 1"),
        ({"solver": "awq"}, "`gptq` or `rtn`"),
        ({"dtype": "float16"}, "`float32` or `float64`"),
        ({"device": ""}, "non-empty"),
        ({"device": 1}, "string or torch.device"),
    ],
    ids=[
        "negative-beta",
        "nan-beta",
        "inf-beta",
        "bool-beta",
        "zero-iterations",
        "float-iterations",
        "bool-iterations",
        "unknown-solver",
        "dtype",
        "empty-device",
        "invalid-device",
    ],
)
def test_astro_option_validation(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        AstroConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"gptaq": GPTAQConfig()}, "gptaq"),
        ({"qep": QEPConfig()}, "qep"),
        ({"lpcd": LPCDConfig()}, "lpcd"),
        ({"foem": FOEMConfig()}, "foem"),
        ({"g2ptq": G2PTQConfig()}, "g2ptq"),
        ({"jointq": JointQConfig()}, "jointq"),
        ({"magr": MagRConfig()}, "magr"),
        ({"qronos": QronosConfig()}, "qronos"),
        ({"rescomp": ResCompConfig()}, "rescomp"),
        ({"drq": DRQConfig()}, "drq"),
        ({"feed": FeedConfig(tau=None)}, "feed"),
        ({"gsq": GSQConfig(enabled=True)}, "GSQ"),
        ({"mock_quantization": True}, "mock"),
        ({"moequant": MoEQuantConfig()}, "moequant"),
    ],
    ids=[
        "gptaq",
        "qep",
        "lpcd",
        "foem",
        "g2ptq",
        "jointq",
        "magr",
        "qronos",
        "rescomp",
        "drq",
        "feed",
        "gsq",
        "mock",
        "moequant",
    ],
)
def test_astro_rejects_incompatible_solver_options(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        GPTQConfig(bits=4, group_size=128, astro=AstroConfig(), **kwargs)


@pytest.mark.parametrize(
    "cls",
    [
        ADMMQConfig,
        QuantEaseConfig,
        SignRoundConfig,
        VQRoundConfig,
        TSGOConfig,
        TesseraQConfig,
        OstQuantConfig,
        KronQConfig,
        CDQuantConfig,
        OWQConfig,
        RPTQConfig,
        ReCastConfig,
        GPTVQConfig,
        OmniQuantConfig,
        TWLAConfig,
    ],
    ids=lambda cls: cls.__name__,
)
def test_non_gptq_gptq_config_subclasses_reject_astro(cls):
    with pytest.raises(ValueError, match="astro"):
        cls(astro=AstroConfig())


LAYER = "model.layers.0.self_attn.v_proj"


def test_astro_dynamic_override_is_normalized_by_the_processor():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        astro=AstroConfig(),
        dynamic={LAYER: {"astro": {"beta": 0.15, "iterations": 3}}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    assert isinstance(clone.astro, AstroConfig)
    assert clone.astro.beta == pytest.approx(0.15)
    assert clone.astro.iterations == 3


@pytest.mark.parametrize("value", [True, False, None])
def test_astro_dynamic_override_accepts_switches(value):
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        astro=AstroConfig(),
        dynamic={LAYER: {"astro": value}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    if value:
        assert isinstance(clone.astro, AstroConfig)
    else:
        assert clone.astro is None


def test_astro_dynamic_override_enables_one_module_only():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        dynamic={LAYER: {"astro": True}},
    )

    assert config.astro is None
    assert isinstance(clone_gptq_config_for_module(config, LAYER).astro, AstroConfig)
    assert clone_gptq_config_for_module(config, "model.layers.0.mlp.down_proj").astro is None


def test_astros_dynamic_override_is_revalidated():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        astro=AstroConfig(solver="rtn"),
        dynamic={LAYER: {"desc_act": True}},
    )

    with pytest.raises(ValueError, match="desc_act"):
        clone_gptq_config_for_module(config, LAYER)


def test_astro_and_magr_are_mutually_exclusive_in_dynamic_overrides():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    with_astro = GPTQConfig(
        bits=4,
        group_size=128,
        astro=AstroConfig(),
        dynamic={LAYER: {"magr": True}},
    )
    with pytest.raises(ValueError, match="astro|magr"):
        clone_gptq_config_for_module(with_astro, LAYER)

    with_magr = GPTQConfig(
        bits=4,
        group_size=128,
        magr=MagRConfig(),
        dynamic={LAYER: {"astro": True}},
    )
    with pytest.raises(ValueError, match="astro|magr"):
        clone_gptq_config_for_module(with_magr, LAYER)


def test_astros_dynamic_override_serializes():
    config = GPTQConfig(
        bits=4,
        group_size=128,
        astro=AstroConfig(),
        dynamic={LAYER: {"astro": {"beta": 0.15}}},
    )

    payload = config.to_dict()

    assert payload["dynamic"] == {LAYER: {"astro": {"beta": 0.15}}}
    assert _json_round_trip(config).dynamic == payload["dynamic"]
