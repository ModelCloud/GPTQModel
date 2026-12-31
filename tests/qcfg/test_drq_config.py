# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""DRQ is nested inside GPTQConfig and AWQConfig.

The option accepts the same shapes as the other nested solver options, stores
all of its settings under ``meta.drq``, reloads through both config factories,
and rejects configurations the DRQ refinement cannot honor.
"""

import json

import pytest

from gptqmodel.quantization.config import (
    FORMAT,
    ADMMQConfig,
    AWQConfig,
    DRQConfig,
    FOEMConfig,
    G2PTQConfig,
    GPTAQConfig,
    GPTQConfig,
    GSQConfig,
    GSQTrainingConfig,
    JointQConfig,
    LPCDConfig,
    MagRConfig,
    MoEQuantConfig,
    QEPConfig,
    QronosConfig,
    QuantizeConfig,
    ResCompConfig,
    clone_config_for_module,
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
        (True, DRQConfig()),
        (
            {"alpha": 0.25, "beta": 0.5, "rounds": 2, "shortlist": 4, "dtype": "float32"},
            DRQConfig(alpha=0.25, beta=0.5, rounds=2, shortlist=4, dtype="float32"),
        ),
    ],
    ids=["none", "false", "true", "dict"],
)
def test_drq_accepts_the_nested_shapes(config_cls, base_kwargs, value, expected):
    config = config_cls(**base_kwargs, drq=value)

    if expected is None:
        assert config.drq is None
    else:
        assert isinstance(config.drq, DRQConfig)
        assert config.drq == expected


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_drq_instance_is_preserved(config_cls, base_kwargs):
    nested = DRQConfig(alpha=0.5, rounds=4)

    config = config_cls(**base_kwargs, drq=nested)

    assert config.drq is nested


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_drq_rejects_unknown_shape(config_cls, base_kwargs):
    with pytest.raises(
        ValueError, match="`drq` must be a DRQConfig, dict, boolean, or None"
    ):
        config_cls(**base_kwargs, drq="paper")


def test_drq_config_defaults_and_meta_payload():
    config = DRQConfig()

    assert config.alpha == 0.3
    assert config.beta == 0.25
    assert config.rounds == 3
    assert config.search_size == 512
    assert config.check_size == 256
    assert config.shortlist == 8
    assert config.tolerance is None
    assert config.dtype == "float64"
    assert config.seed == 42
    assert config.meta_payload() == {
        "alpha": 0.3,
        "beta": 0.25,
        "rounds": 3,
        "search_size": 512,
        "check_size": 256,
        "shortlist": 8,
        "tolerance": None,
        "dtype": "float64",
        "seed": 42,
    }


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"alpha": -0.1}, "non-negative"),
        ({"alpha": float("nan")}, "finite"),
        ({"alpha": float("inf")}, "finite"),
        ({"alpha": True}, "number"),
        ({"beta": 0.0}, r"`beta` must be in \(0, 1\]"),
        ({"beta": 1.1}, r"`beta` must be in \(0, 1\]"),
        ({"beta": float("nan")}, "finite"),
        ({"rounds": 0}, "between 1 and 10"),
        ({"rounds": 11}, "between 1 and 10"),
        ({"rounds": True}, "between 1 and 10"),
        ({"rounds": 1.5}, "between 1 and 10"),
        ({"search_size": 0}, "between 1 and 1048576"),
        ({"search_size": 1048577}, "between 1 and 1048576"),
        ({"check_size": 0}, "between 1 and 1048576"),
        ({"check_size": 1048577}, "between 1 and 1048576"),
        ({"shortlist": 0}, "between 1 and 64"),
        ({"shortlist": 65}, "between 1 and 64"),
        ({"tolerance": -0.1}, "non-negative"),
        ({"tolerance": 1.0}, "less than 1"),
        ({"tolerance": float("nan")}, "finite"),
        ({"dtype": "float16"}, "`float32` or `float64`"),
        ({"seed": -1}, "must be an integer between"),
        ({"seed": True}, "must be an integer between"),
        ({"seed": 1.5}, "must be an integer between"),
        ({"seed": 1 << 64}, "must be an integer between"),
    ],
    ids=[
        "negative-alpha",
        "nan-alpha",
        "inf-alpha",
        "bool-alpha",
        "zero-beta",
        "large-beta",
        "nan-beta",
        "zero-rounds",
        "large-rounds",
        "bool-rounds",
        "float-rounds",
        "zero-search-size",
        "large-search-size",
        "zero-check-size",
        "large-check-size",
        "zero-shortlist",
        "large-shortlist",
        "negative-tolerance",
        "unit-tolerance",
        "nan-tolerance",
        "dtype",
        "negative-seed",
        "bool-seed",
        "float-seed",
        "oversized-seed",
    ],
)
def test_drq_option_validation(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        DRQConfig(**kwargs)


def test_drq_accepts_valid_boundary_values():
    lower = DRQConfig(
        alpha=0.0,
        beta=1.0,
        rounds=1,
        search_size=1,
        check_size=1,
        shortlist=1,
        tolerance=0.0,
        dtype="float32",
        seed=0,
    )
    upper = DRQConfig(
        alpha=0.0,
        beta=1.0,
        rounds=10,
        search_size=1 << 20,
        check_size=1 << 20,
        shortlist=64,
        tolerance=0.999,
        dtype="float64",
        seed=0,
    )

    assert lower.alpha == 0.0
    assert upper.rounds == 10


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_drq_serializes_into_meta_and_reloads(config_cls, base_kwargs):
    nested = DRQConfig(
        alpha=0.37,
        beta=0.4,
        rounds=5,
        search_size=256,
        check_size=128,
        shortlist=4,
        tolerance=0.05,
        dtype="float32",
        seed=7,
    )
    config = config_cls(**base_kwargs, drq=nested)

    payload = config.to_dict()
    assert payload["meta"]["drq"] == nested.meta_payload()

    restored = _json_round_trip(config)
    assert isinstance(restored, config_cls)
    assert restored.drq == nested

    restored_from = QuantizeConfig.from_quant_config(
        json.loads(json.dumps(payload))
    )
    assert isinstance(restored_from, config_cls)
    assert restored_from.drq == nested


@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_drq_absent_from_meta_when_disabled(config_cls, base_kwargs):
    payload = config_cls(**base_kwargs, drq=None).to_dict()

    assert "drq" not in payload["meta"]


@pytest.mark.parametrize("value,expected", [(True, DRQConfig()), (False, None)])
def test_from_quant_config_normalizes_legacy_bool_drq(value, expected):
    payload = GPTQConfig(bits=4, group_size=-1).to_dict()
    payload["meta"]["drq"] = value

    restored = GPTQConfig.from_quant_config(payload)
    if expected is None:
        assert restored.drq is None
    else:
        assert restored.drq == expected

    factory = QuantizeConfig.from_quant_config(json.loads(json.dumps(payload)))
    if expected is None:
        assert factory.drq is None
    else:
        assert factory.drq == expected

    from_factory = QuantizeConfig.from_quant_config(payload)
    if expected is None:
        assert from_factory.drq is None
    else:
        assert from_factory.drq == expected


@pytest.mark.parametrize(
    "method,config_cls",
    [("gptq", GPTQConfig), ("awq", AWQConfig)],
)
def test_quantize_config_factory_accepts_drq(method, config_cls):
    config = QuantizeConfig(
        method=method,
        bits=4,
        group_size=128,
        drq={"alpha": 0.2, "rounds": 2},
    )

    assert isinstance(config, config_cls)
    assert isinstance(config.drq, DRQConfig)
    assert config.drq.alpha == pytest.approx(0.2)
    assert config.drq.rounds == 2


@pytest.mark.parametrize("value", [{"alpha": -0.1}, "paper"])
@pytest.mark.parametrize("config_cls,base_kwargs", _config_pairs())
def test_dynamic_drq_rejects_invalid_nested_values(
    config_cls, base_kwargs, value
):
    with pytest.raises(ValueError, match="not a valid drq"):
        config_cls(**base_kwargs, dynamic={LAYER: {"drq": value}})


def test_gptq_drq_dynamic_override_is_normalized_by_processor():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        drq=DRQConfig(),
        dynamic={LAYER: {"drq": {"alpha": 0.15, "rounds": 2}}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    assert isinstance(clone.drq, DRQConfig)
    assert clone.drq.alpha == pytest.approx(0.15)
    assert clone.drq.rounds == 2
    assert clone.act_group_aware is True


@pytest.mark.parametrize(
    "value,expected",
    [
        (True, DRQConfig()),
        (False, None),
        (None, None),
    ],
    ids=["true", "false", "none"],
)
def test_gptq_drq_dynamic_override_accepts_switches(value, expected):
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        dynamic={LAYER: {"drq": value}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    if expected is None:
        assert clone.drq is None
    else:
        assert clone.drq == expected
        assert clone.act_group_aware is True


@pytest.mark.parametrize("value", [False, None])
def test_gptq_drq_dynamic_override_can_disable_run_level(value):
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        drq=DRQConfig(),
        dynamic={LAYER: {"drq": value}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    assert clone.drq is None


def test_gptq_drq_dynamic_override_revalidates_desc_act():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        desc_act=True,
        dynamic={LAYER: {"drq": True}},
    )

    with pytest.raises(ValueError, match="desc_act"):
        clone_gptq_config_for_module(config, LAYER)


def test_gptq_drq_dynamic_override_accepts_explicit_act_group_aware():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = GPTQConfig(
        bits=4,
        group_size=128,
        dynamic={LAYER: {"drq": True, "act_group_aware": True}},
    )

    clone = clone_gptq_config_for_module(config, LAYER)

    assert isinstance(clone.drq, DRQConfig)
    assert clone.act_group_aware is True


@pytest.mark.parametrize(
    "run_options, rule, message",
    [
        ({"bits": 8}, {"drq": True}, "2, 3, or 4"),
        ({"drq": True}, {"bits": 8}, "2, 3, or 4"),
        ({"gsq": GSQConfig(enabled=True)}, {"drq": True}, "GSQ"),
    ],
)
def test_awq_dynamic_drq_validates_effective_options(run_options, rule, message):
    with pytest.raises(ValueError, match=message):
        AWQConfig(group_size=128, dynamic={LAYER: rule}, **run_options)


def test_awq_dynamic_drq_rule_is_accepted_and_resolved():
    config = AWQConfig(
        bits=4,
        group_size=128,
        dynamic={LAYER: {"drq": {"alpha": 0.2, "rounds": 2}}},
    )

    resolved = config.resolve_module_config(LAYER)
    assert resolved.get("drq") == {"alpha": 0.2, "rounds": 2}

    clone = clone_config_for_module(config, LAYER)
    assert isinstance(clone.drq, DRQConfig)
    assert clone.drq.alpha == pytest.approx(0.2)
    assert clone.drq.rounds == 2


@pytest.mark.parametrize(
    "flag,fragment",
    [
        ("static_groups", "static_groups"),
        ("act_group_aware", "act_group_aware"),
        ("mock_quantization", "mock quantization"),
    ],
)
def test_awq_drq_dynamic_rule_rejects_unsupported_flags(flag, fragment):
    with pytest.raises(ValueError, match=fragment):
        AWQConfig(
            bits=4,
            group_size=128,
            drq=DRQConfig(),
            dynamic={LAYER: {flag: True}},
        )


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"gptaq": GPTAQConfig()}, "gptaq"),
        ({"qep": QEPConfig()}, "qep"),
        ({"lpcd": LPCDConfig()}, "lpcd"),
        ({"foem": FOEMConfig()}, "foem"),
        ({"rescomp": ResCompConfig()}, "rescomp"),
        ({"g2ptq": G2PTQConfig()}, "g2ptq"),
        ({"jointq": JointQConfig()}, "jointq"),
        ({"magr": MagRConfig()}, "magr"),
        ({"qronos": QronosConfig()}, "qronos"),
        ({"moequant": MoEQuantConfig()}, "moequant"),
        ({"gsq": GSQConfig(enabled=True)}, "GSQ"),
        ({"gsq_training": GSQTrainingConfig(enabled=True)}, "GSQ"),
        ({"mock_quantization": True}, "mock"),
        ({"activation": "w4afp8"}, "activation"),
        ({"desc_act": True}, "desc_act"),
        ({"static_groups": True}, "static_groups"),
    ],
    ids=[
        "gptaq",
        "qep",
        "lpcd",
        "foem",
        "rescomp",
        "g2ptq",
        "jointq",
        "magr",
        "qronos",
        "moequant",
        "gsq",
        "gsq-training",
        "mock",
        "activation",
        "desc-act",
        "static-groups",
    ],
)
def test_gptq_drq_rejects_incompatible_options(kwargs, fragment):
    options = {"bits": 4, "group_size": 128, "drq": DRQConfig()}
    options.update(kwargs)

    with pytest.raises(ValueError, match=fragment):
        GPTQConfig(**options)


@pytest.mark.parametrize("bits", [5, 8])
def test_gptq_drq_rejects_unsupported_bits(bits):
    with pytest.raises(ValueError, match="2, 3, or 4"):
        GPTQConfig(bits=bits, group_size=128, drq=DRQConfig())


@pytest.mark.parametrize(
    "format_value",
    [FORMAT.GPTQ_P, FORMAT.MARLIN, FORMAT.BITBLAS],
)
def test_gptq_drq_rejects_unsupported_formats(format_value):
    with pytest.raises(ValueError, match="FORMAT.GPTQ or FORMAT.GPTQ_V2"):
        GPTQConfig(
            bits=4,
            group_size=128,
            format=format_value,
            drq=DRQConfig(),
        )


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("format_value", [FORMAT.GPTQ, FORMAT.GPTQ_V2])
def test_gptq_drq_accepts_supported_bits_and_formats(bits, format_value):
    config = GPTQConfig(
        bits=bits,
        group_size=128,
        format=format_value,
        drq=DRQConfig(),
    )

    assert config.bits == bits
    assert config.format == format_value
    assert config.act_group_aware is True


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"desc_act": True}, "desc_act"),
        ({"activation": "w4afp8"}, "activation"),
        ({"gsq": GSQConfig(enabled=True)}, "GSQ"),
        (
            {"gsq_training": GSQTrainingConfig(enabled=True, initializer="awq")},
            "GSQ",
        ),
        ({"moequant": MoEQuantConfig()}, "moequant"),
        ({"bits": 8}, "2, 3, or 4"),
        (
            {"format": FORMAT.MARLIN},
            "GEMM, GEMV, GEMV_FAST, and LLM_AWQ",
        ),
        (
            {"format": FORMAT.BITBLAS},
            "GEMM, GEMV, GEMV_FAST, and LLM_AWQ",
        ),
    ],
    ids=[
        "desc-act",
        "activation",
        "gsq",
        "gsq-training",
        "moequant",
        "bits",
        "marlin",
        "bitblas",
    ],
)
def test_awq_drq_rejects_incompatible_options(kwargs, fragment):
    options = {"bits": 4, "group_size": 128, "drq": DRQConfig()}
    options.update(kwargs)

    with pytest.raises(ValueError, match=fragment):
        AWQConfig(**options)


@pytest.mark.parametrize(
    "bits,format_value",
    [(2, FORMAT.GEMM), (3, FORMAT.GEMM), (4, FORMAT.GEMM), (4, FORMAT.GEMV),
     (4, FORMAT.GEMV_FAST), (4, FORMAT.LLM_AWQ)],
)
def test_awq_drq_accepts_supported_bits_and_formats(bits, format_value):
    config = AWQConfig(
        bits=bits,
        group_size=128,
        format=format_value,
        drq=DRQConfig(),
    )

    assert config.bits == bits
    assert config.format == format_value


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("format_value", [FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ])
def test_awq_drq_rejects_non_w4_gemv_formats(bits, format_value):
    with pytest.raises(ValueError, match="requires 4-bit weights"):
        AWQConfig(bits=bits, group_size=128, format=format_value, drq=True)


def test_admmq_rejects_drq():
    with pytest.raises(ValueError, match="drq"):
        ADMMQConfig(bits=4, group_size=128, drq=DRQConfig())
