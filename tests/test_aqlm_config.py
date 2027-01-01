# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AQLM config recipes, checkpoint metadata and official HF config parsing."""

from enum import IntEnum
from types import SimpleNamespace

import pytest

from gptqmodel.models.writer import hf_compat_warnings
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    AQLMConfig,
    QuantizeConfig,
)


@pytest.mark.parametrize(
    ("num_codebooks", "nbits", "group_size", "expected_bits"),
    [
        (1, 8, 8, 1),
        (2, 8, 8, 2),
        (1, 16, 8, 2),
        (2, 12, 8, 3),
        (2, 8, 16, 1),
        (1, 16, 16, 1),
    ],
)
def test_aqlm_config_derives_supported_rate(num_codebooks, nbits, group_size, expected_bits):
    config = AQLMConfig(
        num_codebooks=num_codebooks,
        nbits_per_codebook=nbits,
        in_group_size=group_size,
        bits=3,
        epochs=0,
        steps_per_epoch=0,
    )
    assert config.bits == expected_bits
    assert config.group_size == group_size
    assert config.method is METHOD.AQLM
    assert config.format is FORMAT.AQLM
    assert config.quant_linear_init_kwargs()["in_group_size"] == group_size
    assert config.quant_linear_init_kwargs()["nbits_per_codebook"] == nbits


class _CodebookWidth(IntEnum):
    SIGNED = 8
    PAIRED = 12


@pytest.mark.parametrize(("bits", "layout"), ((_CodebookWidth.SIGNED, "signed"), (_CodebookWidth.PAIRED, "paired12-v1")))
def test_aqlm_config_normalizes_integer_subclasses_for_the_codec(bits, layout):
    config = AQLMConfig(num_codebooks=2, nbits_per_codebook=bits, layout_version=layout)
    assert config.nbits_per_codebook == bits
    assert type(config.quant_linear_init_kwargs()["nbits_per_codebook"]) is int


@pytest.mark.parametrize("bits", (8.0, 8.9, "8", True))
def test_aqlm_config_rejects_non_integer_codebook_width(bits):
    with pytest.raises(TypeError, match="nbits_per_codebook"):
        AQLMConfig(num_codebooks=2, nbits_per_codebook=bits)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_codebooks": 2, "nbits_per_codebook": 16},
        {"num_codebooks": 1, "nbits_per_codebook": 12},
        {"num_codebooks": 4, "nbits_per_codebook": 8},
        {"num_codebooks": 2, "nbits_per_codebook": 12, "in_group_size": 16},
        {"num_codebooks": 1, "nbits_per_codebook": 8, "in_group_size": 16},
    ],
)
def test_aqlm_config_rejects_unsupported_recipes(kwargs):
    with pytest.raises(ValueError, match="AQLMConfig"):
        AQLMConfig(**kwargs)


@pytest.mark.parametrize("group_size", (1, 4, 32))
def test_aqlm_config_rejects_unsupported_group_size(group_size):
    with pytest.raises(ValueError, match="in_group_size"):
        AQLMConfig(in_group_size=group_size)


def test_aqlm_config_rejects_dynamic_overrides_and_unsupported_options():
    with pytest.raises(ValueError, match="dynamic overrides"):
        AQLMConfig(
            dynamic={"model.layers.0.self_attn.q_proj": {"num_codebooks": 1}},
        )

    with pytest.raises(ValueError, match="out_group_size"):
        AQLMConfig(out_group_size=2)
    with pytest.raises(ValueError, match="scale_nbits"):
        AQLMConfig(scale_nbits=4)
    with pytest.raises(ValueError, match="codebook_value_nbits"):
        AQLMConfig(codebook_value_nbits=8)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"beam_size": 0}, "beam_size"),
        ({"epochs": -1}, "epochs"),
        ({"optimizer_profile": "unknown"}, "optimizer_profile"),
        ({"amsgrad": "yes"}, "amsgrad"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"desc_act": True}, "desc_act"),
        ({"sym": False}, "sym"),
        ({"group_size": 16}, "group_size"),
    ],
)
def test_aqlm_config_rejects_invalid_solver_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        AQLMConfig(**kwargs)


def test_aqlm_reference_profile_selects_reference_optimizer():
    config = AQLMConfig(optimizer_profile="reference")
    assert config.beta1 == 0.0
    assert config.beta2 == 0.95
    assert config.amsgrad is True


def test_aqlm_defaults_match_official_hf_layout():
    config = AQLMConfig()
    assert config.num_codebooks == 1
    assert config.nbits_per_codebook == 16
    assert config.in_group_size == 8
    assert config.out_group_size == 1
    assert config.bits == 2


@pytest.mark.parametrize(
    ("payload", "expected_bits"),
    [
        (
            {
                "quant_method": "aqlm",
                "in_group_size": 8,
                "out_group_size": 1,
                "num_codebooks": 1,
                "nbits_per_codebook": 8,
                "linear_weights_not_to_quantize": ["lm_head.weight"],
            },
            1,
        ),
        (
            {
                "quant_method": "aqlm",
                "in_group_size": 8,
                "out_group_size": 1,
                "num_codebooks": 2,
                "nbits_per_codebook": 8,
                "linear_weights_not_to_quantize": ["lm_head.weight"],
            },
            2,
        ),
        (
            {
                "quant_method": "aqlm",
                "in_group_size": 8,
                "out_group_size": 1,
                "num_codebooks": 1,
                "nbits_per_codebook": 16,
                "linear_weights_not_to_quantize": ["lm_head.weight"],
            },
            2,
        ),
        (
            {
                "quant_method": "aqlm",
                "in_group_size": 8,
                "out_group_size": 1,
                "num_codebooks": 2,
                "nbits_per_codebook": 12,
                "linear_weights_not_to_quantize": ["lm_head.weight"],
            },
            3,
        ),
    ],
)
def test_official_hf_aqlm_config_payload_parses(payload, expected_bits):
    config = QuantizeConfig.from_quant_config(payload)
    assert isinstance(config, AQLMConfig)
    assert config.method is METHOD.AQLM
    assert config.format is FORMAT.AQLM
    assert config.bits == expected_bits
    assert config.group_size == payload["in_group_size"]
    assert config.desc_act is False
    assert config.sym is True
    assert config.resolve_module_config("lm_head").excluded is True
    assert config.resolve_module_config("model.layers.0.self_attn.q_proj").excluded is False


def test_official_hf_aqlm_payload_roundtrips_through_serialization():
    payload = {
        "quant_method": "aqlm",
        "in_group_size": 8,
        "out_group_size": 1,
        "num_codebooks": 2,
        "nbits_per_codebook": 8,
        "linear_weights_not_to_quantize": ["lm_head.weight"],
    }
    config = QuantizeConfig.from_quant_config(payload)
    restored = QuantizeConfig.from_quant_config(config.to_dict())
    assert isinstance(restored, AQLMConfig)
    assert restored.to_dict() == config.to_dict()


def test_official_hf_aqlm_payload_rejects_unsupported_recipe():
    payload = {
        "quant_method": "aqlm",
        "in_group_size": 8,
        "out_group_size": 1,
        "num_codebooks": 2,
        "nbits_per_codebook": 16,
    }
    with pytest.raises(ValueError, match="AQLMConfig"):
        QuantizeConfig.from_quant_config(payload)


def test_aqlm_save_warns_to_use_gptqmodel_loader():
    warnings = hf_compat_warnings(
        SimpleNamespace(method=METHOD.AQLM, lm_head=False),
        FORMAT.AQLM,
    )
    assert len(warnings) == 1
    assert "GPTQModel.load" in warnings[0]
    assert "AqlmHfQuantizer" in warnings[0]


def test_aqlm_paired12_layout_roundtrips_through_config_serialization():
    config = AQLMConfig(
        num_codebooks=2,
        nbits_per_codebook=12,
        in_group_size=8,
        layout_version="paired12-v1",
    )
    assert config.layout_version == "paired12-v1"
    assert config.quant_linear_init_kwargs()["layout_version"] == "paired12-v1"
    payload = config.to_dict()
    assert payload["layout_version"] == "paired12-v1"
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, AQLMConfig)
    assert restored.layout_version == "paired12-v1"
    assert restored.to_dict() == payload


def test_aqlm_config_defaults_to_signed_layout_and_rejects_invalid_layouts():
    config = AQLMConfig()
    assert config.layout_version == "signed"
    assert config.quant_linear_init_kwargs()["layout_version"] == "signed"

    with pytest.raises(ValueError, match="paired12"):
        AQLMConfig(
            num_codebooks=1,
            nbits_per_codebook=16,
            in_group_size=8,
            layout_version="paired12-v1",
        )
    with pytest.raises(ValueError, match="paired12"):
        AQLMConfig(
            num_codebooks=2,
            nbits_per_codebook=8,
            in_group_size=8,
            layout_version="paired12-v1",
        )
    with pytest.raises(ValueError, match="layout"):
        AQLMConfig(layout_version="unknown")
