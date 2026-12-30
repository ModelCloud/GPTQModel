# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SliM-LLM configuration and checkpoint metadata contracts."""

from __future__ import annotations

import pytest

from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    QuantizeConfig,
    SlimLLMConfig,
    resolve_quant_format,
)


def test_default_config_and_format_resolution():
    cfg = SlimLLMConfig()
    assert cfg.method is METHOD.SLIM_LLM
    assert cfg.format is FORMAT.SLIM_LLM
    assert cfg.bits == 3
    assert cfg.group_size == 128
    assert cfg.desc_act is False
    assert cfg.sym is False
    assert cfg.use_sba is True
    assert cfg.use_sqc is True
    assert cfg.salience_weight == pytest.approx(1.0)
    assert cfg.tau_radius == pytest.approx(0.1)
    assert cfg.tau_steps == 50
    assert cfg.sba_tokens == 512
    assert cfg.layout_version == "slim-llm-v1"
    assert resolve_quant_format(FORMAT.SLIM_LLM, METHOD.SLIM_LLM) is FORMAT.SLIM_LLM
    assert cfg.supported_bit_widths() == (2, 3, 4)
    assert cfg.quant_linear_init_kwargs()["layout_version"] == "slim-llm-v1"


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_supported_base_widths(bits):
    assert SlimLLMConfig(bits=bits).bits == bits


@pytest.mark.parametrize("kwargs", [
    {"bits": 1},
    {"bits": 5},
    {"desc_act": True},
    {"sym": True},
    {"group_size": 0},
    {"group_size": -1},
    {"tau_steps": 0},
    {"tau_radius": -0.1},
    {"tau_radius": 1.0},
    {"salience_weight": -1.0},
    {"sba_tokens": 0},
    {"layout_version": "other"},
    {"mock_quantization": True},
])
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        SlimLLMConfig(**kwargs)


def test_dynamic_bits_override_and_serialization_roundtrip():
    cfg = SlimLLMConfig(
        bits=2,
        group_size=8,
        dynamic={r"+:.*\\.q$": {"bits": 4}},
        tau_steps=12,
        salience_weight=2.0,
    )
    payload = cfg.to_dict()
    assert payload["method"] == "slim_llm"
    assert payload["format"] == "slim_llm"
    assert payload["bits"] == 2
    assert payload["group_size"] == 8
    assert payload["tau_steps"] == 12
    assert payload["salience_weight"] == pytest.approx(2.0)
    assert payload["layout_version"] == "slim-llm-v1"
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, SlimLLMConfig)
    assert restored.bits == 2
    assert restored.group_size == 8
    assert restored.dynamic == cfg.dynamic


def test_dynamic_rejects_unknown_field():
    with pytest.raises(ValueError):
        SlimLLMConfig(dynamic={r"+:.*": {"layout_version": "other"}})
