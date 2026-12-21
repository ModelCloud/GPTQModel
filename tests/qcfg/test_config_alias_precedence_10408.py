# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Canonical quantize-config fields win over legacy aliases regardless of JSON key order."""

import json

import pytest

from gptqmodel.quantization.config import BitsAndBytesConfig, GPTQConfig, QuantizeConfig


_ALIAS_CASES = (
    (GPTQConfig, "bits", 4, "w_bit", 8),
    (GPTQConfig, "bits", 4, "wbits", 8),
    (GPTQConfig, "group_size", 128, "q_group_size", 32),
    (BitsAndBytesConfig, "block_size", 64, "bnb_block_size", 128),
    (BitsAndBytesConfig, "compress_statistics", True, "bnb_compress_statistics", False),
    (BitsAndBytesConfig, "format", "fp4", "bnb_quant_type", "nf4"),
)


def _payload(config_cls, canonical_key, canonical_value, alias_key):
    payload = config_cls(**{canonical_key: canonical_value}).to_dict()
    payload = {key: value for key, value in payload.items() if key.lower() != alias_key}
    payload[canonical_key] = canonical_value
    return payload


@pytest.mark.parametrize(
    ("config_cls", "canonical_key", "canonical_value", "alias_key", "alias_value"),
    _ALIAS_CASES,
    ids=lambda value: value.__name__ if isinstance(value, type) else str(value),
)
@pytest.mark.parametrize("order", ("alias_first", "canonical_first", "sorted"))
def test_canonical_field_wins_over_legacy_alias_regardless_of_key_order(
    tmp_path,
    config_cls,
    canonical_key,
    canonical_value,
    alias_key,
    alias_value,
    order,
):
    payload = _payload(config_cls, canonical_key, canonical_value, alias_key)
    if order == "alias_first":
        values = {alias_key: alias_value, **payload}
    elif order == "canonical_first":
        values = {**payload, alias_key: alias_value}
    else:
        values = dict(sorted({**payload, alias_key: alias_value}.items()))

    loaded = QuantizeConfig.from_quant_config(values)
    assert isinstance(loaded, config_cls)
    assert getattr(loaded, canonical_key) == canonical_value

    sidecar = tmp_path / "quantize_config.json"
    sidecar.write_text(json.dumps(values, indent=2), encoding="utf-8")
    loaded = QuantizeConfig.from_pretrained(str(tmp_path))
    assert isinstance(loaded, config_cls)
    assert getattr(loaded, canonical_key) == canonical_value


@pytest.mark.parametrize(
    ("config_cls", "canonical_key", "canonical_value", "alias_key", "alias_value"),
    _ALIAS_CASES,
    ids=lambda value: value.__name__ if isinstance(value, type) else str(value),
)
def test_legacy_alias_only_sidecar_still_loads(
    tmp_path,
    config_cls,
    canonical_key,
    canonical_value,
    alias_key,
    alias_value,
):
    payload = _payload(config_cls, canonical_key, canonical_value, alias_key)
    payload.pop(canonical_key)
    payload[alias_key] = alias_value

    loaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(loaded, config_cls)
    assert getattr(loaded, canonical_key) == alias_value

    sidecar = tmp_path / "quantize_config.json"
    sidecar.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    loaded = QuantizeConfig.from_pretrained(str(tmp_path))
    assert isinstance(loaded, config_cls)
    assert getattr(loaded, canonical_key) == alias_value
