# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("family", [
    "llama",
    "mpt",
    "mistral",
    "axk2",
    "ministral3",
    "mixtral",
    "gpt_oss",
    "falcon",
    "bloom",
    "starcoder2",
    "stablelm",
    "smollm3",
    "seed_oss",
    "glm4",
    "glm",
    "exaone4",
    "apertus",
    "phi3",
    "phi",
    "qwen3_moe",
    "qwen3",
    "qwen2_moe",
    "qwen2",
    "helium",
    "gemma2",
    "gemma",
])
def test_token_classification_config_round_trip(family, tmp_path):
    spec = json.loads((Path(__file__).parent / "fixtures" / "ports" / "native_parity" / f"{family}.json").read_text())
    package = f"gptqmodel.models.ports.native.{family}"
    config_class = getattr(importlib.import_module(f"{package}.{spec['config_module']}"), spec["config_class"])
    model_name = spec["config_class"].removesuffix("Config") + "ForTokenClassification"
    model_class = getattr(importlib.import_module(f"{package}.modeling_{family}"), model_name)

    for overrides, expected in [
        ({"hidden_dropout": 0.25}, 0.25),
        ({"hidden_dropout": 0.25, "classifier_dropout": 0.0}, 0.0),
    ]:
        config = config_class.from_dict({**spec["config"], **overrides, "token_classification_bias": False})
        config.save_pretrained(tmp_path)
        restored = config_class.from_pretrained(tmp_path)
        assert restored.classifier_dropout == expected
        assert restored.token_classification_bias is False
        assert model_class(restored).dropout.p == expected

    config, unused = config_class.from_dict(
        {**spec["config"], "hidden_dropout": 0.4},
        hidden_dropout=0.2,
        classifier_dropout=None,
        unused_option=True,
        return_unused_kwargs=True,
    )
    assert unused == {"unused_option": True}
    assert model_class(config).dropout.p == 0.2
