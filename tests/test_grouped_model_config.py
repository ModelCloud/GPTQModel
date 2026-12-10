# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from huggingface_hub.errors import StrictDataclassFieldValidationError

from gptqmodel.models.ports.native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from gptqmodel.models.ports.qwen4.configuration_qwen4 import Qwen4TextConfig
from gptqmodel.models.ports.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig


@pytest.mark.parametrize("family", [Qwen4ExpTextConfig, Qwen4MoeTextConfig])
def test_qwen_ple_normalizes_before_construction_and_exports_flat_checkpoint(family, tmp_path):
    legacy = family(ple_layer_ids=[2, 1, 1], ple_embed_dim=64, eos_token_id=2)
    modern = family(ple={"layer_ids": [2, 1, 1], "embed_dim": 64}, eos_token_id=2)
    assert modern.ple.layer_ids == [1, 2]
    assert type(modern.ple) is family.PleConfig
    assert modern.to_dict() == legacy.to_dict()
    assert modern.to_diff_dict() == legacy.to_diff_dict()
    assert modern.ple.wire_fields.keys().isdisjoint(vars(modern))
    modern.save_pretrained(tmp_path)
    wire = json.loads((tmp_path / "config.json").read_text())
    assert "ple" not in wire and wire["ple_layer_ids"] == [1, 2]
    assert family.from_pretrained(tmp_path).ple == modern.ple
    override = family.from_pretrained(tmp_path, ple={"layer_ids": [], "embed_dim": 96})
    assert override.ple.layer_ids == []
    assert override.ple.embed_dim == 96
    assert override.number_of_conv_states == 1
    with pytest.raises(ValueError, match="Conflicting"):
        family(ple={"embed_dim": 64}, ple_embed_dim=32)


def test_qwen_ple_flat_mutation_replacement_and_heterogeneous_overrides():
    config = Qwen4ExpTextConfig(layers_hidden=2)
    config.ple_layer_ids.append(1)
    assert config.ple.layer_ids == [1]
    config.ple = {"embed_dim": 256, "seed": 7}
    assert config.ple_embed_dim == 256 and config.ple.seed == 7
    assert config.ple.layer_ids == [1]
    with pytest.raises(StrictDataclassFieldValidationError):
        config.ple = {"seed": 8, "embed_dim": "invalid"}
    assert config.ple.seed == 7
    config.per_layer_config = {1: {"ple": {"seed": 9}}}
    with pytest.raises(RuntimeError, match="per-layer"):
        _ = config.ple
    assert [part.ple.seed for part in config.per_layer_config] == [7, 9]
    assert config.to_dict()["per_layer_config"] == {"1": {"seed": 9}}


def test_dense_qwen_preserves_absent_checkpoint_fields():
    config = Qwen4TextConfig()
    assert not config.ple.layer_ids
    assert config.ple.wire_fields.keys().isdisjoint(config.to_dict())
    config.ple.layer_ids.append(2)
    assert config.to_dict()["ple_layer_ids"] == [2]
    config.engram_bits = None
    assert config.to_dict()["engram_bits"] is None
