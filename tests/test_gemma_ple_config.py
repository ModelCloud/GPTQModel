# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.native.gemma3n.configuration_gemma3n import Gemma3nTextConfig
from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4TextConfig
from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions
from gptqmodel_torch.gemma_ple_config import GemmaPleConfig


@pytest.mark.parametrize("config_type", [Gemma3nTextConfig, Gemma4TextConfig])
def test_text_config_ple(config_type, tmp_path):
    flat = {"vocab_size_per_layer_input": 96, "hidden_size_per_layer_input": 16}
    config = config_type(ple=config_type.PleConfig(vocab=96, embed_dim=16))
    assert config.to_dict() == config_type(**flat).to_dict()
    assert not flat.keys() & vars(config).keys()
    config.ple.embed_dim = 8
    config.vocab_size_per_layer_input = 64
    assert config.ple == GemmaPleConfig(64, 8)
    config.save_pretrained(tmp_path)
    assert config_type.from_pretrained(tmp_path).ple == config.ple
    with pytest.raises(ValueError, match="Conflicting"):
        config_type(ple={"embed_dim": 0}, hidden_size_per_layer_input=8)


@pytest.mark.parametrize("family", ["gemma3n", "gemma4"])
def test_nested_text_dimensions(family):
    source = {"model_type": family, "text_config": {"hidden_size_per_layer_input": 0}}
    config = model_dimensions(source)
    assert config["text_config"] == {"ple": GemmaPleConfig(embed_dim=0)}
    assert checkpoint_dimensions(config, source=source) == source
    config["text_config"]["ple"].vocab = 128
    assert checkpoint_dimensions(config, source=source)["text_config"]["vocab_size_per_layer_input"] == 128


@pytest.mark.parametrize("family", ["gemma4_unified_text", "diffusion_gemma_text"])
def test_text_without_ple(family):
    assert model_dimensions({"model_type": family}) == {"model_type": family}
