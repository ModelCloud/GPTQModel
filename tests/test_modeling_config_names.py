# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from huggingface_hub.errors import StrictDataclassFieldValidationError

from gptqmodel.models.ports.moss_transcribe_diarize import MossTranscribeDiarizeAudioConfig
from gptqmodel.models.ports.native.bart.configuration_bart import BartConfig
from gptqmodel.models.ports.native.gpt2.configuration_gpt2 import GPT2Config
from gptqmodel.models.ports.native.lfm3.configuration_lfm3 import Lfm3Config
from gptqmodel.models.ports.native.llava.configuration_llava import LlavaConfig
from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
from gptqmodel.models.ports.native.voxtral.configuration_voxtral import VoxtralConfig


def test_model_geometry_precedes_family_normalization_and_round_trips(tmp_path):
    widths = {"hidden_size": 64, "intermediate_size": 128, "head_dim": 16}
    legacy = {"vocab_size": 96, "num_hidden_layers": 4}
    modern = {"vocab": 96, "layers_hidden": 4}
    original = Lfm3Config(**legacy, **widths)
    config = Lfm3Config(**modern, **widths)
    assert config.to_dict() == original.to_dict()
    assert modern.items() <= vars(config).items()
    assert legacy.keys().isdisjoint(vars(config))
    assert config.layer_types == ["conv", "conv", "full_attention", "conv"]
    config.save_pretrained(tmp_path)
    checkpoint = json.loads((tmp_path / "config.json").read_text())
    assert legacy.items() <= checkpoint.items() and widths.items() <= checkpoint.items()
    assert modern.keys().isdisjoint(checkpoint)
    assert Lfm3Config.from_pretrained(tmp_path).to_dict() == original.to_dict()

    # An old minimal checkpoint derives its schedule after applying a canonical loader override.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "lfm3", **legacy, **widths}))
    overridden = Lfm3Config.from_pretrained(tmp_path, layers_hidden=2)
    assert overridden.layers_hidden == len(overridden.layer_types) == 2


def test_family_aliases_mutation_and_constructor_conflicts():
    config = GPT2Config(layers_hidden=2)
    assert config.n_layer == config.layers_hidden == config.num_hidden_layers == 2
    config.num_hidden_layers = 3
    assert config.layers_hidden == config.n_layer == config.to_dict()["n_layer"] == 3
    for duplicate in ("num_hidden_layers", "n_layer"):
        with pytest.raises(ValueError, match="Conflicting"):
            GPT2Config(layers_hidden=2, **{duplicate: 3})
    with pytest.raises(StrictDataclassFieldValidationError):
        config.layers_hidden = "bad"


def test_nested_checkpoint_and_per_layer_names(tmp_path):
    composite = LlavaConfig(text_config={"model_type": "llama", "layers_hidden": 2, "vocab": 96})
    from transformers import LlamaConfig as FrameworkLlamaConfig

    foreign = FrameworkLlamaConfig(num_hidden_layers=3, vocab_size=128)
    assert LlavaConfig(text_config=foreign).text_config.layers_hidden == 3
    composite.save_pretrained(tmp_path)
    wire = json.loads((tmp_path / "config.json").read_text())["text_config"]
    assert wire["num_hidden_layers"] == 2 and wire["vocab_size"] == 96
    assert "layers_hidden" not in wire and "vocab" not in wire
    assert LlavaConfig.from_pretrained(tmp_path).text_config.layers_hidden == 2
    assert LlavaConfig.from_pretrained(tmp_path, text_config={"layers_hidden": 3}).text_config.layers_hidden == 3
    assert VoxtralConfig(text_config={"layers_hidden": 2, "vocab": 96}).text_config.layers_hidden == 2

    for field in ("vocab", "vocab_size"):
        config = Qwen2Config(layers_hidden=2, vocab=32)
        config.per_layer_config = {1: {field: 64}}
        with pytest.raises(RuntimeError, match="per-layer"):
            _ = config.vocab
        assert [part.vocab for part in config.per_layer_config] == [32, 64]
        assert config.to_dict()["per_layer_config"] == {"1": {"vocab_size": 64}}


def test_flat_encoder_decoder_config_projects_its_own_layer_count():
    config = BartConfig(encoder_layers=3, decoder_layers=2)
    assert config.layers_hidden == config.get_text_config(encoder=True).layers_hidden == 3
    assert config.get_text_config(decoder=True).layers_hidden == 2
    assert config.to_dict()["encoder_layers"] == 3 and config.to_dict()["decoder_layers"] == 2
    extended = MossTranscribeDiarizeAudioConfig(layers_hidden=2)
    assert extended.to_dict()["encoder_layers"] == 2
    assert "layers_hidden" not in extended.to_dict()
