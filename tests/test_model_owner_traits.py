# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.runtime.model_base import ModelBase
from gptqmodel.models.ports.runtime.owner_traits import InitializationTraits
from gptqmodel_torch.init_state import mark_initialized


def test_null_outer_embedding_does_not_shadow_nested_replacement():
    wrapper = ModelBase(LlamaConfig())
    wrapper.token_embedding = None
    wrapper.model = nn.Module()
    wrapper.model.token_embedding = nn.Embedding(4, 8)
    assert wrapper.get_input_embeddings() is wrapper.model.token_embedding
    replacement = nn.Module()
    replacement.register_buffer("packed", torch.ones(4, 8))
    wrapper.set_input_embeddings(replacement)
    assert wrapper.token_embedding is None
    assert wrapper.get_input_embeddings() is wrapper.model.token_embedding is replacement


def test_declared_owner_survives_aliases_and_decoder_replacement():
    wrapper = ModelBase(LlamaConfig())
    wrapper.input_embedding_path = "decoder.lookup"
    wrapper.token_embedding = unrelated = nn.Embedding(4, 8)
    for _ in range(2):
        wrapper.decoder = nn.Module()
        wrapper.decoder.lookup = nn.Embedding(2, 4)
        updated = nn.Embedding(3, 4)
        wrapper.set_input_embeddings(updated)
        assert wrapper.get_input_embeddings() is wrapper.decoder.lookup is updated
        assert wrapper.token_embedding is unrelated
    wrapper.input_embedding_path = "decoder.missing"
    with pytest.raises(ValueError, match="Unknown input embedding"):
        wrapper.set_input_embeddings(updated)


def test_explicit_owner_scale_precedes_legacy_fields_and_preserves_loaded_bias():
    wrapper = ModelBase(LlamaConfig(initializer_range=0.0, init_std=0.6))
    assert InitializationTraits.from_config(wrapper.config).std == 0.02
    wrapper.initialization_traits = InitializationTraits(0.0)
    layer = nn.Linear(8, 8)
    mark_initialized(layer.bias)
    before = layer.bias.detach().clone()
    wrapper._init_weights(layer)
    assert not layer.weight.count_nonzero()
    assert torch.equal(layer.bias, before)
    with pytest.raises(ValueError):
        InitializationTraits(-0.1)


@pytest.mark.parametrize("version, expected", [("4.5", "<think>\n\n</think>\n\n"), ("2.6", "")])
def test_streaming_prefix_survives_decoder_alias_and_serialization(version, expected):
    from gptqmodel.models.ports.minicpm_o.modeling_minicpmo import MiniCPMO
    from tests.test_minicpm_o_local_port import tiny_config

    config = tiny_config(version=version)
    assert config.disabled_thinking_prefix == expected
    config.disabled_thinking_prefix = "<empty>"
    restored = type(config).from_dict(config.to_dict())
    assert restored.disabled_thinking_prefix == "<empty>"
    if version == "4.5":
        model = MiniCPMO(restored)
        model.llm = nn.Identity()
        start = "<|im_end|>\n<|im_start|>assistant\n"
        assert model._streaming_prompt(False, True) == start + "<empty><|tts_bos|>"
        assert model._streaming_prompt(True, False) == start


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_bound_token_table_replacement_and_retying(family):
    if family == "llama":
        from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig as Config
        from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM as Head
    else:
        from gptqmodel.models.ports.native.qwen3.configuration_qwen3 import Qwen3Config as Config
        from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3ForCausalLM as Head

    model = Head(Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                        num_attention_heads=2, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True))
    model.token_embedding = nn.Embedding(32, 16)
    replacement = nn.Embedding(32, 16)
    model.set_input_embeddings(replacement)
    model.tie_weights()
    assert model.get_input_embeddings() is model.model.token_embedding is replacement
    assert model.lm_head.weight is replacement.weight
