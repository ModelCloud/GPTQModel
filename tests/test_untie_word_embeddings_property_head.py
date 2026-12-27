# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Untie clones property-backed output heads instead of shadowing ``lm_head``."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from gptqmodel.models.ports.biogpt import BioGptConfig, BioGptForCausalLM
from gptqmodel.models.ports.gpt_neox_japanese import (
    GPTNeoXJapaneseConfig,
    GPTNeoXJapaneseForCausalLM,
)
from gptqmodel.models.ports.native.llama.modeling_llama import (
    LlamaConfig,
    LlamaForCausalLM,
)
from gptqmodel.utils.model import untie_word_embeddings


pytestmark = [pytest.mark.cpu]

_IDS = torch.tensor([[1, 2, 3, 4]])


def _biogpt():
    config = BioGptConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        layers_hidden=1,
    )
    return BioGptForCausalLM(config).eval()


def _gpt_neox_japanese():
    config = GPTNeoXJapaneseConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_multiple_size=2,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    return GPTNeoXJapaneseForCausalLM(config).eval()


def _llama():
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    return LlamaForCausalLM(config).eval()


@pytest.mark.parametrize(
    ("build", "head_attr"),
    [
        pytest.param(_biogpt, "output_projection", id="biogpt"),
        pytest.param(_gpt_neox_japanese, "embed_out", id="gpt-neox-japanese"),
    ],
)
def test_set_output_embeddings_replaces_property_backed_head(build, head_attr):
    model = build()
    old_head = model.get_output_embeddings()
    old_head.node_name = "lm_head"
    old_head.node_path = ".text.lm_head"
    replacement = nn.Linear(old_head.in_features, old_head.out_features, bias=False)
    with torch.no_grad():
        replacement.weight.copy_(old_head.weight)

    model.set_output_embeddings(replacement)

    assert getattr(model, head_attr) is replacement
    assert model.get_output_embeddings() is replacement
    assert model.lm_head is replacement
    assert "lm_head" not in model._modules
    assert replacement.weight is not old_head.weight
    assert replacement.node_name == old_head.node_name
    assert replacement.node_path == old_head.node_path


@pytest.mark.parametrize(
    ("build", "head_attr"),
    [
        pytest.param(_biogpt, "output_projection", id="biogpt"),
        pytest.param(_gpt_neox_japanese, "embed_out", id="gpt-neox-japanese"),
        pytest.param(_llama, "lm_head", id="llama"),
    ],
)
def test_untie_word_embeddings_clones_head_without_shadowing(build, head_attr):
    torch.manual_seed(0)
    model = build()
    input_embeddings = model.get_input_embeddings()
    old_head = model.get_output_embeddings()
    if head_attr != "lm_head":
        old_head.node_name = "lm_head"
        old_head.node_path = ".text.lm_head"
    with torch.inference_mode():
        expected_logits = model(input_ids=_IDS).logits

    assert model.config.tie_word_embeddings is True
    assert old_head.weight.data_ptr() == input_embeddings.weight.data_ptr()

    untie_word_embeddings(model)

    new_head = model.get_output_embeddings()
    assert model.config.tie_word_embeddings is False
    assert new_head is getattr(model, head_attr)
    assert new_head is not old_head
    assert new_head.weight is not input_embeddings.weight
    assert new_head.weight.data_ptr() != input_embeddings.weight.data_ptr()
    assert torch.equal(new_head.weight, input_embeddings.weight)
    if head_attr != "lm_head":
        assert "lm_head" not in model._modules
        assert new_head.node_name == old_head.node_name
        assert new_head.node_path == old_head.node_path
    with torch.inference_mode():
        actual_logits = model(input_ids=_IDS).logits
    torch.testing.assert_close(actual_logits, expected_logits)
