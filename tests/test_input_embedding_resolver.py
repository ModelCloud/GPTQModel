# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Legacy ``embeddings`` leaves resolve through the shared input-embedding lookup."""

import pytest
import torch
from torch import nn

from gptqmodel.models.ports.native.auto import NativePreTrainedModel
from gptqmodel.models.ports.native.clip.configuration_clip import CLIPTextConfig
from gptqmodel.models.ports.native.clip.modeling_clip import CLIPTextModel
from gptqmodel.models.ports.nemotron_h_puzzle import NemotronHPuzzleConfig, NemotronHPuzzleForCausalLM
from gptqmodel.models.ports.runtime import PreTrainedModel


def _tiny_puzzle_config() -> NemotronHPuzzleConfig:
    return NemotronHPuzzleConfig(
        vocab_size=32,
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        mamba_num_heads=4,
        mamba_head_dim=4,
        mamba_n_groups=2,
        ssm_state_size=3,
        mamba_chunk_size=4,
        n_routed_experts=4,
        n_group=1,
        topk_group=1,
        moe_latent_size=8,
        moe_shared_expert_intermediate_size=12,
        num_experts_per_tok=1,
        moe_intermediate_size=12,
        routed_scaling_factor=1.7,
        eos_token_id=None,
        block_configs=[{"block_type": "attention"}],
    )


def test_native_legacy_embeddings_leaf_lookup_and_replacement():
    model = NemotronHPuzzleForCausalLM(_tiny_puzzle_config()).eval()
    old = model.model.embeddings
    assert model.get_input_embeddings() is old
    assert model.model.get_input_embeddings() is old

    replacement = nn.Embedding(old.num_embeddings, old.embedding_dim)
    with torch.no_grad():
        replacement.weight.copy_(old.weight).add_(0.25)

    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        before = model(ids, use_cache=False).logits

    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.model.embeddings is replacement

    with torch.no_grad():
        actual = model(ids, use_cache=False).logits
        expected = model(inputs_embeds=replacement(ids), use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.allclose(before, actual)


def test_native_direct_legacy_embeddings_leaf():
    class LegacyNativeModel(NativePreTrainedModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.embeddings = nn.Embedding(8, 4)

    model = LegacyNativeModel()
    old = model.embeddings
    assert model.get_input_embeddings() is old

    replacement = nn.Embedding(8, 4)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.embeddings is replacement


def test_native_composite_embeddings_still_resolve_the_token_table():
    model = CLIPTextModel(
        CLIPTextConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=8,
            projection_dim=16,
        )
    ).eval()
    assert model.get_input_embeddings() is model.embeddings.token_embedding

    replacement = nn.Embedding(32, 16)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.embeddings.token_embedding is replacement


def test_runtime_legacy_embeddings_leaf_lookup_and_replacement():
    class LeafModel(PreTrainedModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.embeddings = nn.Embedding(8, 4)

    class WrapperModel(PreTrainedModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.model = LeafModel()

    for model in (LeafModel(), WrapperModel()):
        old = model.embeddings if isinstance(model, LeafModel) else model.model.embeddings
        assert model.get_input_embeddings() is old

        replacement = nn.Embedding(old.num_embeddings, old.embedding_dim)
        model.set_input_embeddings(replacement)
        assert model.get_input_embeddings() is replacement
        owner = model if isinstance(model, LeafModel) else model.model
        assert owner.embeddings is replacement


def test_runtime_composite_embeddings_still_resolve_the_token_table():
    class CompositeEmbeddings(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding = nn.Embedding(8, 4)

    class CompositeModel(PreTrainedModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.embeddings = CompositeEmbeddings()

    model = CompositeModel()
    assert model.get_input_embeddings() is model.embeddings.token_embedding

    replacement = nn.Embedding(8, 4)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.embeddings.token_embedding is replacement


def test_native_buffer_only_legacy_embeddings_leaf():
    class QuantizedEmbeddingLeaf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("codes", torch.zeros(8, 2, dtype=torch.uint8))

    class LegacyNativeModel(NativePreTrainedModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.embeddings = QuantizedEmbeddingLeaf()

    model = LegacyNativeModel()
    old = model.embeddings
    assert model.get_input_embeddings() is old

    replacement = QuantizedEmbeddingLeaf()
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.embeddings is replacement


def test_runtime_plain_module_owner_legacy_embeddings():
    class PlainOwner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.Embedding(8, 4)

    class WrapperModel(PreTrainedModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.model = PlainOwner()

    model = WrapperModel()
    old = model.model.embeddings
    assert model.get_input_embeddings() is old

    replacement = nn.Embedding(8, 4)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.model.embeddings is replacement


def test_runtime_buffer_only_legacy_embeddings_leaf():
    class QuantizedEmbeddingLeaf(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("codes", torch.zeros(8, 2, dtype=torch.uint8))

    class Model(PreTrainedModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.embeddings = QuantizedEmbeddingLeaf()

    model = Model()
    old = model.embeddings
    assert model.get_input_embeddings() is old

    replacement = QuantizedEmbeddingLeaf()
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.embeddings is replacement


def test_runtime_composite_embeddings_without_token_table_is_rejected():
    class CompositeEmbeddings(nn.Module):
        def __init__(self):
            super().__init__()
            self.position_embedding = nn.Embedding(8, 4)

    class CompositeModel(PreTrainedModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.embeddings = CompositeEmbeddings()

    model = CompositeModel()
    with pytest.raises(NotImplementedError):
        model.get_input_embeddings()
