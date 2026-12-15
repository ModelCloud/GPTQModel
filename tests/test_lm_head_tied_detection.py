# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A tied head is tied even when the checkpoint stores `lm_head.weight`."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.quantization.rotation.rotation import fuse_layer_norms
from gptqmodel.utils.model import untie_word_embeddings
from gptqmodel.utils.tied_weights import (
    retie_tied_weights,
    snapshot_materialized_tied_weights,
    tied_weights_keys,
)


class _TiedModel(nn.Module):
    def __init__(self, *, tie_word_embeddings: bool, declared: bool):
        super().__init__()
        self.config = types.SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
        self.embed_tokens = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)
        if declared:
            self._tied_weights_keys = ["lm_head.weight"]
        else:
            self._tied_weights_keys = []

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, module):
        self.lm_head = module


def _looper(model, *, checkpoint_has_head: bool):
    looper = object.__new__(ModuleLooper)
    looper.gptq_model = types.SimpleNamespace(
        model=model,
        lm_head="lm_head",
        checkpoint_source=types.SimpleNamespace(
            has_checkpoint_tensor=lambda **_kwargs: checkpoint_has_head
        ),
    )
    return looper


def _meta_head(model):
    model.lm_head.weight = nn.Parameter(torch.empty(8, 4, device="meta"))


def test_declared_tied_head_is_rejected_even_when_checkpoint_stores_it():
    model = _TiedModel(tie_word_embeddings=True, declared=True)
    _meta_head(model)
    # Qwen3 checkpoints contain `lm_head.weight` even though the head is tied.
    assert ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_declared_tied_head_without_checkpoint_tensor_is_rejected():
    model = _TiedModel(tie_word_embeddings=True, declared=True)
    _meta_head(model)
    assert ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=False))


def test_untied_config_keeps_an_independent_head_quantizable():
    model = _TiedModel(tie_word_embeddings=False, declared=True)
    _meta_head(model)
    assert not ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_materialized_shared_parameter_is_detected_without_declaration():
    model = _TiedModel(tie_word_embeddings=True, declared=False)
    model.lm_head.weight = model.embed_tokens.weight
    assert ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_nested_text_config_does_not_imply_tied_embeddings():
    """A nested text_config flag is not proof of the loaded storage (#4369)."""

    model = _TiedModel(tie_word_embeddings=False, declared=True)
    model.config.text_config = types.SimpleNamespace(tie_word_embeddings=True)
    _meta_head(model)
    assert not ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_nested_text_config_with_independent_materialized_embeddings_is_untied():
    """Qwen3-VL keeps independent input/output embeddings despite text_config."""

    model = _TiedModel(tie_word_embeddings=False, declared=True)
    model.config.text_config = types.SimpleNamespace(tie_word_embeddings=True)
    assert model.get_input_embeddings().weight is not model.get_output_embeddings().weight
    assert not ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_nested_text_config_does_not_hide_genuine_shared_storage():
    """Real sharing still wins over an untied root/nested config declaration."""

    model = _TiedModel(tie_word_embeddings=False, declared=True)
    model.config.text_config = types.SimpleNamespace(tie_word_embeddings=True)
    model.lm_head.weight = model.embed_tokens.weight
    assert ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_resolved_untied_snapshot_wins_over_a_shared_meta_placeholder():
    """A lazy shell shares one meta placeholder even for a distinct head.

    The checkpoint resolved the pair as untied (an empty snapshot); the shell's
    placeholder identity must not override that (#9667).
    """

    model = _TiedModel(tie_word_embeddings=True, declared=True)
    model.lm_head.weight = model.embed_tokens.weight
    model._gptqmodel_tied_weights_keys = {}

    assert not ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_resolved_tied_snapshot_wins_over_independent_storage():
    """A checkpoint that stores only the shared tensor stays tied."""

    model = _TiedModel(tie_word_embeddings=True, declared=True)
    model._gptqmodel_tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    assert ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def _tied_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    return LlamaForCausalLM(
        LlamaConfig(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
            vocab_size=64,
            tie_word_embeddings=True,
        )
    )


def test_untie_word_embeddings_clears_snapshot_so_retie_keeps_head_independent():
    model = _tied_llama()
    snapshot_materialized_tied_weights(model)
    assert tied_weights_keys(model) == {
        "lm_head.weight": "model.embed_tokens.weight"
    }

    untie_word_embeddings(model)

    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert tied_weights_keys(model) == {}
    assert model.all_tied_weights_keys == {}
    assert retie_tied_weights(model) is False
    assert model.lm_head.weight is not model.model.embed_tokens.weight


@pytest.mark.parametrize("configured_tie", [True, False])
def test_rotation_untie_clears_snapshot_so_retie_keeps_head_independent(configured_tie):
    model = _tied_llama()
    snapshot_materialized_tied_weights(model)
    model.config.tie_word_embeddings = configured_tie

    fuse_layer_norms(
        model,
        "model.norm",
        "model.layers",
        "lm_head",
        untie_output_head=True,
    )

    assert model.config.tie_word_embeddings is False
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert tied_weights_keys(model) == {}
    assert model.all_tied_weights_keys == {}
    assert retie_tied_weights(model) is False
    assert model.lm_head.weight is not model.model.embed_tokens.weight


def test_retie_respects_an_explicit_config_untie_with_a_stale_snapshot():
    model = _TiedModel(tie_word_embeddings=False, declared=True)
    model.lm_head.weight = nn.Parameter(model.embed_tokens.weight.detach().clone())
    model._gptqmodel_tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}
    model.all_tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    assert retie_tied_weights(model) is False
    assert model.lm_head.weight is not model.embed_tokens.weight


def test_untie_word_embeddings_splits_shared_storage_with_false_config():
    model = _TiedModel(tie_word_embeddings=False, declared=True)
    model.lm_head.weight = model.embed_tokens.weight
    model._gptqmodel_tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}
    expected = model.embed_tokens.weight.detach().clone()

    untie_word_embeddings(model)

    assert model.lm_head.weight is not model.embed_tokens.weight
    assert tied_weights_keys(model) == {}
    torch.testing.assert_close(model.lm_head.weight, expected, rtol=0, atol=0)


def test_untie_word_embeddings_preserves_distinct_head_with_true_config():
    model = _TiedModel(tie_word_embeddings=True, declared=True)
    model._gptqmodel_tied_weights_keys = {}
    original_head = model.lm_head

    untie_word_embeddings(model)

    assert model.config.tie_word_embeddings is False
    assert model.lm_head is original_head
