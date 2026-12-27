# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A tied head is tied even when the checkpoint stores `lm_head.weight`."""

from __future__ import annotations

import types

import torch
import torch.nn as nn

from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.utils.tied_weights import lm_head_is_tied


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
    shared_meta = nn.Parameter(torch.empty(8, 4, device="meta"))
    model.embed_tokens.weight = shared_meta
    model.lm_head.weight = shared_meta
    model._gptqmodel_tied_weights_keys = {}

    assert model.lm_head.weight is model.embed_tokens.weight
    assert model.lm_head.weight.is_meta
    assert not ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_materialized_shared_storage_overrides_an_untied_snapshot():
    """Live materialized storage identity wins over an empty snapshot."""

    model = _TiedModel(tie_word_embeddings=True, declared=True)
    model.lm_head.weight = model.embed_tokens.weight
    model._gptqmodel_tied_weights_keys = {}

    assert not model.lm_head.weight.is_meta
    assert model.lm_head.weight.untyped_storage().data_ptr() == (
        model.embed_tokens.weight.untyped_storage().data_ptr()
    )
    assert ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_materialized_distinct_parameters_with_shared_storage_are_tied():
    """Storage identity, not parameter object identity, proves a live tie."""

    model = _TiedModel(tie_word_embeddings=True, declared=True)
    model.lm_head.weight = nn.Parameter(model.embed_tokens.weight.detach())
    model._gptqmodel_tied_weights_keys = {}

    assert model.lm_head.weight is not model.embed_tokens.weight
    assert model.lm_head.weight.untyped_storage().data_ptr() == (
        model.embed_tokens.weight.untyped_storage().data_ptr()
    )
    assert ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_materialized_alias_to_another_parameter_overrides_an_untied_snapshot():
    """A live parameter alias is authoritative even without input sharing."""

    model = _TiedModel(tie_word_embeddings=True, declared=True)
    other = nn.Embedding(8, 4)
    model.add_module("other", other)
    model.lm_head.weight = other.weight
    model._gptqmodel_tied_weights_keys = {}

    assert model.lm_head.weight is other.weight
    assert model.lm_head.weight is not model.embed_tokens.weight
    assert ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_materialized_independent_storage_with_untied_snapshot_stays_untied():
    """The untied snapshot remains valid when live storage is independent."""

    model = _TiedModel(tie_word_embeddings=True, declared=True)
    model._gptqmodel_tied_weights_keys = {}

    assert model.lm_head.weight is not model.embed_tokens.weight
    assert model.lm_head.weight.untyped_storage().data_ptr() != (
        model.embed_tokens.weight.untyped_storage().data_ptr()
    )
    assert not ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_resolved_tied_snapshot_wins_over_independent_storage():
    """A checkpoint that stores only the shared tensor stays tied."""

    model = _TiedModel(tie_word_embeddings=True, declared=True)
    model._gptqmodel_tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    assert ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_explicit_untie_overrides_stale_tied_snapshot():
    """Clearing the config flag and cloning the head unties the live model."""

    model = _TiedModel(tie_word_embeddings=False, declared=True)
    model._gptqmodel_tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    assert lm_head_is_tied(model) is False
    assert not ModuleLooper._lm_head_is_tied(_looper(model, checkpoint_has_head=True))


def test_explicit_untie_config_with_shared_storage_stays_tied():
    model = _TiedModel(tie_word_embeddings=False, declared=True)
    model.lm_head.weight = model.embed_tokens.weight
    model._gptqmodel_tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    assert lm_head_is_tied(model) is True
