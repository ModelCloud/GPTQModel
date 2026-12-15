# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Runtime tie metadata updates for an explicitly untied output head."""

from __future__ import annotations

import types

import torch
import torch.nn as nn

from gptqmodel.utils.tied_weights import (
    clear_output_head_tie,
    lm_head_is_tied,
    lm_head_runtime_is_tied,
    restore_output_head_tie,
    retie_tied_weights,
    untie_output_head,
)


class _TiedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(tie_word_embeddings=True)
        self.embed_tokens = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self.extra = nn.Linear(4, 8, bias=False)
        self.extra.weight = self.embed_tokens.weight
        self._gptqmodel_tied_weights_keys = {
            "lm_head.weight": "embed_tokens.weight",
            "extra.weight": "embed_tokens.weight",
        }
        self.all_tied_weights_keys = dict(self._gptqmodel_tied_weights_keys)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


def test_untie_output_head_updates_tie_metadata_and_rolls_back():
    model = _TiedModel()
    original_weight = model.lm_head.weight
    original_snapshot = dict(model._gptqmodel_tied_weights_keys)
    original_all_tied = dict(model.all_tied_weights_keys)

    rollback = untie_output_head(model)

    assert model.lm_head.weight is not original_weight
    assert model.lm_head.weight is not model.embed_tokens.weight
    assert model.config.tie_word_embeddings is False
    assert model._gptqmodel_tied_weights_keys == {
        "extra.weight": "embed_tokens.weight"
    }
    assert model.all_tied_weights_keys == {
        "extra.weight": "embed_tokens.weight"
    }
    assert lm_head_is_tied(model) is False

    rollback()

    assert model.lm_head.weight is original_weight
    assert model.config.tie_word_embeddings is True
    assert model._gptqmodel_tied_weights_keys == original_snapshot
    assert model.all_tied_weights_keys == original_all_tied


def test_clear_and_restore_output_head_tie_preserves_other_pairs():
    model = _TiedModel()
    original_snapshot = dict(model._gptqmodel_tied_weights_keys)
    original_all_tied = dict(model.all_tied_weights_keys)

    state = clear_output_head_tie(model, "lm_head")
    assert model._gptqmodel_tied_weights_keys == {
        "extra.weight": "embed_tokens.weight"
    }
    assert model.all_tied_weights_keys == {
        "extra.weight": "embed_tokens.weight"
    }

    restore_output_head_tie(model, state)
    assert model._gptqmodel_tied_weights_keys == original_snapshot
    assert model.all_tied_weights_keys == original_all_tied


def test_lm_head_is_tied_prefers_runtime_storage_for_save():
    model = _TiedModel()
    model.lm_head.weight = nn.Parameter(model.embed_tokens.weight.detach().clone())

    assert lm_head_is_tied(model) is True
    assert lm_head_runtime_is_tied(model) is False
    assert lm_head_is_tied(model, prefer_runtime=True) is False


def test_lm_head_runtime_check_falls_back_to_snapshot_for_meta_weights():
    model = _TiedModel()
    model.lm_head.weight = nn.Parameter(torch.empty(8, 4, device="meta"))

    assert lm_head_runtime_is_tied(model) is None
    assert lm_head_is_tied(model, prefer_runtime=True) is True



def test_retie_after_untying_head_restores_other_pairs():
    model = _TiedModel()
    untie_output_head(model)
    untied_head = model.lm_head.weight
    model.embed_tokens.weight = nn.Parameter(torch.full_like(untied_head, 2.0))

    assert retie_tied_weights(model)

    assert model.extra.weight is model.embed_tokens.weight
    assert model.lm_head.weight is untied_head
