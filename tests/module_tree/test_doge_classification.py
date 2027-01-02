# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.doge import DogeClassificationQModel, DogeQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.ports.doge import DogeConfig, DogeForSequenceClassification


def test_doge_task_selection():
    for architecture, definition in (
        ("DogeForCausalLM", DogeQModel),
        ("DogeForSequenceClassification", DogeClassificationQModel),
    ):
        config = DogeConfig(architectures=[architecture])
        assert select_model_definition("doge", config) is definition
        assert local_model_loader_for_config(config.to_dict()) is definition.loader


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.inference_mode()
def test_doge_pooling(attention):
    config = DogeConfig(
        hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
        num_hidden_layers=2, vocab_size=64, pad_token_id=0, num_labels=3, attn_implementation=attention,
    )
    model = DogeForSequenceClassification(config).eval()
    ids = torch.tensor([[2, 3, 1, 0, 0], [0, 4, 1, 3, 5]])
    labels = torch.tensor([2, 1])
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long()}
    features = model.model(**batch).last_hidden_state
    expected = model.score(features[[0, 1], [2, 4]])
    actual = model(**batch, labels=labels)
    torch.testing.assert_close(actual.logits, expected)
    torch.testing.assert_close(actual.loss, torch.nn.functional.cross_entropy(expected, labels))
