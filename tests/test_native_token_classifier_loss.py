# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F

from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2ForTokenClassification


def test_token_classifier_accumulation_matches_full_batch_loss_and_gradient():
    config = Qwen2Config(vocab_size=17, hidden_size=16, num_hidden_layers=1, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=32, num_labels=3, classifier_dropout=0.0)
    torch.manual_seed(0)
    model = Qwen2ForTokenClassification(config).train()
    ids = torch.tensor([[5, 6, 7], [3, 4, 2]])
    labels = torch.tensor([[1, 2, -100], [0, -100, -100]])
    full_logits = model(ids, use_cache=False).logits
    expected = F.cross_entropy(full_logits.flatten(0, 1), labels.flatten())
    expected_grad, = torch.autograd.grad(expected, model.score.weight)

    count = labels.ne(-100).sum()
    chunks = [
        model(ids[i:i + 1], labels=labels[i:i + 1], num_items_in_batch=count, use_cache=False).loss
        for i in range(ids.size(0))
    ]
    actual = torch.stack(chunks).sum()
    actual_grad, = torch.autograd.grad(actual, model.score.weight)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)

