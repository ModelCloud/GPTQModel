# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Generic task heads reach their decoder through the registered child.

``GenericForSequenceClassification``, ``...TokenClassification`` and
``...QuestionAnswering`` register the decoder under the family's
``base_model_prefix`` and must read it back from the module tree. Falling back
to ``self`` would recurse forever, so the lookup is asserted directly.
"""

import pytest
import torch

from gptqmodel.models.ports.native.bloom.configuration_bloom import BloomConfig
from gptqmodel.models.ports.native.bloom.modeling_bloom import (
    BloomForQuestionAnswering,
    BloomForSequenceClassification,
    BloomForTokenClassification,
)


HEADS = (
    pytest.param(BloomForSequenceClassification, "logits", id="sequence"),
    pytest.param(BloomForTokenClassification, "logits", id="token"),
    pytest.param(BloomForQuestionAnswering, "start_logits", id="question-answering"),
)


@pytest.mark.parametrize(("head", "logits_field"), HEADS)
def test_task_head_resolves_the_registered_decoder(head, logits_field):
    config = BloomConfig(
        vocab_size=64, hidden_size=32, n_layer=2, n_head=4, num_labels=3, pad_token_id=0
    )
    model = head(config).eval()

    decoder = getattr(model, model.base_model_prefix)
    assert model.base_model is decoder
    assert model.base_model is not model

    # Forward must go through the registered child, not a copy or the head.
    calls = []
    forward = decoder.forward

    def counting_forward(*args, **kwargs):
        calls.append(1)
        return forward(*args, **kwargs)

    decoder.forward = counting_forward

    input_ids = torch.randint(1, 64, (2, 8))
    with torch.no_grad():
        output = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))

    assert calls
    assert torch.isfinite(getattr(output, logits_field)).all()
