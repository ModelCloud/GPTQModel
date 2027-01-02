# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.execution_traits import Objective

from ..runtime import MaskedLMOutput, can_return_tuple
from . import ReformerLanguageModel


class ReformerForMaskedLM(ReformerLanguageModel):
    objective = Objective.MASKED_LM
    def __init__(self, config):
        if config.is_decoder:
            raise ValueError("Reformer masked language modeling requires is_decoder=False")
        super().__init__(config)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
                num_hashes=None, labels=None, **kwargs):
        encoded = self.reformer(
            input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds,
            num_hashes=num_hashes, use_cache=False,
        )
        logits = self.lm_head(encoded.last_hidden_state)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs)
        return MaskedLMOutput(logits=logits, loss=loss)
