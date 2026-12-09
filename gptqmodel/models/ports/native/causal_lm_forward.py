# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg


class IndexedCausalLMForward:
    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        output = self.model(
            input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            cache=cache, position_ids=position_ids, use_cache=use_cache, return_dict=True, **kwargs,
        )
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(output.last_hidden_state[:, selection])
        loss = None if labels is None else self.loss_function(
            logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs,
        )
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache,
                                      hidden_states=output.hidden_states, attentions=output.attentions)
