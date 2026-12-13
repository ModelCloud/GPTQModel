# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg

from gptqmodel_torch.router_loss import load_balancing_loss_func

from ..runtime import (
    CausalLMOutputWithCrossAttentions,
    CausalLMOutputWithPast,
    MoeCausalLMOutputWithPast,
    slice_logits_to_keep,
)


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


class RoutedCausalLMForward:
    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, output_router_logits=None, logits_to_keep=0, **kwargs):
        if output_router_logits is None:
            output_router_logits = self.config.output_router_logits
        output = self.model(output_router_logits=output_router_logits, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs) if labels is not None else None
        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(output.router_logits, self.num_experts, self.num_experts_per_tok, attention_mask)
            if loss is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, router_logits=output.router_logits, logits=logits, cache=output.cache,
                                      hidden_states=output.hidden_states, attentions=output.attentions)


class TransformerCausalLMForward:
    def _project_logits(self, hidden_states):
        return self.lm_head(hidden_states)

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        result = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self._project_logits(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)
        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=logits,
            cache=result.cache,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
        )


class SlicedCausalLMProjection:
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache, hidden_states=output.hidden_states,
                                      attentions=output.attentions)


class SlicedCausalLMForward(SlicedCausalLMProjection):
    forward = deprecate_kwarg("past_key_values", "5.30", new_name="cache")(SlicedCausalLMProjection.forward)


class SlicedCausalLMForward528(SlicedCausalLMProjection):
    forward = deprecate_kwarg("past_key_values", "5.28", new_name="cache")(SlicedCausalLMProjection.forward)
