# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Autoregressive stack for GPT decoders with absolute position embeddings."""
import torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs


class AbsoluteDecoder:
    """The caller supplies checkpoint-specific embedding and final normalization."""

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, token_type_ids=None,
                inputs_embeds=None, cache=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply input_ids or inputs_embeds.")
        embedding = self.get_input_embeddings()
        x = embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(offset, offset + x.shape[-2], device=x.device)[None]
        x = x * self.embed_scale + self.position_embedding(position_ids).to(x.dtype)
        if token_type_ids is not None:
            x = x + embedding(token_type_ids) * self.embed_scale
        x = self.dropout(x)
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=attention_mask, cache=cache)
        for block in self.h:
            x = block(x, attention_mask=mask, cache=cache, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.layernorm(x), cache=cache)
