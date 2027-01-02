# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from ..residual_paths import lpcd_residual_paths, postnorm_residual_paths, sequential_residual_paths
from ..runtime import (
    BaseModelOutputWithPast,
    DynamicCache,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
)


class DenseDecoderForward:
    input_error = "Supply exactly one of input_ids and inputs_embeds"

    @property
    def draft_depth(self):
        """Number of decoder layers available for bounded draft forwards."""
        return len(self.layers)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, draft_layers=None, **kwargs):
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError(self.input_error)
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(hidden, position_ids)
        for index, layer in enumerate(self.layers):
            if index == draft_layers:
                break
            hidden = layer(hidden, attention_mask=mask, cache=cache, position_ids=position_ids,
                           position_embeddings=rotary, use_cache=use_cache, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class CausalMaskDecoderForward(DenseDecoderForward):
    input_error = "Specify exactly one of input_ids and inputs_embeds"


class CausalMaskDecoderForward528(DenseDecoderForward):
    input_error = "Supply exactly one of input_ids and inputs_embeds."


def layer_type_masks(layer_types, *args, **kwargs):
    """Construct just the attention masks the decoder consumes, including prefix overrides."""
    builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
    return {kind: builders[kind](*args, **kwargs) for kind in set(layer_types)}


class LayerTypeMaskDecoderForward:
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        states = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(states.size(1), device=states.device).unsqueeze(0) + offset
        masks = attention_mask
        if not isinstance(masks, dict):
            mask_args = (self.config, states, attention_mask, cache, position_ids)
            masks = layer_type_masks(self.config.layer_types, *mask_args)
        positions = self.rotary_emb(states, position_ids)
        for kind, layer in zip(self.config.layer_types, self.layers):
            states = layer(states, attention_mask=masks[kind], position_ids=position_ids, cache=cache,
                           use_cache=use_cache, position_embeddings=positions, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(states), cache=cache)


class PreNormDecoderForward:
    @lpcd_residual_paths(sequential_residual_paths)
    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None,
                use_cache=False, position_embeddings=None, **kwargs):
        update, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings=position_embeddings,
            attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs,
        )
        residual = hidden_states + update
        return residual + self.mlp(self.post_attn_layernorm(residual))


class PostNormDecoderForward:
    @lpcd_residual_paths(postnorm_residual_paths)
    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                position_embeddings=None, **kwargs):
        update, _ = self.self_attn(hidden_states, position_embeddings=position_embeddings,
                                   attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs)
        hidden_states = hidden_states + self.post_attn_layernorm(update)
        return hidden_states + self.post_feedforward_layernorm(self.mlp(hidden_states))
