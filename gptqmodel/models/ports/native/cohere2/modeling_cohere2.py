# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Command R decoder with alternating global and sliding-window attention."""

import torch

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...residual_paths import lpcd_gqa, lpcd_residual_paths, parallel_residual_paths
from ...runtime import (
    BaseModelOutputWithPast,
    DynamicCache,
    GradientCheckpointingLayer,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
)
from ..cohere.modeling_cohere import (
    CohereAttn,
    CohereForCausalLM,
    CohereLayerNorm,
    CohereMLP,
    CohereModel,
    CohereModelBase,
    CohereRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attn_forward,
    repeat_kv,
    rotate_half,
)
from .configuration_cohere2 import Cohere2Config


class Cohere2RotaryEmbedding(CohereRotaryEmbedding):
    pass


class Cohere2LayerNorm(CohereLayerNorm):
    pass


class Cohere2MLP(CohereMLP):
    pass


class Cohere2Attn(CohereAttn):
    _supports_qk_norm = False
    force_rope = False

    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

    @lpcd_gqa(interleaved=True, rotary_enabled=lambda module: module.sliding_window is not None or module.force_rope)
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if self.sliding_window is None and not self.force_rope:
            position_embeddings = None
        return super().forward(
            hidden_states, position_embeddings, attention_mask, cache, sliding_window=self.sliding_window, **kwargs
        )


class Cohere2DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Cohere2Attn(config, layer_idx)
        self.mlp = Cohere2MLP(config)
        self.input_layernorm = Cohere2LayerNorm(config.hidden_size, config.layer_norm_eps)

    @lpcd_residual_paths(parallel_residual_paths)
    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, use_cache=False, **kwargs
    ):
        x = self.input_layernorm(hidden_states)
        attn, _ = self.self_attn(
            x, position_embeddings=position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs
        )
        return hidden_states + attn + self.mlp(x)


class Cohere2ModelBase(CohereModelBase):
    config_class = Cohere2Config
    no_split_modules = ["Cohere2DecoderLayer"]
    _can_record_outputs = {"hidden_states": Cohere2DecoderLayer, "attentions": Cohere2Attn}


class Cohere2Model(CohereModel, Cohere2ModelBase):
    config_class = Cohere2Config
    decoder_class = Cohere2DecoderLayer
    norm_class = Cohere2LayerNorm
    rotary_class = Cohere2RotaryEmbedding
    output_class = BaseModelOutputWithPast

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds.")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if cache is None and use_cache:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (offset + torch.arange(x.size(1), device=x.device))[None, :]
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {
                kind: builders[kind](self.config, x, attention_mask, cache, position_ids)
                for kind in set(self.config.layer_types)
            }
        rotary = self.rotary_emb(x, position_ids)
        for layer, kind in zip(self.layers, self.config.layer_types):
            x = layer(
                x,
                position_embeddings=rotary,
                attention_mask=masks[kind],
                cache=cache,
                use_cache=use_cache,
                position_ids=position_ids,
                **kwargs,
            )
        return self.output_class(last_hidden_state=self.norm(x), cache=cache)


class Cohere2ForCausalLM(CohereForCausalLM, Cohere2ModelBase):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Cohere2Config
    decoder_model_class = Cohere2Model


__all__ = ["Cohere2ForCausalLM", "Cohere2Model", "Cohere2ModelBase"]
