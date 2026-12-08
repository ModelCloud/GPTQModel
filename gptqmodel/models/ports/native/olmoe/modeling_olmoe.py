# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OLMoE decoder with normalized query and key projections and sparse feed-forward layers."""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..llama.modeling_llama import LlamaAttention, LlamaRotaryEmbedding, apply_rotary_pos_emb, repeat_kv, rotate_half, eager_attention_forward
from ..mixtral import modeling_mixtral as mixtral
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter, Qwen3MoeMLP
from .configuration_olmoe import OlmoeConfig

load_balancing_loss_func = mixtral.load_balancing_loss_func


class OlmoeRMSNorm(mixtral.MixtralRMSNorm):
    pass


class OlmoeRotaryEmbedding(LlamaRotaryEmbedding):
    pass


class OlmoeMLP(Qwen3MoeMLP):
    pass


class OlmoeAttention(LlamaAttention):
    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx)
        self.q_norm = OlmoeRMSNorm(self.q_proj.out_features, config.rms_norm_eps)
        self.k_norm = OlmoeRMSNorm(self.k_proj.out_features, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        projections = [layer(hidden_states) for layer in (self.q_proj, self.k_proj, self.v_proj)]
        limit = self.config.clip_qkv
        if limit is not None:
            projections = [x.clamp(-limit, limit) for x in projections]
        q, k, v = projections
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q, k, v = [x.reshape(shape).transpose(1,2) for x in (self.q_norm(q), self.k_norm(k), v)]
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        out, weights = attend(self, q, k, v, attention_mask, scaling=self.scaling,
                              dropout=self.attention_dropout if self.training else 0., **kwargs)
        return self.o_proj(out.flatten(2)), weights


class OlmoeExperts(mixtral.MixtralExperts):
    pass


class OlmoeTopKRouter(Qwen3MoeTopKRouter):
    pass


class OlmoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = OlmoeTopKRouter(config)
        self.experts = OlmoeExperts(config)

    def forward(self, hidden_states):
        tokens = hidden_states.flatten(0, 1)
        _, weights, indices = self.gate(tokens)
        return self.experts(tokens, indices, weights).reshape_as(hidden_states)


class OlmoeDecoderLayer(mixtral.MixtralDecoderLayer):
    attention_class = OlmoeAttention
    mlp_class = OlmoeSparseMoeBlock
    norm_class = OlmoeRMSNorm


class OlmoePreTrainedModel(mixtral.MixtralPreTrainedModel):
    config_class = OlmoeConfig
    _no_split_modules = ["OlmoeDecoderLayer"]
    _can_record_outputs = {"hidden_states": OlmoeDecoderLayer, "attentions": OlmoeAttention,
                           "router_logits": OutputRecorder(OlmoeTopKRouter, index=0)}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, OlmoeTopKRouter):
            nn.init.normal_(module.weight, std=self.config.initializer_range)


class OlmoeModel(OlmoePreTrainedModel, mixtral.MixtralModel):
    layer_class = OlmoeDecoderLayer
    norm_class = OlmoeRMSNorm
    rotary_class = OlmoeRotaryEmbedding

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one text representation")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + offset)[None, :]
        mask = create_causal_mask(self.config, x, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(x, attention_mask=mask, position_ids=position_ids, cache=cache, use_cache=use_cache,
                      position_embeddings=rotary, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class OlmoeForCausalLM(OlmoePreTrainedModel, mixtral.MixtralForCausalLM):
    decoder_class = OlmoeModel
    forward = deprecate_kwarg("past_key_values", "5.28", new_name="cache")(mixtral.MixtralForCausalLM.forward)


__all__ = ["OlmoeForCausalLM", "OlmoeModel", "OlmoePreTrainedModel"]
