# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Flint decoder with learned attention sinks and optional shared feed-forward experts."""

import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.utils.deprecation import deprecate_kwarg

from gptqmodel_torch.attention import eager_gqa
from gptqmodel_torch.mixtral import select_expert_scores

from ..gpt_oss.modeling_gpt_oss import GptOssModel
from ..llama.modeling_llama import LlamaAttention, LlamaRotaryEmbedding, apply_rotary_pos_emb, repeat_kv, rotate_half
from ..qwen3_moe import modeling_qwen3_moe as expert
from ..mixtral import modeling_mixtral as mixtral
from .configuration_flint import FlintConfig

load_balancing_loss_func = mixtral.load_balancing_loss_func


class FlintRMSNorm(expert.Qwen3MoeRMSNorm):
    pass


class FlintMLP(expert.Qwen3MoeMLP):
    pass


class FlintTopKRouter(expert.Qwen3MoeTopKRouter):
    def forward(self, hidden_states):
        logits = nn.functional.linear(hidden_states.reshape(-1, self.hidden_dim).float(), self.weight.float())
        weights, indices = select_expert_scores(logits.sigmoid(), None, self.top_k, normalize=self.norm_topk_prob)
        return logits, weights, indices


class FlintExperts(expert.Qwen3MoeExperts):
    pass


class FlintSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = FlintExperts(config)
        self.gate = FlintTopKRouter(config)
        self.shared_expert = (
            FlintMLP(config, config.shared_expert_intermediate_size)
            if config.shared_expert_intermediate_size
            else None
        )

    def forward(self, hidden_states):
        tokens = hidden_states.flatten(0, 1)
        _, weights, indices = self.gate(tokens)
        mixed = self.experts(tokens, indices, weights)
        if self.shared_expert is not None:
            mixed = mixed + self.shared_expert(tokens)
        return mixed.reshape_as(hidden_states)


def _eager_flint_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    return eager_gqa(
        query, key, value, attention_mask, scaling, module.num_key_value_groups, dropout, module.training,
        sinks=module.sinks, causal=True, normalize_sink_weights=True, score_dtype=torch.float32,
    )


class FlintAttention(LlamaAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.sinks = nn.Parameter(torch.empty(config.num_attention_heads))
        self.q_norm = FlintRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = FlintRMSNorm(self.head_dim, config.rms_norm_eps)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).reshape(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(shape).transpose(1, 2)
        if self.sliding_window is not None:
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, _eager_flint_attention)
        out, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            s_aux=self.sinks,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        return self.o_proj(out.flatten(2)), weights


class FlintDecoderLayer(mixtral.MixtralDecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = FlintAttention(config, layer_idx)
        sparse = (
            layer_idx not in config.mlp_only_layers
            and config.num_experts
            and (layer_idx + 1) % config.decoder_sparse_step == 0
        )
        self.mlp = FlintSparseMoeBlock(config) if sparse else FlintMLP(config)
        self.input_layernorm = FlintRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = FlintRMSNorm(config.hidden_size, config.rms_norm_eps)


class FlintPreTrainedModel(mixtral.MixtralPreTrainedModel):
    _keep_in_fp32_modules_strict = ["gate.weight", "sinks"]

    config_class = FlintConfig
    _supports_sdpa = False
    _no_split_modules = ["FlintDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(FlintTopKRouter, index=0),
        "hidden_states": FlintDecoderLayer,
        "attentions": FlintAttention,
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (FlintExperts, FlintTopKRouter)):
            for param in module.parameters(recurse=False):
                nn.init.normal_(param, std=self.config.initializer_range)
        if isinstance(module, FlintAttention):
            nn.init.normal_(module.sinks, std=self.config.initializer_range)


class FlintRotaryEmbedding(LlamaRotaryEmbedding):
    pass


class FlintModel(FlintPreTrainedModel, GptOssModel):
    layer_class = FlintDecoderLayer
    rotary_class = FlintRotaryEmbedding
    norm_class = FlintRMSNorm


class FlintForCausalLM(FlintPreTrainedModel, mixtral.MixtralForCausalLM):
    decoder_class = FlintModel

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @can_return_tuple
    @merge_with_config_defaults
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_router_logits=None,
        logits_to_keep=0,
        **kwargs,
    ):
        out = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            return_dict=True,
            **kwargs,
        )
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, indices])
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)
            if labels is not None
            else None
        )
        aux = (
            load_balancing_loss_func(
                out.router_logits, self.config.num_experts, self.config.num_experts_per_tok, attention_mask
            )
            if output_router_logits
            else None
        )
        if loss is not None and aux is not None:
            loss = loss + self.config.router_aux_loss_coef * aux.to(loss.device)
        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            router_logits=out.router_logits,
        )


__all__ = ["FlintForCausalLM", "FlintModel", "FlintPreTrainedModel"]
