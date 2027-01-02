# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Flint decoder with learned attention sinks and optional shared feed-forward experts."""

import torch
from torch import nn

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.attention import eager_gqa
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.llama_layers import Float32GainRMSNorm
from gptqmodel_torch.mixtral import select_expert_scores
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    MoeCausalLMOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    merge_with_config_defaults,
)
from ...runtime import initialization as init
from ..gpt_oss.modeling_gpt_oss import GptOssModel
from ..llama.modeling_llama import LlamaAttn, LlamaRotaryEmbedding, apply_rotary_pos_emb, repeat_kv, rotate_half
from ..mixtral import modeling_mixtral as mixtral
from ..qwen3_moe import modeling_qwen3_moe as expert
from .configuration_flint import FlintConfig


load_balancing_loss_func = mixtral.load_balancing_loss_func


class FlintRMSNorm(Float32GainRMSNorm):
    pass


class FlintMLP(expert.Qwen3MoeMLP):
    pass


class FlintTopKRouter(expert.Qwen3MoeTopKRouter):
    def forward(self, hidden_states):
        device_type = hidden_states.device.type if isinstance(hidden_states.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            logits = nn.functional.linear(
                hidden_states.reshape(-1, self.hidden_dim).float(), self.weight.float()
            )
        weights, indices = select_expert_scores(logits.sigmoid(), None, self.top_k, normalize=self.norm_topk_prob)
        return logits, weights, indices


class FlintExperts(expert.Qwen3MoeExperts):
    pass


class FlintSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = FlintExperts(config)
        self.router = FlintTopKRouter(config)
        self.shared_expert = (
            FlintMLP(config, config.shared_expert_intermediate_size)
            if config.shared_expert_intermediate_size
            else None
        )

    def forward(self, hidden_states):
        tokens = hidden_states.flatten(0, 1)
        _, weights, indices = self.router(tokens)
        mixed = self.experts(tokens, indices, weights)
        if self.shared_expert is not None:
            mixed = mixed + self.shared_expert(tokens)
        return mixed.reshape_as(hidden_states)


def _eager_flint_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    return eager_gqa(
        query, key, value, attention_mask, scaling, module.kv_groups, dropout, module.training,
        sinks=module.sinks, causal=True, normalize_sink_weights=True, score_dtype=torch.float32,
        weight_dtype=value.dtype,
    )


class FlintAttn(LlamaAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.sinks = nn.Parameter(torch.empty(config.attn_heads))
        self.q_norm = FlintRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = FlintRMSNorm(self.head_dim, config.rms_norm_eps)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q = self.q_norm(self.q(hidden_states).reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states).reshape(shape)).transpose(1, 2)
        v = self.v(hidden_states).reshape(shape).transpose(1, 2)
        if self.sliding_window is not None:
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attend = self.config.attention_plan.kernel or _eager_flint_attn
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
        return self.out(out.flatten(2)), weights


class FlintDecoderLayer(mixtral.MixtralDecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = FlintAttn(config, layer_idx)
        sparse = (
            layer_idx not in config.mlp_only_layers
            and config.experts
            and (layer_idx + 1) % config.decoder_sparse_step == 0
        )
        self.mlp = FlintSparseMoeBlock(config) if sparse else FlintMLP(config)
        self.input_layernorm = FlintRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = FlintRMSNorm(config.hidden_size, config.rms_norm_eps)


class FlintModelBase(mixtral.MixtralModelBase):
    strict_fp32_patterns = ["router.weight", "sinks"]

    config_class = FlintConfig
    attn_features = mixtral.MixtralModelBase.attn_features - {FEATURE.ATTN_SDPA}
    no_split_modules = ["FlintDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(FlintTopKRouter, index=0),
        "hidden_states": FlintDecoderLayer,
        "attentions": FlintAttn,
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (FlintExperts, FlintTopKRouter)):
            for param in module.parameters(recurse=False):
                init.normal_(param, std=self.config.initializer_range)
        if isinstance(module, FlintAttn):
            init.normal_(module.sinks, std=self.config.initializer_range)


class FlintRotaryEmbedding(LlamaRotaryEmbedding):
    pass


class FlintModel(FlintModelBase, GptOssModel):
    layer_class = FlintDecoderLayer
    rotary_class = FlintRotaryEmbedding
    norm_class = FlintRMSNorm


class FlintForCausalLM(FlintModelBase, mixtral.MixtralForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = FlintModel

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
            self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab, **kwargs)
            if labels is not None
            else None
        )
        aux = (
            load_balancing_loss_func(
                out.router_logits, self.config.experts, self.config.experts_per_token, attention_mask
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


__all__ = ["FlintForCausalLM", "FlintModel", "FlintModelBase"]
