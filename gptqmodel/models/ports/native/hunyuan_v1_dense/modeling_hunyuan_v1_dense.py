# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for HunYuanDenseV1 checkpoints."""

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import (
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from gptqmodel_torch.hunyuan_layers import hunyuan_position_qk

from ..auto import NativePreTrainedModel
from ..llama.modeling_llama import LlamaRMSNorm as HunYuanDenseV1RMSNorm
from ..llama.modeling_llama import LlamaRotaryEmbedding as HunYuanDenseV1RotaryEmbedding
from ..llama.modeling_llama import eager_attention_forward
from .configuration_hunyuan_v1_dense import HunYuanDenseV1Config


class HunYuanDenseV1MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        gate = self.act_fn(self.gate_proj(x))
        return self.down_proj(gate * self.up_proj(x))


class HunYuanDenseV1Attention(nn.Module):
    norm_class = HunYuanDenseV1RMSNorm

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        query_width = self.head_dim * config.num_attention_heads
        kv_width = self.head_dim * config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)
        self.query_layernorm = self.norm_class(self.head_dim, config.rms_norm_eps)
        self.key_layernorm = self.norm_class(self.head_dim, config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(linear):
            projected = linear(hidden_states)
            return projected.reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        rotations = tuple(table.unsqueeze(1) for table in position_embeddings)
        query, key = hunyuan_position_qk(
            project(self.q_proj), project(self.k_proj), rotations, self.query_layernorm, self.key_layernorm,
        )
        value = project(self.v_proj)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(context.reshape(batch, length, -1)), weights


class HunYuanDenseV1DecoderLayer(GradientCheckpointingLayer):
    attention_class = HunYuanDenseV1Attention
    mlp_class = HunYuanDenseV1MLP
    norm_class = HunYuanDenseV1RMSNorm

    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = self.attention_class(config, layer_idx)
        self.mlp = self.mlp_class(config)
        self.input_layernorm = self.norm_class(self.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = self.norm_class(self.hidden_size, config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        update, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        residual = hidden_states + update
        return residual + self.mlp(self.post_attention_layernorm(residual))


class HunYuanDenseV1PreTrainedModel(NativePreTrainedModel):
    config_class = HunYuanDenseV1Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["HunYuanDenseV1DecoderLayer"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": HunYuanDenseV1DecoderLayer, "attentions": HunYuanDenseV1Attention}


class HunYuanDenseV1Model(HunYuanDenseV1PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(self.vocab_size, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(HunYuanDenseV1DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = HunYuanDenseV1RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = HunYuanDenseV1RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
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
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(
                hidden,
                attention_mask=mask,
                cache=cache,
                position_ids=position_ids,
                position_embeddings=rotary,
                use_cache=use_cache,
                **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class HunYuanDenseV1ForCausalLM(HunYuanDenseV1PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = HunYuanDenseV1Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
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
        output = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(output.last_hidden_state[:, selection])
        loss = (
            None
            if labels is None
            else self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.vocab_size,
                **kwargs,
            )
        )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


class HunYuanDenseV1ForSequenceClassification(GenericForSequenceClassification, HunYuanDenseV1PreTrainedModel):
    def __init__(self, config):
        HunYuanDenseV1PreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = HunYuanDenseV1Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = [
    "HunYuanDenseV1Model",
    "HunYuanDenseV1ForCausalLM",
    "HunYuanDenseV1ForSequenceClassification",
    "HunYuanDenseV1PreTrainedModel",
]
