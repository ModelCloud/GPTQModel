# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for HunYuanMoEV1 checkpoints."""

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations.moe import use_experts_implementation
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import (
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.hunyuan_layers import hunyuan_route

from ..auto import NativePreTrainedModel
from ..hunyuan_v1_dense.modeling_hunyuan_v1_dense import HunYuanDenseV1Attention, HunYuanDenseV1MLP
from ..llama.modeling_llama import LlamaRMSNorm as HunYuanMoEV1RMSNorm
from ..llama.modeling_llama import LlamaRotaryEmbedding as HunYuanMoEV1RotaryEmbedding
from .configuration_hunyuan_v1_moe import HunYuanMoEV1Config


class HunYuanMoEV1MLP(HunYuanDenseV1MLP):
    pass


class HunYuanMoEV1Attention(HunYuanDenseV1Attention):
    norm_class = HunYuanMoEV1RMSNorm


@use_experts_implementation
class HunYuanMoEV1Experts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        output = torch.zeros_like(hidden_states)
        slots = top_k_index.transpose(0, 1)
        for expert in range(self.num_experts):
            rank, tokens = torch.where(slots == expert)
            if tokens.numel() == 0:
                continue
            gate, up = nn.functional.linear(hidden_states[tokens], self.gate_up_proj[expert]).chunk(2, dim=-1)
            update = nn.functional.linear(self.act_fn(gate) * up, self.down_proj[expert])
            weighted = update * top_k_weights[tokens, rank, None]
            output.index_add_(0, tokens, weighted.to(output.dtype))
        return output


class HunYuanMoEV1Gate(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.wg = nn.Linear(config.hidden_size, config.num_experts, bias=False, dtype=torch.float32)
        self.top_k = config.moe_topk[layer_idx] if isinstance(config.moe_topk, list) else config.moe_topk

    def forward(self, x):
        return hunyuan_route(self.wg, x, self.top_k)


class HunYuanMoEV1Moe(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.gate = HunYuanMoEV1Gate(config, layer_idx)
        self.experts = HunYuanMoEV1Experts(config)
        self.shared_mlp = HunYuanMoEV1MLP(config)

    def forward(self, hidden_states):
        tokens = hidden_states.flatten(0, -2)
        _, weights, indices = self.gate(tokens)
        routed = self.experts(tokens, indices, weights)
        return self.shared_mlp(hidden_states) + routed.reshape_as(hidden_states)


class HunYuanMoEV1DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = HunYuanMoEV1Attention(config, layer_idx)
        self.mlp = HunYuanMoEV1Moe(config, layer_idx)
        self.input_layernorm = HunYuanMoEV1RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = HunYuanMoEV1RMSNorm(self.hidden_size, config.rms_norm_eps)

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


class HunYuanMoEV1PreTrainedModel(NativePreTrainedModel):
    config_class = HunYuanMoEV1Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["HunYuanMoEV1DecoderLayer"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _keep_in_fp32_modules_strict = ["gate.wg"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, HunYuanMoEV1Experts):
            nn.init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            nn.init.normal_(module.down_proj, std=self.config.initializer_range)

    _can_record_outputs = {
        "hidden_states": HunYuanMoEV1DecoderLayer,
        "attentions": HunYuanMoEV1Attention,
        "router_logits": OutputRecorder(HunYuanMoEV1Gate, index=0),
    }


class HunYuanMoEV1Model(HunYuanMoEV1PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(self.vocab_size, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(HunYuanMoEV1DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = HunYuanMoEV1RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = HunYuanMoEV1RotaryEmbedding(config)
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
        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class HunYuanMoEV1ForCausalLM(HunYuanMoEV1PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = HunYuanMoEV1Model(config)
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
        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            router_logits=output.router_logits,
        )


class HunYuanMoEV1ForSequenceClassification(GenericForSequenceClassification, HunYuanMoEV1PreTrainedModel):
    def __init__(self, config):
        HunYuanMoEV1PreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = HunYuanMoEV1Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = [
    "HunYuanMoEV1Model",
    "HunYuanMoEV1ForCausalLM",
    "HunYuanMoEV1ForSequenceClassification",
    "HunYuanMoEV1PreTrainedModel",
]
