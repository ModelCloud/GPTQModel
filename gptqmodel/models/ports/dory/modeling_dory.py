# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA Dory normalized decoder with shared recurrent blocks."""
import copy
from dataclasses import replace

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ..layer_rotary import LayerRotaryEmbedding
from ..native.llama.modeling_llama import LlamaForCausalLM, apply_rotary_pos_emb, eager_attention_forward
from .checkpoint import weight_mapping
from .configuration_dory import DoryConfig


class DoryL2Norm(nn.Module):
    def forward(self, x):
        value = x.float()
        return (value * torch.rsqrt(value.square().sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)


class DoryAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        q_size = config.num_attention_heads * self.head_dim
        kv_size = config.num_key_value_heads * self.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.is_causal = True
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None
        self.q_proj = nn.Linear(config.hidden_size, q_size, config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, config.attention_bias)
        self.o_proj = nn.Linear(q_size, config.hidden_size, config.attention_bias)
        self.gate_proj = nn.Linear(config.hidden_size, q_size, bias=False)
        self.sqk = nn.Parameter(torch.full((q_size,), config.initializer_range))
        self.s_gate = nn.Parameter(torch.full((q_size,), config.initializer_range))
        self.q_norm = DoryL2Norm()
        self.k_norm = DoryL2Norm()
        self.attn_sub_norm = DoryL2Norm()

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, slot=None, write=True, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        q_scale = (self.sqk / self.config.initializer_range).square() * self.head_dim
        q = q * q_scale.view(1, -1, 1, self.head_dim).to(q.dtype)
        if cache is not None:
            if write:
                k, v = cache.update(k, v, slot)
            elif cache.layers[slot].is_initialized:
                layer = cache.layers[slot]
                k = torch.cat((layer.keys, k), dim=-2)
                v = torch.cat((layer.values, v), dim=-2)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attend(
            self, q, k, v, attention_mask, scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            sliding_window=self.sliding_window, **kwargs,
        )
        gate_scale = (self.s_gate / self.config.initializer_range).square() * self.config.hidden_size**0.5
        gate = torch.sigmoid(self.gate_proj(hidden_states) * gate_scale)
        context = self.attn_sub_norm(context.reshape_as(gate) * gate)
        return self.o_proj(context), weights


class DoryMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, intermediate = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(width, intermediate, config.mlp_bias)
        self.up_proj = nn.Linear(width, intermediate, config.mlp_bias)
        self.down_proj = nn.Linear(intermediate, width, config.mlp_bias)
        self.suv_gate = nn.Parameter(torch.ones(intermediate))
        self.suv_up = nn.Parameter(torch.ones(intermediate))
        self.scale = width**0.5
        self.activation = ACT2FN[config.hidden_act]
        self.ffn_sub_norm = DoryL2Norm()

    def forward(self, x):
        gate = self.activation(self.gate_proj(x) * (self.suv_gate * self.scale))
        feature = self.up_proj(x) * (self.suv_up * self.scale)
        return self.down_proj(self.ffn_sub_norm(gate * feature))


class DoryDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = DoryAttention(config, layer_idx)
        self.mlp = DoryMLP(config)
        self.input_layernorm = DoryL2Norm()
        self.post_attention_layernorm = DoryL2Norm()
        self.pre_feedforward_layernorm = DoryL2Norm()
        self.post_feedforward_layernorm = DoryL2Norm()
        self.lambda_1 = nn.Parameter(torch.full((config.hidden_size,), config.initializer_range))
        self.lambda_2 = nn.Parameter(torch.full((config.hidden_size,), config.initializer_range))
        self.alpha_scale = config.ngpt_alpha_init / config.initializer_range

    def forward(self, hidden_states, **kwargs):
        state = self.input_layernorm(hidden_states)
        attended, _ = self.self_attn(state, **kwargs)
        state = state + self.lambda_1.abs() * self.alpha_scale * (self.post_attention_layernorm(attended) - state)
        state = self.pre_feedforward_layernorm(state)
        proposal = self.post_feedforward_layernorm(self.mlp(state))
        return state + self.lambda_2.abs() * self.alpha_scale * (proposal - state)


class DoryPreTrainedModel(PreTrainedModel):
    config_class = DoryConfig
    base_model_prefix = "model"
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["DoryDecoderLayer"]
    _can_record_outputs = {"hidden_states": DoryDecoderLayer, "attentions": OutputRecorder(DoryAttention, index=1)}


    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, LayerRotaryEmbedding):
            module.reset_frequencies()


class DoryModel(DoryPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(DoryDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.rotary_emb = LayerRotaryEmbedding(config)
        self.norm = DoryL2Norm()
        self.post_init()

    def new_cache(self):
        layout = copy.copy(self.config)
        layout.layer_types = [self.config.layer_types[i] for i, _, write in self.config.layer_visits() if write]
        layout.num_hidden_layers = len(layout.layer_types)
        return DynamicCache(config=layout)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = self.new_cache()
        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.shape[1], device=x.device) + past).unsqueeze(0)
        kinds = set(self.config.layer_types)
        rotations = {kind: self.rotary_emb(x, position_ids, kind) for kind in kinds}
        masks = attention_mask
        if not isinstance(masks, dict):
            makers = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {kind: makers[kind](config=self.config, inputs_embeds=x, attention_mask=attention_mask,
                                        cache=cache, position_ids=position_ids) for kind in kinds}
        anchor = None
        for i, slot, write in self.config.layer_visits():
            if i == self.config.n_input_layers and self.config.n_recurrent_layers:
                if anchor is None:
                    anchor = self.norm(x)
                x = anchor + self.norm(x)
            kind = self.config.layer_types[i]
            x = self.layers[i](x, position_embeddings=rotations[kind], attention_mask=masks[kind],
                               cache=cache, slot=slot, write=write, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class DoryLMHead(nn.Linear):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.vocab_size, bias=False)
        self.logit_scale = nn.Parameter(torch.full((config.vocab_size,), config.initializer_range))
        self.initial_scale = config.initializer_range

    def forward(self, x):
        return super().forward(x).float() * (self.logit_scale.float() / self.initial_scale)


class DoryForCausalLM(DoryPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    forward = LlamaForCausalLM.forward

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        return super().save_pretrained(*args, save_original_format=save_original_format, **kwargs)

    @staticmethod
    def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        conversions = [*weight_mapping(model.config), *(load_config.weight_mapping or ())]
        return PreTrainedModel._load_pretrained_model(
            model, state_dict, checkpoint_files, replace(load_config, weight_mapping=conversions), expected_keys,
        )

    def __init__(self, config):
        super().__init__(config)
        self.model = DoryModel(config)
        self.lm_head = DoryLMHead(config)
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, *args, **kwargs):
        if generation_config.cache_implementation not in (None, "dynamic"):
            raise ValueError("Dory generation requires a dynamic cache")
        if generation_config.use_cache and model_kwargs.get("cache") is None:
            model_kwargs["cache"] = self.model.new_cache()
