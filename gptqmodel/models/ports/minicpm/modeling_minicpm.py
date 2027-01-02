# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# Copyright 2024 OpenBMB. Adapted for Transformers 5 by ModelCloud.ai, 2026.
# SPDX-License-Identifier: Apache-2.0
"""Scaled MiniCPM decoder and original w1/w2/w3 MoE, using Transformers 5 caches.

Derived from the OpenBMB implementations pinned in NOTICE. This
is not MiniCPM3: embeddings, both residuals and the output head have MiniCPM's
distinct scaling; eager RoPE retains FP32 trig, while SDPA uses V-dtype trig.
"""

import math
from collections.abc import Callable

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.attention import eager_gqa_forward as eager_attn_forward
from gptqmodel_torch.checkpoint_projection import ProjectionPolicy, dense_projection
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.init_state import is_initialized
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.minicpm_layers import (
    MiniCPMMLP,
    MiniCPMMoE,
    MiniCPMRotaryEmbedding,
    _rotate,
)
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...dispatch import is_dispatch_cache
from ..model_entry import TypedModelBase
from ..runtime import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_minicpm import MiniCPMConfig


class MiniCPMRMSNorm(LlamaRMSNorm):
    def __init__(self, size, eps):
        super().__init__(size, eps)


_UNSPLIT = ProjectionPolicy()


class MiniCPMAttn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.partition = ProjectionPolicy(config.pretraining_tp)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        for name, heads in (("q", config.attn_heads), ("k", config.kv_heads),
                            ("v", config.kv_heads)):
            setattr(self, name, dense_projection(config.hidden_size, heads * config.head_dim, bias=config.attention_bias))
        self.out = dense_projection(config.hidden_size, config.hidden_size, bias=config.attention_bias)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        c = self.config
        batch, length, _ = hidden_states.shape
        # The source pretraining_tp simulation only exists on its eager path.
        partition = self.partition if c.resolved_attn == "eager" else _UNSPLIT
        projections = []
        for module, heads in ((self.q, c.attn_heads), (self.k, c.kv_heads),
                              (self.v, c.kv_heads)):
            value = partition.columns(module, hidden_states)
            projections.append(value.view(batch, length, heads, c.head_dim).transpose(1, 2))
        q, k, v = projections
        cos, sin = position_embeddings
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attn_interface: Callable = c.attention_plan.kernel or eager_attn_forward
        output, weights = attn_interface(
            self, q, k, v, attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout, scaling=self.scaling, **kwargs,
        )
        output = output.reshape(batch, length, c.hidden_size).contiguous()
        output = partition.rows(self.out, output)
        return output, weights


class MiniCPMDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = MiniCPMAttn(config, layer_idx)
        self.mlp = MiniCPMMoE(config) if config.experts else MiniCPMMLP(config)
        self.input_layernorm = MiniCPMRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = MiniCPMRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.residual_scale = config.scale_depth / math.sqrt(config.layers_hidden)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None,
                use_cache=False, position_embeddings=None, **kwargs):
        attn, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings=position_embeddings,
            attention_mask=attention_mask, cache=cache, **kwargs,
        )
        hidden_states = hidden_states + attn * self.residual_scale
        return hidden_states + self.mlp(self.post_attn_layernorm(hidden_states)) * self.residual_scale


class MiniCPMModelBase(TypedModelBase):
    config_class = MiniCPMConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["MiniCPMDecoderLayer"]
    placement_skip_keys = ["cache"]
    attn_features = SDPA
    _can_record_outputs = {
        "hidden_states": MiniCPMDecoderLayer,
        "attentions": MiniCPMAttn,
    }

    @torch.no_grad()
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                if not is_initialized(module.weight):
                    init.zeros_(module.weight[module.padding_idx])
        elif isinstance(module, MiniCPMRMSNorm):
            init.ones_(module.weight)


class MiniCPMModel(MiniCPMModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([MiniCPMDecoderLayer(config, i) for i in range(config.layers_hidden)])
        self.norm = MiniCPMRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = MiniCPMRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if cache is not None and (
            (not isinstance(cache, DynamicCache) and not is_dispatch_cache(cache)) or getattr(cache, "offloading", False)
        ):
            raise ValueError("MiniCPM requires a non-offloaded DynamicCache")
        if cache is not None and not use_cache:
            raise ValueError("cache requires use_cache=True")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids) * self.config.scale_emb
        past_seen_tokens = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
        causal_mask = create_causal_mask(
            config=self.config, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            cache=cache, position_ids=position_ids,
        )
        hidden_states = inputs_embeds
        # Source eager attention keeps FP32 RoPE trig; SDPA uses the activation
        # dtype. MiniCPM4's longrope rotary is FP32 regardless of attention.
        trig_dtype = (
            torch.float32
            if self.config.resolved_attn == "eager"
            or self.config.rope_parameters["rope_type"] == "longrope"
            else hidden_states.dtype
        )
        position_embeddings = self.rotary_emb(
            hidden_states, position_ids, past_seen_tokens + hidden_states.shape[1], dtype=trig_dtype,
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, attention_mask=causal_mask, position_ids=position_ids,
                cache=cache, use_cache=use_cache,
                position_embeddings=position_embeddings, **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states), cache=cache)


class MiniCPMForCausalLM(MiniCPMModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = MiniCPMModel(config)
        self.vocab = config.vocab
        # Released split heads omit the input division even when running on one rank.
        self.output_policy = ProjectionPolicy(
            parts=config.pretraining_tp,
            input_divisor=config.hidden_size / config.dim_model_base if config.pretraining_tp == 1 else 1.0,
        )
        self.lm_head = dense_projection(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def get_decoder(self):
        return self.model

    def set_decoder(self, value):
        self.model = value

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        outputs = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids,
                             cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache,
                             **kwargs)
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.output_policy.columns(self.lm_head, hidden_states).float()
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=outputs.cache,
                                      hidden_states=outputs.hidden_states, attentions=outputs.attentions)
