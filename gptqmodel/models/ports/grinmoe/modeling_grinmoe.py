# coding=utf-8
# Copyright 2024 Microsoft and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Package-owned GRIN-MoE decoder (PhiMoE-style SparseMixer routing with LayerNorm)."""


import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import expand_grouped_kv as repeat_kv  # noqa: F401
from gptqmodel_torch.attention import expanded_eager_attention as eager_attention_forward
from gptqmodel_torch.mixtral import apply_experts
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.phimoe_ops import sparsemixer as _sparsemixer
from gptqmodel_torch.router_loss import masked_load_balancing_loss as load_balancing_loss_func

from ...dispatch import is_dispatch_cache
from ..model_entry import TypedModelBase
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    deprecate_kwarg,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from .configuration_grinmoe import GRINMoEConfig


class GRINMoEBlockSparseTop2MLP(nn.Module):
    def __init__(self, config: GRINMoEConfig):
        super().__init__()
        self.ffn_dim = config.intermediate_size
        self.hidden_dim = config.hidden_size

        self.gate = nn.Linear(self.hidden_dim, self.ffn_dim, bias=False)
        self.down = nn.Linear(self.ffn_dim, self.hidden_dim, bias=False)
        self.up = nn.Linear(self.hidden_dim, self.ffn_dim, bias=False)

        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        current_hidden_states = self.act_fn(self.gate(hidden_states)) * self.up(hidden_states)
        current_hidden_states = self.down(current_hidden_states)
        return current_hidden_states


def sparsemixer(scores, top_k, jitter_eps, training):
    if top_k != 2:
        raise ValueError("GRIN-MoE requires two experts per token")
    return _sparsemixer(scores, jitter_eps, training, top_k)


class GRINMoESparseMoeBlock(nn.Module):
    """Dispatch each token to the two experts chosen by SparseMixer."""

    def __init__(self, config):
        super().__init__()
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size
        self.num_experts = config.local_experts
        self.top_k = config.experts_per_token
        # gating
        self.router = nn.Linear(self.hidden_dim, self.num_experts, bias=False)

        self.experts = nn.ModuleList([GRINMoEBlockSparseTop2MLP(config) for _ in range(self.num_experts)])

        # Jitter parameters
        self.router_jitter_noise = config.router_jitter_noise
        self.input_jitter_noise = config.input_jitter_noise

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """ """
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        if self.training and self.input_jitter_noise > 0:
            hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(1.0 - self.input_jitter_noise, 1.0 + self.input_jitter_noise)
        hidden_states = hidden_states.view(-1, hidden_dim)
        # router_logits: (batch * sequence_length, n_experts)

        router_logits = self.router(hidden_states)

        routing_weights, selected_experts = sparsemixer(
            router_logits,
            top_k=self.top_k,
            jitter_eps=self.router_jitter_noise,
            training=self.training,
        )

        final_hidden_states = apply_experts(hidden_states, self.experts, selected_experts, routing_weights)
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)

        return final_hidden_states, router_logits


class GRINMoERotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim = config.hidden_size // config.attention_heads
        self.base = config.rope_theta
        self.register_buffer("inv_freq", self.frequencies(), persistent=False)

    def frequencies(self, device=None):
        return 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=device).float() / self.dim))

    def forward(self, x, position_ids):
        # Do not mutate a module-global cosine cache during concurrent forwards.
        # Rebuild FP32 phases after model.to(dtype) rather than upcasting rounded frequencies.
        inverse = self.inv_freq if self.inv_freq.dtype == torch.float32 else self.frequencies(device=x.device)
        freqs = position_ids.to(device=x.device, dtype=torch.float32)[..., None] * inverse
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype).unsqueeze(1), emb.sin().to(x.dtype).unsqueeze(1)


class GRINMoEAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.attention_heads
        self.num_key_value_heads = config.key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        self.q = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim,
                                bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim,
                                bias=config.attention_bias)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.rotary_emb = GRINMoERotaryEmbedding(config)

    def forward(self, hidden_states, attention_mask, position_ids, past_key_values=None, **kwargs):
        batch, length, _ = hidden_states.shape
        query = self.q(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value = self.v(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rotary_emb(value, position_ids)
        query = query * cos + rotate_half(query) * sin
        key = key * cos + rotate_half(key) * sin
        if past_key_values is not None:
            key, value = past_key_values.update(key, value, self.layer_idx)
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        output, weights = attention_interface(
            self, query, key, value, attention_mask,
            dropout=self.config.attention_dropout if self.training else 0.0, scaling=self.scaling, **kwargs,
        )
        return self.out(output.reshape(batch, length, -1).contiguous()), weights


class GRINMoEDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = GRINMoEAttention(config, layer_idx)
        self.mlp = GRINMoESparseMoeBlock(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                use_cache=False, **kwargs):
        residual = hidden_states
        hidden_states, _ = self.self_attn(
            self.input_layernorm(hidden_states), attention_mask, position_ids,
            past_key_values=past_key_values, **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states, _ = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states


class GRINMoEModelBase(TypedModelBase):
    config_class = GRINMoEConfig
    base_model_prefix = "model"
    _no_split_modules = ["GRINMoEDecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_sdpa = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "router_logits": OutputRecorder(GRINMoESparseMoeBlock, index=1),
        "hidden_states": GRINMoEDecoderLayer,
        "attentions": GRINMoEAttention,
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GRINMoERotaryEmbedding):
            init.copy_(module.inv_freq, module.frequencies().to(module.inv_freq.device))


class GRINMoEModel(GRINMoEModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([GRINMoEDecoderLayer(config, i) for i in range(config.layers_hidden)])
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, **kwargs) -> MoeModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if cache is not None and not isinstance(cache, DynamicCache) and not is_dispatch_cache(cache):
            raise ValueError("GRIN-MoE supports Transformers DynamicCache, not legacy tuples or static caches")
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        batch, length, _ = inputs_embeds.shape
        past_length = cache.get_seq_length() if cache is not None else 0
        kv_length = past_length + length
        if position_ids is None:
            position_ids = torch.arange(past_length, kv_length, device=inputs_embeds.device).unsqueeze(0)
        if position_ids.shape[-1] != length:
            raise ValueError("position_ids must describe the unprocessed tokens")
        if attention_mask is not None and attention_mask.ndim not in (2, 4):
            raise ValueError("attention_mask must be a 2D padding mask or 4D additive mask")
        if attention_mask is not None and attention_mask.ndim == 4:
            if attention_mask.shape != (batch, 1, length, kv_length):
                raise ValueError("4D attention_mask must cover query and complete KV lengths")
            causal_mask = attention_mask.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        else:
            if attention_mask is not None and attention_mask.shape != (batch, kv_length):
                raise ValueError("2D attention_mask must cover the complete KV length")
            queries = torch.arange(past_length, kv_length, device=inputs_embeds.device)[:, None]
            keys = torch.arange(kv_length, device=inputs_embeds.device)[None, :]
            allowed = keys <= queries
            # Model-specific: upstream windows only its eager path (window includes the query and
            # ``sliding_window`` preceding keys); SDPA/other kernels attend to the full context.
            if self.config.sliding_window is not None and self.config._attn_implementation == "eager":
                allowed = allowed & (keys >= queries - self.config.sliding_window)
            allowed = allowed[None, None].expand(batch, 1, length, kv_length)
            if attention_mask is not None:
                allowed = allowed & attention_mask[:, None, None, :].to(device=allowed.device, dtype=torch.bool)
            causal_mask = torch.zeros(allowed.shape, device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            causal_mask.masked_fill_(~allowed, torch.finfo(inputs_embeds.dtype).min)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, attention_mask=causal_mask, position_ids=position_ids,
                past_key_values=cache, use_cache=use_cache, **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states, past_key_values=cache if use_cache else None,
        )


class GRINMoEForCausalLM(GRINMoEModelBase, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = GRINMoEModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=config.lm_head_bias)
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

    def set_decoder(self, decoder):
        self.model = decoder

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, output_router_logits=None,
                logits_to_keep=0, **kwargs) -> MoeCausalLMOutputWithPast:
        output_router_logits = self.config.output_router_logits if output_router_logits is None else output_router_logits
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=cache, inputs_embeds=inputs_embeds, use_cache=use_cache,
            output_router_logits=output_router_logits, **kwargs,
        )
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(outputs.last_hidden_state[:, indices]).float()
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)
        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits, self.config.local_experts, self.config.experts_per_token, attention_mask,
            )
            if loss is not None:
                loss = loss + self.config.router_aux_loss_coef * aux_loss.to(loss.device)
        return MoeCausalLMOutputWithPast(
            loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions, router_logits=outputs.router_logits,
        )
