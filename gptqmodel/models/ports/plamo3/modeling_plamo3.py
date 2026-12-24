# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PLaMo 3 decoder implemented independently for the Transformers 5.26 ABI."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import expand_grouped_kv as repeat_kv
from gptqmodel_torch.llama_layers import FusedSwiGLU
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import rotate_at_midpoint as rotate_half

from ...dispatch import is_dispatch_cache
from ..model_entry import TypedPreTrainedModel
from ..rotary import PatternRotaryEmbedding
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    Cache,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    TransformersKwargs,
    Unpack,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from .configuration_plamo3 import Plamo3Config


_CAUSAL_MASKS = {
    "full_attention": create_causal_mask,
    "sliding_attention": create_sliding_window_causal_mask,
}


class Plamo3RMSNorm(nn.Module):
    """PLaMo RMSNorm with a forward-only additive offset."""

    def __init__(self, hidden_size, eps=1e-6, offset=1.0, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, device=device, dtype=dtype))
        self.variance_epsilon = eps
        self.offset = offset

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        normalized = hidden_states.float()
        normalized = normalized * torch.rsqrt(
            normalized.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        normalized = normalized.to(input_dtype)
        return (self.offset + self.weight) * normalized

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}, offset={self.offset}"


class Plamo3Embedding(nn.Embedding):
    """Embedding with the released sqrt(hidden_size) scaling."""

    def forward(self, input_ids):
        return super().forward(input_ids) * (self.embedding_dim**0.5)


class Plamo3RotaryEmbedding(PatternRotaryEmbedding):
    def __init__(self, config):
        super().__init__(config, layer_types=sorted(set(config.layer_types)))


class Plamo3Attention(nn.Module):
    def __init__(self, config: Plamo3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.head_dim = config.head_dim
        self.num_heads = config.attention_heads
        self.num_key_value_heads = config.key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_key_value_heads * self.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        self.is_causal = True
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None

        self.fused_qkv = nn.Linear(
            config.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False
        )
        self.out = nn.Linear(self.q_dim, config.hidden_size, bias=False)
        self.q_norm = Plamo3RMSNorm(self.head_dim, eps=config.rms_norm_eps, offset=1.0)
        self.k_norm = Plamo3RMSNorm(self.head_dim, eps=config.rms_norm_eps, offset=1.0)

    def forward(
        self,
        hidden_states,
        *,
        position_embeddings,
        attention_mask=None,
        cache=None,
        **kwargs,
    ):
        batch, length, _ = hidden_states.shape
        qkv = self.fused_qkv(hidden_states)
        q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = self.q_norm(q.view(batch, length, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(
            k.view(batch, length, self.num_key_value_heads, self.head_dim)
        ).transpose(1, 2)
        v = v.view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)

        cos, sin = position_embeddings
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        query_cos = cos[:, :, -length:, :]
        query_sin = sin[:, :, -length:, :]
        q = q * query_cos + rotate_half(q) * query_sin
        k = k * cos + rotate_half(k) * sin

        attention = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        if self.config._attn_implementation == "flex_attention" and "kernel_options" not in kwargs:
            # FlexAttention's default decode tile (BLOCK_M=512) is incompatible
            # with the 128-token sparse block mask used by this hybrid model.
            kwargs["kernel_options"] = {"BLOCK_M": 128, "BLOCK_N": 128}
        context, weights = attention(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=0.0,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        context = context.reshape(batch, length, self.q_dim)
        return self.out(context), weights


def eager_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask=None,
    scaling=None,
    dropout=0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    if scaling is None:
        scaling = 1.0 / math.sqrt(query.shape[-1])
    weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        if causal_mask.dtype == torch.bool:
            visible = causal_mask
        else:
            visible = causal_mask > torch.finfo(causal_mask.dtype).min
            weights = weights + causal_mask
        empty_rows = ~visible.any(dim=-1, keepdim=True)
        weights = weights.masked_fill(~visible, -torch.inf).masked_fill(empty_rows, 0)
    weights = weights - weights.max(dim=-1, keepdim=True).values
    weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    if attention_mask is not None:
        weights = weights.masked_fill(empty_rows, 0)
    weights = F.dropout(weights, p=dropout, training=module.training)
    output = torch.matmul(weights, value).transpose(1, 2).contiguous()
    return output, weights


class Plamo3MLP(FusedSwiGLU):
    def __init__(self, config):
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
            linear=nn.Linear,
        )


class Plamo3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Plamo3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Plamo3Attention(config, layer_idx)
        self.mlp = Plamo3MLP(config)
        self.input_layernorm = Plamo3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, offset=1.0
        )
        self.post_attention_layernorm = Plamo3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, offset=0.2
        )
        self.pre_feedforward_layernorm = Plamo3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, offset=1.0
        )
        self.post_feedforward_layernorm = Plamo3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, offset=1.0 / (5**1.5)
        )

    def forward(
        self,
        hidden_states,
        *,
        position_embeddings,
        attention_mask=None,
        cache=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            cache=cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return residual + hidden_states


class Plamo3PreTrainedModel(TypedPreTrainedModel):
    config_class = Plamo3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _no_split_modules = ["Plamo3DecoderLayer"]  # noqa: RUF012
    _skip_keys_device_placement = ["cache"]  # noqa: RUF012
    _can_record_outputs = {  # noqa: RUF012
        "hidden_states": Plamo3DecoderLayer,
        "attentions": Plamo3Attention,
    }

    def _init_weights(self, module):
        if isinstance(module, Plamo3RMSNorm):
            init.zeros_(module.weight)
            return
        if isinstance(module, Plamo3RotaryEmbedding):
            module.reset_frequencies()
            return
        super()._init_weights(module)


class Plamo3Model(Plamo3PreTrainedModel):
    def __init__(self, config: Plamo3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.rotary_emb = Plamo3RotaryEmbedding(config)
        self.layer_type_indices = {
            kind: config.layer_types.index(kind) for kind in self.rotary_emb.layer_types
        }
        if config.scale_embedding:
            self.token_embedding = Plamo3Embedding(
                config.vocab, config.hidden_size, self.padding_idx
            )
        else:
            self.token_embedding = nn.Embedding(
                config.vocab, config.hidden_size, self.padding_idx
            )
        self.layers = nn.ModuleList(
            Plamo3DecoderLayer(config, layer_idx)
            for layer_idx in range(config.layers_hidden)
        )
        self.final_layernorm = Plamo3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, offset=1.0
        )
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache: Cache | None = None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if cache is not None and not isinstance(cache, DynamicCache) and not is_dispatch_cache(cache):
            raise TypeError("PLaMo3 supports package DynamicCache only")
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            cache = None
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
        else:
            causal_mask_mapping = {
                kind: _CAUSAL_MASKS[kind](
                    self.config, inputs_embeds, attention_mask, cache=cache,
                    position_ids=position_ids, layer_idx=layer_idx,
                )
                for kind, layer_idx in self.layer_type_indices.items()
            }

        # Each pattern uses positions local to the keys it will read after the update.
        # Placement hooks move these tensors along with the layer inputs.
        query_length = inputs_embeds.shape[1]
        position_embeddings = {}
        for kind, layer_idx in self.layer_type_indices.items():
            key_length = query_length if cache is None else cache.get_mask_sizes(query_length, layer_idx)[0]
            local_positions = torch.arange(key_length, device=inputs_embeds.device).unsqueeze(0)
            position_embeddings[kind] = self.rotary_emb(inputs_embeds, local_positions, kind)
        hidden_states = inputs_embeds
        for layer, layer_type in zip(self.layers, self.config.layer_types, strict=True):
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask_mapping[layer_type],
                cache=cache,
                position_embeddings=position_embeddings[layer_type],
                **kwargs,
            )
        hidden_states = self.final_layernorm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache if use_cache else None,
        )


class Plamo3ForCausalLM(Plamo3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}  # noqa: RUF012

    def __init__(self, config):
        super().__init__(config)
        self.model = Plamo3Model(config)
        self.vocab_size = config.vocab
        padded_vocab_size = ((self.vocab_size + 15) // 16) * 16
        self.lm_head = nn.Linear(config.hidden_size, padded_vocab_size, bias=False)
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = inherit_module_node(self.lm_head, new_embeddings)

    def set_decoder(self, decoder):
        self.model = inherit_module_node(self.model, decoder)

    def get_decoder(self):
        return self.model

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache: Cache | None = None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        if isinstance(logits_to_keep, int):
            hidden_states = hidden_states[:, slice(-logits_to_keep, None), :]
        else:
            hidden_states = hidden_states[:, logits_to_keep, :]
        logits = self.lm_head(hidden_states)[..., : self.config.vocab]
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = ["Plamo3Config", "Plamo3ForCausalLM", "Plamo3Model"]
