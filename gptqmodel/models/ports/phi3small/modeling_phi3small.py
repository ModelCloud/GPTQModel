# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Phi-3-small decoder with alternating dense and block-sparse attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import expanded_eager_attention
from gptqmodel_torch.nn import apply_rotary_pos_emb

from ..model_entry import TypedPreTrainedModel
from ..rope_parameters import ROPE_INIT_FUNCTIONS
from ..rotary import RotaryEmbedding, default_rotary_frequencies
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    StaticCache,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_phi3small import Phi3SmallConfig


def gegelu(values: torch.Tensor, limit: float | None) -> torch.Tensor:
    """Interleaved quick-GELU gating with the released clamp semantics."""
    a_gelu, a_linear = values[..., ::2], values[..., 1::2]
    if limit is not None:
        a_gelu = torch.where(torch.isinf(a_gelu), a_gelu, a_gelu.clamp(max=limit))
        a_linear = torch.where(torch.isinf(a_linear), a_linear, a_linear.clamp(min=-limit, max=limit))
    quick = a_gelu * torch.sigmoid(1.702 * a_gelu)
    return quick * (a_linear + 1.0)


class Phi3SmallRotaryEmbedding(RotaryEmbedding):
    output_dtype = torch.float32

    def compute_frequencies(self, device=None):
        parameters = self.config.rope_parameters
        if self.rope_type == "longrope":
            # The reference casts LongRoPE phase tables to the activation dtype,
            # while the default path keeps FP32 phase tables and rounds after
            # rotation.
            self.output_dtype = None
            return ROPE_INIT_FUNCTIONS["longrope"](self.config, device=device)
        self.output_dtype = torch.float32
        inverse, scale = default_rotary_frequencies(
            self.config.head_dim, parameters["rope_theta"], device=device
        )
        return inverse * self.config.rope_position_scale, scale


def _validate_sparse_inputs(attention_mask, batch_size, query_length, key_length):
    if query_length != key_length and query_length != 1:
        raise ValueError(
            "Phi-3-small block-sparse attention supports only prefill "
            "(query length equals key length) or single-token decode"
        )
    if attention_mask is None:
        return
    if attention_mask.ndim != 2:
        raise ValueError("Phi-3-small sparse attention requires a 2D attention mask")
    if attention_mask.shape[-1] != key_length:
        raise ValueError("Phi-3-small attention mask must cover the complete key sequence")
    if attention_mask.shape[0] not in (1, batch_size):
        raise ValueError("Phi-3-small attention mask batch must match the query batch or be 1")


def _position_tensors(attention_mask, query_length, key_length, device):
    if attention_mask is None:
        positions = torch.arange(key_length, device=device)
        valid = torch.ones(key_length, dtype=torch.bool, device=device)
        return (
            positions[-query_length:].unsqueeze(0),
            positions.unsqueeze(0),
            valid[-query_length:].unsqueeze(0),
            valid.unsqueeze(0),
        )
    valid = attention_mask.bool()
    positions = valid.long().cumsum(-1) - 1
    return (
        positions[:, -query_length:],
        positions,
        valid[:, -query_length:],
        valid,
    )


def _block_sparse_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling,
):
    """Exact block-sparse attention over the selected key blocks.

    The implementation gathers only allowed key blocks for each query block,
    so memory and work stay sparse instead of materializing an N x N mask.
    """
    batch, heads, query_length, _ = query.shape
    key_length = key.shape[2]
    queries_per_kv_head = heads // key.shape[1]
    config = module.config
    block_size = config.blocksparse_block_size
    local_blocks = config.blocksparse_num_local_blocks
    stride = config.blocksparse_vert_stride
    head_step = max(1, stride // heads)
    period = 1 if config.blocksparse_homo_head_pattern else stride // math.gcd(stride, head_step)
    head_patterns = []
    for start in range(min(heads, period)):
        query_heads = torch.arange(start, heads, period, device=query.device).unsqueeze(1)
        kv_heads = query_heads // queries_per_kv_head
        head_patterns.append((query_heads, kv_heads, (-start * head_step) % stride))

    query_positions, key_positions, query_valid, key_valid = _position_tensors(
        attention_mask, query_length, key_length, query.device
    )
    if batch != key_positions.shape[0] and key_positions.shape[0] == 1:
        key_positions = key_positions.expand(batch, -1)
        key_valid = key_valid.expand(batch, -1)
        query_positions = query_positions.expand(batch, -1)
        query_valid = query_valid.expand(batch, -1)

    output = torch.zeros_like(query)
    for batch_index in range(batch):
        q_positions = query_positions[batch_index]
        k_positions = key_positions[batch_index]
        q_valid = query_valid[batch_index]
        k_valid = key_valid[batch_index]
        q_blocks = q_positions // block_size
        k_blocks = k_positions // block_size
        key_phases = (k_blocks + 1) % stride
        for block in torch.unique(q_blocks[q_valid]).tolist():
            query_indices = torch.where(q_valid & (q_blocks == block))[0]
            eligible = k_valid & (k_blocks <= block)
            local = block - k_blocks < local_blocks
            for query_heads, kv_heads, phase in head_patterns:
                key_indices = torch.where(
                    eligible & (local | (key_phases == phase))
                )[0]
                if key_indices.numel() == 0:
                    continue
                causal = k_positions[key_indices][None, :] <= q_positions[query_indices][:, None]
                # SDPA keeps the score reduction wide for half-precision inputs.
                attended = F.scaled_dot_product_attention(
                    query[batch_index, query_heads, query_indices].unsqueeze(0),
                    key[batch_index, kv_heads, key_indices].unsqueeze(0),
                    value[batch_index, kv_heads, key_indices].unsqueeze(0),
                    attn_mask=causal,
                    scale=scaling,
                )
                output[batch_index, query_heads, query_indices] = attended.squeeze(0)
    return output.transpose(1, 2).contiguous()


class Phi3SmallAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.is_causal = True
        self.is_dense = bool(
            config.dense_attention_every_n_layers
            and (layer_idx + 1) % config.dense_attention_every_n_layers == 0
        )
        self.scaling = (
            config.mup_attn_multiplier / self.head_dim
            if config.mup_use_scaling
            else self.head_dim**-0.5
        )
        width = (config.attention_heads + 2 * config.key_value_heads) * self.head_dim
        self.fused_qkv = nn.Linear(config.hidden_size, width, bias=True)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def _split_qkv(self, projected, batch, length):
        per_kv = self.config.attention_heads // self.config.key_value_heads
        grouped = projected.view(
            batch, length, self.config.key_value_heads, per_kv + 2, self.head_dim
        )
        query = grouped[:, :, :, :per_kv, :].reshape(
            batch, length, self.config.attention_heads, self.head_dim
        ).transpose(1, 2)
        key = grouped[:, :, :, per_kv, :].transpose(1, 2)
        value = grouped[:, :, :, per_kv + 1, :].transpose(1, 2)
        return query, key, value

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_embeddings=None,
        cache=None,
        **kwargs,
    ):
        batch, length, _ = hidden_states.shape
        projected = self.fused_qkv(hidden_states)
        query, key, value = self._split_qkv(projected, batch, length)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        query = query.to(projected.dtype)
        key = key.to(projected.dtype)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)

        if self.is_dense:
            dropout = self.config.attention_dropout_prob if self.training else 0.0
            attention = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, expanded_eager_attention
            )
            context, weights = attention(
                self,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=self.scaling,
                **kwargs,
            )
        else:
            context = _block_sparse_attention(
                self, query, key, value, attention_mask, self.scaling
            )
            weights = None
        context = context.reshape(batch, length, -1)
        return self.out(context), weights


class Phi3SmallMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fused_gate_up = nn.Linear(
            config.hidden_size, 2 * config.intermediate_size, bias=True
        )
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)
        self.dropout = nn.Dropout(config.ffn_dropout_prob)
        self.gegelu_limit = config.gegelu_limit

    def forward(self, hidden_states):
        values = self.fused_gate_up(hidden_states)
        return self.dropout(self.down(gegelu(values, self.gegelu_limit)))


class Phi3SmallDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Phi3SmallAttention(config, layer_idx)
        self.mlp = Phi3SmallMLP(config)
        self.input_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_epsilon
        )
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_epsilon
        )

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_embeddings=None,
        cache=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            cache=cache,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(hidden_states)


class Phi3SmallPreTrainedModel(TypedPreTrainedModel):
    config_class = Phi3SmallConfig
    base_model_prefix = "model"
    _no_split_modules = ["Phi3SmallDecoderLayer"]
    _keys_to_ignore_on_load_unexpected = [
        r"model\.layers\.\d+\.self_attn\.rotary_emb\.inv_freq"
    ]
    _can_record_outputs = {
        "hidden_states": Phi3SmallDecoderLayer,
        "attentions": OutputRecorder(Phi3SmallAttention, index=1),
    }
    _supports_sdpa = True
    _supports_attention_backend = True

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        return super().save_pretrained(*args, save_original_format=save_original_format, **kwargs)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                init.zeros_(module.weight[module.padding_idx])
        elif isinstance(module, nn.LayerNorm):
            init.ones_(module.weight)
            init.zeros_(module.bias)


class Phi3SmallModel(Phi3SmallPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        self.layers = nn.ModuleList(
            Phi3SmallDecoderLayer(config, index) for index in range(config.layers_hidden)
        )
        self.final_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_epsilon
        )
        self.rotary_emb = Phi3SmallRotaryEmbedding(config)
        self.post_init()

    def _pad_training_sequence(self, hidden_states, attention_mask, position_ids):
        if not (
            self.config.pad_sequence_to_multiple_of_64
            and self.training
            and torch.is_grad_enabled()
        ):
            return hidden_states, attention_mask, position_ids, 0
        length = hidden_states.shape[1]
        remainder = length % 64
        if not remainder:
            return hidden_states, attention_mask, position_ids, 0
        padding = 64 - remainder
        hidden_states = F.pad(hidden_states, (0, 0, 0, padding))
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = F.pad(attention_mask, (0, padding))
        position_ids = F.pad(position_ids, (0, padding), value=0)
        return hidden_states, attention_mask, position_ids, padding

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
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
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        has_sparse_attention = any(not layer.self_attn.is_dense for layer in self.layers)
        if has_sparse_attention and isinstance(cache, StaticCache):
            raise ValueError("Phi-3-small block-sparse attention requires a growing cache")
        past_length = cache.get_seq_length() if cache is not None else 0

        hidden_states = (
            self.token_embedding(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        hidden_states = F.dropout(
            hidden_states, p=self.config.embedding_dropout_prob, training=self.training
        )
        if self.config.mup_embedding_multiplier > 0:
            hidden_states = hidden_states * self.config.mup_embedding_multiplier

        if position_ids is None:
            position_ids = (
                torch.arange(
                    past_length,
                    past_length + hidden_states.shape[1],
                    device=hidden_states.device,
                )
                .unsqueeze(0)
                .expand(hidden_states.shape[0], -1)
            )
        hidden_states, attention_mask, position_ids, removed = self._pad_training_sequence(
            hidden_states, attention_mask, position_ids
        )
        if removed and attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError("Phi-3-small training padding requires a 2D attention mask")
        if has_sparse_attention:
            batch_size, query_length = hidden_states.shape[:2]
            _validate_sparse_inputs(attention_mask, batch_size, query_length, past_length + query_length)
            if kwargs.get("output_attentions", self.config.output_attentions):
                raise ValueError(
                    "Phi-3-small block-sparse attention does not expose attention weights"
                )

        rotary_cos_sin = self.rotary_emb(hidden_states, position_ids)
        dense_mask = None
        if any(layer.self_attn.is_dense for layer in self.layers):
            dense_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                cache=cache,
                position_ids=position_ids,
            )
        for layer in self.layers:
            mask = dense_mask if layer.self_attn.is_dense else attention_mask
            hidden_states = layer(
                hidden_states,
                attention_mask=mask,
                position_ids=position_ids,
                position_embeddings=rotary_cos_sin,
                cache=cache,
                **kwargs,
            )
        hidden_states = self.final_layernorm(hidden_states)
        if removed:
            hidden_states = hidden_states[:, :-removed]
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)


class Phi3SmallForCausalLM(Phi3SmallPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Phi3SmallModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        mask = torch.zeros(config.vocab, dtype=torch.bool)
        mask[list(config.dummy_token_indices)] = True
        self.register_buffer("dummy_tokens_mask", mask, persistent=False)
        self.post_init()

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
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
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states).float()
        if self.config.mup_width_multiplier:
            logits = logits / self.config.mup_width_multiplier
        logits = logits.masked_fill(self.dummy_tokens_mask, torch.finfo(logits.dtype).min)
        loss = (
            self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab,
                **kwargs,
            )
            if labels is not None
            else None
        )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "Phi3SmallConfig",
    "Phi3SmallForCausalLM",
    "Phi3SmallModel",
    "Phi3SmallPreTrainedModel",
    "gegelu",
]
