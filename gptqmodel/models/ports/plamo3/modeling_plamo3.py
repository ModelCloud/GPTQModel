# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent PLaMo 3 Translate decoder and causal LM implementation."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary

from ...dispatch import is_dispatch_cache
from ..model_entry import TypedPreTrainedModel
from ..rotary import SPLIT_HALF, PatternRotaryEmbedding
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
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from ..runtime.attention import attention_backend_name
from .checkpoint import LOAD_CONVERSION_MAPPING
from .configuration_plamo3 import Plamo3Config


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, key.transpose(-2, -1)) * scaling
    if attention_mask is None:
        probabilities = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    else:
        mask = attention_mask[..., : key.shape[-2]]
        if mask.dtype == torch.bool:
            visible = mask
            additive = None
        elif mask.is_floating_point():
            visible = mask > torch.finfo(mask.dtype).min
            additive = mask
        else:
            visible = mask != 0
            additive = None

        if additive is not None:
            allowed_bias = torch.where(visible, additive, torch.zeros_like(additive))
            scores = scores + allowed_bias.to(scores.dtype)
        scores = scores.masked_fill(~visible, float("-inf"))
        visible_row = visible.any(dim=-1, keepdim=True)
        safe_scores = torch.where(visible_row, scores.float(), torch.zeros_like(scores.float()))
        probabilities = torch.softmax(safe_scores, dim=-1)
        probabilities = torch.where(
            visible_row, probabilities, torch.zeros_like(probabilities)
        ).to(query.dtype)
    if dropout:
        probabilities = F.dropout(probabilities, p=dropout, training=module.training)
    context = torch.matmul(probabilities, value)
    return context.transpose(1, 2).contiguous(), probabilities


class Plamo3RMSNorm(nn.Module):
    """Offset RMSNorm computed in FP32 and rounded back before the affine scale."""

    def __init__(self, width: int, eps: float, offset: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = float(eps)
        self.offset = float(offset)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        values = hidden_states.float()
        normalized = values * torch.rsqrt(
            values.square().mean(dim=-1, keepdim=True) + self.eps
        )
        normalized = normalized.to(dtype)
        return normalized * (self.weight.to(dtype) + self.offset)


class Plamo3Embedding(nn.Embedding):
    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        return super().forward(input_ids) * math.sqrt(self.embedding_dim)


class Plamo3RotaryEmbedding(PatternRotaryEmbedding):
    """PLaMo 3 rotary patterns: split-half ordinary and YaRN frequencies."""

    layout = SPLIT_HALF

    def __init__(self, config: Plamo3Config, device=None):
        super().__init__(
            config,
            device=device,
            layer_types=list(dict.fromkeys(config.layer_types)),
        )

    def compute_frequencies(self, kind, device=None):
        parameters = self.config.rope_parameters[kind]
        head_dim = self.config.head_dim
        theta = float(parameters["rope_theta"])
        exponents = (
            torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
            / head_dim
        )
        ordinary = 1.0 / (theta**exponents)
        if parameters["rope_type"] == "default":
            return ordinary, 1.0

        factor = float(parameters["factor"])
        original = int(parameters["original_max_position_embeddings"])
        beta_fast = float(parameters["beta_fast"])
        beta_slow = float(parameters["beta_slow"])
        truncate = bool(parameters["truncate"])
        log_theta = math.log(theta)
        low = head_dim * math.log(original / (2.0 * math.pi * beta_fast)) / (
            2.0 * log_theta
        )
        high = head_dim * math.log(original / (2.0 * math.pi * beta_slow)) / (
            2.0 * log_theta
        )
        if truncate:
            low = math.floor(low)
            high = math.ceil(high)
        ramp = (
            (torch.arange(head_dim // 2, dtype=torch.float32, device=device) - low)
            / (high - low)
        ).clamp(0.0, 1.0)
        frequencies = ordinary * (1.0 - ramp + ramp / factor)
        attention_factor = float(parameters["attention_factor"])
        return frequencies, attention_factor


class Plamo3MLP(nn.Module):
    def __init__(self, config: Plamo3Config):
        super().__init__()
        self.fused_gate_up = nn.Linear(
            config.hidden_size, 2 * config.intermediate_size, bias=False
        )
        self.down = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        fused = self.fused_gate_up(hidden_states)
        gate, up = fused.chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Plamo3Attention(nn.Module):
    def __init__(self, config: Plamo3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.heads = config.attention_heads
        self.kv_heads = config.key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.heads // self.kv_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None

        q_width = self.heads * self.head_dim
        kv_width = self.kv_heads * self.head_dim
        self.fused_qkv = nn.Linear(
            config.hidden_size, q_width + 2 * kv_width, bias=False
        )
        self.q_norm = Plamo3RMSNorm(self.head_dim, config.rms_norm_eps, 1.0)
        self.k_norm = Plamo3RMSNorm(self.head_dim, config.rms_norm_eps, 1.0)
        self.out = nn.Linear(q_width, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        layer_type: str | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        rotary_emb: Plamo3RotaryEmbedding | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, sequence_length, _ = hidden_states.shape
        qkv = self.fused_qkv(hidden_states)
        q_width = self.heads * self.head_dim
        kv_width = self.kv_heads * self.head_dim
        query = qkv[..., :q_width].view(
            batch, sequence_length, self.heads, self.head_dim
        ).transpose(1, 2)
        key = qkv[..., q_width : q_width + kv_width].view(
            batch, sequence_length, self.kv_heads, self.head_dim
        ).transpose(1, 2)
        value = qkv[..., q_width + kv_width :].view(
            batch, sequence_length, self.kv_heads, self.head_dim
        ).transpose(1, 2)

        query = self.q_norm(query)
        key = self.k_norm(key)

        if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4:
            mask_queries, mask_keys = attention_mask.shape[-2:]
            key_length, key_offset = (
                cache.get_mask_sizes(sequence_length, self.layer_idx)
                if cache is not None
                else (sequence_length, 0)
            )
            query_offset = 0
            if mask_queries > sequence_length and cache is not None:
                query_offset = cache.get_seq_length(self.layer_idx)
            if mask_keys <= key_length:
                key_offset = 0
            attention_mask = attention_mask[
                ..., query_offset : query_offset + sequence_length, key_offset : key_offset + key_length
            ]

        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)

        key_length = key.shape[-2]
        if position_embeddings is not None:
            cos, sin = position_embeddings
            if cos.shape[-2] < key_length:
                raise ValueError(
                    "Captured rotary inputs do not cover the cached key sequence"
                )
            key_cos = cos[:, cos.shape[-2] - key_length :, :]
            key_sin = sin[:, sin.shape[-2] - key_length :, :]
        else:
            if rotary_emb is None:
                raise ValueError(
                    "PLaMo 3 attention requires position_embeddings or rotary_emb"
                )
            device = hidden_states.device
            key_positions = torch.arange(
                key_length, device=device, dtype=torch.long
            ).unsqueeze(0).expand(batch, -1)
            kind = self.layer_type if layer_type is None else layer_type
            key_cos, key_sin = rotary_emb(hidden_states, key_positions, kind)

        query_cos = key_cos[:, key_cos.shape[-2] - sequence_length :, :]
        query_sin = key_sin[:, key_sin.shape[-2] - sequence_length :, :]
        key = apply_rotary(key, key_cos.unsqueeze(1), key_sin.unsqueeze(1))
        query = apply_rotary(query, query_cos.unsqueeze(1), query_sin.unsqueeze(1))

        backend = attention_backend_name(self.config._attn_implementation)
        if backend == "sdpa" and attention_mask is not None and attention_mask.dtype != torch.bool:
            if attention_mask.is_floating_point():
                visible = attention_mask > torch.finfo(attention_mask.dtype).min
                attention_mask = attention_mask.masked_fill(~visible, float("-inf")).to(query.dtype)
            else:
                attention_mask = attention_mask != 0
        if backend == "flex_attention":
            # A decode tile must fit the sparse mask's 128-token blocks.
            kwargs.setdefault("kernel_options", {"BLOCK_M": 128, "BLOCK_N": 128})

        attention = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        context, weights = attention(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=0.0,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        output = self.out(context.reshape(batch, sequence_length, -1))
        return output, weights


class Plamo3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Plamo3Config, layer_idx: int):
        super().__init__()
        self.self_attn = Plamo3Attention(config, layer_idx)
        self.input_layernorm = Plamo3RMSNorm(
            config.hidden_size, config.rms_norm_eps, 1.0
        )
        self.post_attention_layernorm = Plamo3RMSNorm(
            config.hidden_size, config.rms_norm_eps, 0.2
        )
        self.pre_feedforward_layernorm = Plamo3RMSNorm(
            config.hidden_size, config.rms_norm_eps, 1.0
        )
        self.mlp = Plamo3MLP(config)
        self.post_feedforward_layernorm = Plamo3RMSNorm(
            config.hidden_size, config.rms_norm_eps, 5.0**-1.5
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        layer_type: str | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        rotary_emb: Plamo3RotaryEmbedding | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        attended, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            layer_type=layer_type,
            position_embeddings=position_embeddings,
            rotary_emb=rotary_emb,
            **kwargs,
        )
        hidden_states = residual + self.post_attention_layernorm(attended)
        residual = hidden_states
        hidden_states = self.mlp(
            self.pre_feedforward_layernorm(hidden_states)
        )
        return residual + self.post_feedforward_layernorm(hidden_states)


class Plamo3PreTrainedModel(TypedPreTrainedModel):
    config_class = Plamo3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Plamo3DecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Plamo3DecoderLayer,
        "attentions": Plamo3Attention,
    }
    _checkpoint_conversion_mapping = LOAD_CONVERSION_MAPPING

    @classmethod
    def _load_pretrained_model(
        cls,
        model,
        state_dict,
        checkpoint_files,
        load_config,
        expected_keys=None,
    ):
        selected = replace(
            load_config,
            weight_mapping=[
                *LOAD_CONVERSION_MAPPING,
                *(load_config.weight_mapping or ()),
            ],
        )
        return super()._load_pretrained_model(
            model, state_dict, checkpoint_files, selected, expected_keys
        )

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        """Write canonical runtime keys; released spellings are load-only."""

        return super().save_pretrained(
            *args, save_original_format=save_original_format, **kwargs
        )

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, Plamo3RMSNorm):
            init.zeros_(module.weight)
        elif isinstance(module, Plamo3RotaryEmbedding):
            module.reset_frequencies()


class Plamo3Model(Plamo3PreTrainedModel):
    def __init__(self, config: Plamo3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        embedding_type = Plamo3Embedding if config.scale_embedding else nn.Embedding
        self.token_embedding = embedding_type(
            config.vocab, config.hidden_size, padding_idx=self.padding_idx
        )
        self.layers = nn.ModuleList(
            Plamo3DecoderLayer(config, layer_idx)
            for layer_idx in range(config.layers_hidden)
        )
        self.final_layernorm = Plamo3RMSNorm(
            config.hidden_size, config.rms_norm_eps, 1.0
        )
        self.rotary_emb = Plamo3RotaryEmbedding(config)
        self.gradient_checkpointing = False
        describe_text_model(self)
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value: nn.Module):
        self.token_embedding = inherit_module_node(self.token_embedding, value)
        describe_text_model(self)

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")

        if self.gradient_checkpointing and self.training:
            use_cache = False
            cache = None

        if cache is not None and not isinstance(cache, DynamicCache) and not is_dispatch_cache(cache):
            raise TypeError(
                "Plamo3 supports package DynamicCache or its dispatch view only"
            )

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        elif isinstance(cache, DynamicCache) and not cache.layers:
            cache.layers = DynamicCache(config=self.config).layers

        if input_ids is not None:
            hidden_states = self.token_embedding(input_ids)
        else:
            hidden_states = inputs_embeds

        batch, sequence_length, _ = hidden_states.shape
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(
                offset,
                offset + sequence_length,
                device=hidden_states.device,
            ).unsqueeze(0)

        layer_types = self.config.layer_types
        kinds = tuple(dict.fromkeys(layer_types))
        if isinstance(attention_mask, dict):
            masks = {kind: attention_mask[kind] for kind in kinds}
        else:
            masks = {}
            mask_cache = (
                cache
                if cache is not None and cache.get_seq_length() > 0
                else None
            )
            for kind in kinds:
                first_layer = layer_types.index(kind)
                if kind == "sliding_attention":
                    masks[kind] = create_sliding_window_causal_mask(
                        self.config,
                        hidden_states,
                        attention_mask,
                        mask_cache,
                        position_ids,
                        layer_idx=first_layer,
                    )
                else:
                    masks[kind] = create_causal_mask(
                        self.config,
                        hidden_states,
                        attention_mask,
                        mask_cache,
                        position_ids,
                        layer_idx=first_layer,
                    )

        rotary_embeddings = {}
        for kind in kinds:
            first_layer = layer_types.index(kind)
            if cache is not None:
                key_length = cache.get_mask_sizes(
                    sequence_length, first_layer
                )[0]
            else:
                key_length = sequence_length
            inv_freq = self.rotary_emb.get_buffer(f"{kind}_inv_freq")
            rotary_device = inv_freq.device
            positions = torch.arange(
                key_length, device=rotary_device, dtype=torch.long
            ).unsqueeze(0).expand(batch, -1)
            rotary_input = (
                hidden_states
                if hidden_states.device == rotary_device
                else torch.empty(
                    (), dtype=hidden_states.dtype, device=rotary_device
                )
            )
            cos, sin = self.rotary_emb(rotary_input, positions, kind)
            rotary_embeddings[kind] = (
                cos.to(hidden_states.device),
                sin.to(hidden_states.device),
            )

        for layer, kind in zip(self.layers, layer_types, strict=True):
            position_embeddings = rotary_embeddings[kind]
            if position_embeddings[0].device != hidden_states.device:
                position_embeddings = (
                    position_embeddings[0].to(hidden_states.device),
                    position_embeddings[1].to(hidden_states.device),
                )
            hidden_states = layer(
                hidden_states,
                attention_mask=masks[kind],
                position_ids=position_ids,
                cache=cache,
                layer_type=kind,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        return BaseModelOutputWithPast(
            last_hidden_state=self.final_layernorm(hidden_states),
            cache=cache if use_cache else None,
        )


class Plamo3ForCausalLM(Plamo3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config: Plamo3Config):
        super().__init__(config)
        self.model = Plamo3Model(config)
        self.vocab_size = config.vocab
        output_rows = ((config.vocab + 15) // 16) * 16
        self.lm_head = nn.Linear(config.hidden_size, output_rows, bias=False)
        describe_text_model(self)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value: nn.Module):
        self.model.token_embedding = inherit_module_node(
            self.model.token_embedding, value
        )
        describe_text_model(self)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module):
        self.lm_head = inherit_module_node(self.lm_head, new_embeddings)
        describe_text_model(self)

    def get_decoder(self):
        return self.model

    def set_decoder(self, decoder: nn.Module):
        self.model = inherit_module_node(self.model, decoder)
        describe_text_model(self)

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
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
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)[..., : self.vocab_size]
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.vocab_size,
                **kwargs,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "Plamo3Attention",
    "Plamo3DecoderLayer",
    "Plamo3ForCausalLM",
    "Plamo3MLP",
    "Plamo3Model",
    "Plamo3PreTrainedModel",
    "Plamo3RMSNorm",
    "Plamo3RotaryEmbedding",
]
