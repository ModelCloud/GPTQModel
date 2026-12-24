# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Transformers 5.26.0 reference: Copyright 2026 HuggingFace Inc. team. All rights reserved.
# GPT-QModel changes include canonical names and local runtime integration. See NOTICE.
"""Mistral-Large-4 text decoder, Pixtral vision tower and multimodal wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Unpack

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.utils.deterministic_order import deterministic_topk
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import eager_gqa_forward
from gptqmodel_torch.llama_layers import GatedMLP, LlamaRMSNorm
from gptqmodel_torch.model_nodes import describe_multimodal_model, describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_prefix, softcap_logits
from gptqmodel_torch.pixtral_layers import (
    Mistral3MultiModalProjector,
    Mistral3PatchMerger,
    PixtralMLP,
    PixtralVisionRotaryEmbedding,
)

from ..model_entry import TypedPreTrainedModel
from ..native.auto.checkpoint import canonical_checkpoint_load_config
from ..rope_parameters import yarn_apply_mscale
from ..rotary import SPLIT_HALF, RotaryEmbedding
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPooling,
    Cache,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    KVSharingDict,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    OutputRecorder,
    TransformersKwargs,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    create_compression_mask,
    deprecate_kwarg,
    load_pretrained_model,
    merge_with_config_defaults,
    select_hidden_states,
    slice_logits_to_keep,
    torch_compilable_check,
    use_experts_implementation,
)
from ..runtime import initialization as init
from ..runtime.conversion_mapping import get_model_conversion_mapping
from ..runtime.masking import build_attention_mask_from_topk
from .configuration_mistral_large4 import (
    MistralLarge4Config,
    MistralLarge4TextConfig,
    MistralLarge4VisionConfig,
)


VISION_NORM_EPS = 1e-5


class MistralLarge4RMSNorm(LlamaRMSNorm):
    pass


class MistralLarge4TextRotaryEmbedding(RotaryEmbedding):
    """YaRN inverse frequencies with a learned per-frequency LeRoPE gain."""

    layout = SPLIT_HALF

    def __init__(self, config: MistralLarge4TextConfig, device=None):
        super().__init__(config, device=device)
        self.alpha = nn.Parameter(torch.zeros_like(self.inv_freq, dtype=torch.float32))

    def active_inv_freq(self):
        return self.inv_freq.to(dtype=torch.float32) * self.alpha.to(dtype=torch.float32).exp()


class MistralLarge4TextSoftmaxScaling(nn.Module):
    def __init__(self, heads: int):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(heads))
        self.bias = nn.Parameter(torch.ones(heads))

    def forward(
        self,
        query_states: torch.Tensor,
        position_ids: torch.Tensor,
        head_dim_first: bool,
    ) -> torch.Tensor:
        dtype = query_states.dtype
        log_pos = torch.log(position_ids.to(torch.float32) + 1.0).to(dtype)
        scale = self.scale.to(dtype)
        bias = self.bias.to(dtype)
        if head_dim_first:
            factor = scale.view(1, -1, 1) * log_pos.unsqueeze(1) + bias.view(1, -1, 1)
        else:
            factor = scale.view(1, 1, -1) * log_pos.unsqueeze(-1) + bias.view(1, 1, -1)
        return query_states * factor.unsqueeze(-1)


def _embed_tokens(embedding, input_ids, inputs_embeds):
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
    return embedding(input_ids) if inputs_embeds is None else inputs_embeds


def _prepare_indexer_keys(keys: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    batch_size, seq_length, width = keys.shape
    capacity = attention_mask.shape[-1] - 1 if attention_mask.ndim == 1 else seq_length
    counts = torch.atleast_2d(attention_mask[..., -(seq_length + 1) :])
    slots = (counts[:, 1:] - counts[:, :1] - 1).clamp_min(0)
    valid = counts.diff(dim=1) > 0
    compacted = keys.new_zeros(batch_size, capacity, width)
    compacted.scatter_add_(1, slots[..., None].expand_as(keys), keys.masked_fill(~valid[..., None], 0))
    return compacted


def _select_topk_indices(scores: torch.Tensor, budget: int) -> torch.Tensor:
    count = min(budget, scores.shape[-1])
    top_scores, indices = deterministic_topk(scores, count, dim=-1, largest=True)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def _select_indexer_tokens(
    scores: torch.Tensor,
    attention_mask: torch.Tensor,
    budget: int,
) -> torch.Tensor:
    attention_mask = torch.atleast_2d(attention_mask)
    counts = attention_mask[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    first_token = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]

    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_token) | (candidates >= query_counts)
    masked_scores = scores.masked_fill(invalid, float("-inf"))
    indices = _select_topk_indices(masked_scores, budget)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    physical = torch.searchsorted(
        attention_mask,
        indices.flatten(1),
        right=True,
        out_int32=True,
    ).reshape_as(indices) - 1 + attention_mask[0, 0]
    return physical


class MistralLarge4TextIndexer(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.use_rope = bool(config.no_rope_layers[layer_idx])
        self.q = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        self.softmax_scale = self.head_dim**-0.5
        self.q_input_norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.softmax_scaling = MistralLarge4TextSoftmaxScaling(self.n_heads)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        seq_length = hidden_states.size(1)
        heads = self.q(self.q_input_norm(hidden_states)).unflatten(-1, (self.n_heads, self.head_dim))
        query = self.softmax_scaling(heads, position_ids, head_dim_first=False)
        key = self.k_norm(self.k(hidden_states))
        if self.use_rope:
            # Index keys have one vector per token, shared by all query heads.
            cos, sin = position_embeddings
            key = apply_rotary_prefix(key, cos, sin, input_interleaved=True)
            query = apply_rotary_prefix(query, cos.unsqueeze(2), sin.unsqueeze(2), input_interleaved=True)
        key = _prepare_indexer_keys(key, attention_mask)
        if cache is not None:
            key = cache.update_compressed_states(key, self.layer_idx, attention_mask, seq_length)

        # A single key bank serves all query heads. Reduce their positive
        # correlations with the per-token learned mixing coefficients.
        correlations = query.float() @ key.float().transpose(1, 2)[:, None]
        positive = (correlations * self.softmax_scale).relu()
        mixing = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float()
        mixed = (mixing * self.n_heads**-0.5).unsqueeze(2) @ positive
        return _select_indexer_tokens(mixed.squeeze(2), attention_mask, self.index_topk)


class MistralLarge4TextAttention(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.use_rope = bool(config.no_rope_layers[layer_idx])
        sharing_mode = config.kv_sharing_modes[layer_idx]
        source_layer = config.kv_source_layers[layer_idx]
        self.kv_source = str(source_layer)
        self.is_kv_shared_layer = source_layer != layer_idx
        self.store_full_length_kv = sharing_mode == "store"
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.attention_heads
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.qk_rope_head_dim = config.qk_rope_head_dim if self.use_rope else 0
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim + (
            0 if self.use_rope else config.qk_rope_head_dim
        )
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.is_causal = True
        self.kv_a_proj_with_mqa = (
            nn.Linear(
                self.hidden_size,
                config.kv_lora_rank + self.qk_rope_head_dim,
                bias=config.attention_bias,
            )
            if not self.is_kv_shared_layer
            else None
        )
        self.kv_a_layernorm = (
            MistralLarge4RMSNorm(config.kv_lora_rank, eps=config.rms_norm_eps)
            if not self.is_kv_shared_layer
            else None
        )
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.out = nn.Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.q = nn.Linear(self.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
        self.softmax_scaling = MistralLarge4TextSoftmaxScaling(self.num_heads)
        self.skip_topk = config.indexer_types[layer_idx] == "shared"
        self.indexer = None if self.skip_topk else MistralLarge4TextIndexer(config, layer_idx)
        self.scaling = yarn_apply_mscale(
            config.rope_parameters,
            self.qk_head_dim**-0.5,
        )

    def _latent_pair(self, hidden_states, tables, shared, cache, kwargs):
        # The producer owns normalization, rotation and the only cache write.
        if self.is_kv_shared_layer:
            return shared[self.kv_source]

        packed = self.kv_a_proj_with_mqa(hidden_states)
        latent = self.kv_a_layernorm(packed[..., :self.kv_lora_rank]).unsqueeze(1)
        position = packed[..., self.kv_lora_rank:].unsqueeze(1)
        if self.use_rope:
            position = apply_rotary_prefix(position, *tables, input_interleaved=True)
        pair = (latent, position)
        if cache is not None:
            pair = cache.update(latent, position, self.layer_idx, kwargs=kwargs)
        if self.store_full_length_kv:
            shared[self.kv_source] = pair
        return pair

    def _expand_kv(self, latent, position):
        # Each reader has independent projection weights, even for shared latents.
        width = self.qk_nope_head_dim + self.v_head_dim
        heads = self.kv_b_proj(latent).squeeze(1).unflatten(-1, (self.num_heads, width)).transpose(1, 2)
        content = heads[..., :self.qk_nope_head_dim]
        values = heads[..., self.qk_nope_head_dim:]
        if not self.use_rope:
            return content.contiguous(), values
        return torch.cat((content, position.expand(-1, self.num_heads, -1, -1)), dim=-1), values

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        shared_kv_states: KVSharingDict,
        position_ids: torch.Tensor,
        cache: Cache | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        query = self.q(hidden_states).unflatten(-1, (self.num_heads, self.qk_head_dim)).transpose(1, 2)
        tables = None
        if self.use_rope:
            tables = tuple(table.unsqueeze(1) for table in position_embeddings)
            offset = self.qk_nope_head_dim
            rotated = apply_rotary_prefix(query[..., offset:], *tables, input_interleaved=True)
            query = torch.cat((query[..., :offset], rotated), dim=-1)
        query_states = self.softmax_scaling(query, position_ids, head_dim_first=True)
        pair = self._latent_pair(hidden_states, tables, shared_kv_states, cache, kwargs)
        key_states, value_states = self._expand_kv(*pair)

        topk_indices = prev_topk_indices
        if self.skip_topk:
            if topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
        else:
            topk_indices = self.indexer(
                hidden_states, position_embeddings, position_ids, attention_mask, cache=cache, **kwargs
            )

        topk_mask = build_attention_mask_from_topk(
            self.config,
            topk_indices=topk_indices,
            query_states=query_states,
            kv_length=key_states.shape[2],
        )
        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation,
            eager_gqa_forward,
        )
        attention_output, attention_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            topk_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            indices=topk_indices,
            position_ids=position_ids,
            **kwargs,
        )
        attention_output = attention_output.flatten(2).contiguous()
        return self.out(attention_output), attention_weights, topk_indices


class MistralLarge4TextMLP(GatedMLP):
    def __init__(self, config: MistralLarge4TextConfig, intermediate_size: int | None = None):
        width = config.intermediate_size if intermediate_size is None else intermediate_size
        super().__init__(config.hidden_size, width, bias=False, linear=nn.Linear)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states, self.act_fn)


class MistralLarge4TextTopkRouter(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        self.top_k = config.experts_per_token
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(
            torch.zeros(self.num_experts, self.hidden_dim, dtype=torch.float32)
        )
        self.routed_scaling_factor = config.routed_scaling_factor

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Config validation guarantees a single group containing every expert.
        tokens = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(tokens.float(), self.weight.float())
        weights, routes = deterministic_topk(logits.softmax(-1), self.top_k, dim=-1)
        normalized = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return logits, normalized * self.routed_scaling_factor, routes


@use_experts_implementation
class MistralLarge4TextExperts(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        count, width, inner = config.n_routed_experts, config.hidden_size, config.moe_intermediate_size
        self.num_experts, self.hidden_dim, self.intermediate_dim = count, width, inner
        self.gate_up_proj = nn.Parameter(torch.empty(count, inner * 2, width))
        self.down_proj = nn.Parameter(torch.empty(count, width, inner))
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Group only actual routes. The slot order determines the weight lookup,
        # while ascending expert order determines accumulation in activation dtype.
        routes = top_k_index.flatten()
        experts, order = routes.sort(stable=True)
        owners, lengths = torch.unique_consecutive(experts, return_counts=True)
        groups = torch.stack((owners, lengths)).T.tolist()
        if groups and (groups[0][0] < 0 or groups[-1][0] > self.num_experts):
            raise ValueError("Invalid expert route")
        result = torch.zeros_like(hidden_states)
        start = 0
        for expert, count in groups:
            if expert == self.num_experts:  # Padding route
                break
            slots = order.narrow(0, start, count)
            start += count
            rows = slots // top_k_index.size(1)
            inputs = hidden_states.index_select(0, rows)
            projected = F.linear(inputs, self.gate_up_proj[expert])
            gate, up = projected.split(self.intermediate_dim, dim=-1)
            values = F.linear(self.act_fn(gate) * up, self.down_proj[expert])
            weights = top_k_weights.reshape(-1, 1).index_select(0, slots)
            result.index_add_(0, rows, (values * weights).to(result.dtype))
        return result


class MistralLarge4TextMoE(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        experts = MistralLarge4TextExperts(config)
        router = MistralLarge4TextTopkRouter(config)
        shared_width = config.moe_intermediate_size * config.n_shared_experts
        shared_experts = MistralLarge4TextMLP(
            config=config,
            intermediate_size=shared_width,
        )
        self.config = config
        self.experts = experts
        self.router = router
        self.shared_experts = shared_experts

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        _logits, weights, routes = self.router(hidden_states)
        mixture = self.experts(tokens, routes, weights).reshape(hidden_states.shape)
        shared = self.shared_experts(hidden_states)
        return (mixture + shared).to(hidden_states.dtype)


class MistralLarge4TextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: MistralLarge4TextConfig, layer_idx: int):
        super().__init__()
        hidden_size = config.hidden_size
        attention = MistralLarge4TextAttention(config, layer_idx)
        is_sparse = config.mlp_layer_types[layer_idx] == "sparse"
        mlp = MistralLarge4TextMoE(config) if is_sparse else MistralLarge4TextMLP(config)
        input_norm = MistralLarge4RMSNorm(hidden_size, eps=config.rms_norm_eps)
        post_attention_norm = MistralLarge4RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.hidden_size = hidden_size
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = input_norm
        self.post_attention_layernorm = post_attention_norm

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        shared_kv_states: KVSharingDict,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normalized = self.input_layernorm(hidden_states)
        update, _, routes = self.self_attn(
            normalized,
            shared_kv_states=shared_kv_states,
            prev_topk_indices=prev_topk_indices,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            use_cache=use_cache,
            cache=cache,
            **kwargs,
        )
        stream = hidden_states + update
        output = stream + self.mlp(self.post_attention_layernorm(stream))
        return output, routes


class MistralLarge4PreTrainedModel(TypedPreTrainedModel):
    config_class = MistralLarge4Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["MistralLarge4TextDecoderLayer", "MistralLarge4VisionLayer"]
    _supports_sdpa = True
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = True
    _can_compile_fullgraph = True
    _keep_in_fp32_modules_strict = ["rotary_emb", "mlp.router.weight"]
    _keep_in_fp32_modules = ["indexer.weights_proj"]
    _keys_to_ignore_on_load_unexpected = [r"mtp_dspark\..*"]

    def post_init(self):
        super().post_init()
        self._weight_conversions = get_model_conversion_mapping(self, add_legacy=False)
    input_modalities = ("text", "image")

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        return super().save_pretrained(*args, save_original_format=save_original_format, **kwargs)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (MistralLarge4TextTopkRouter, MistralLarge4TextExperts)):
            text = self.config if isinstance(self.config, MistralLarge4TextConfig) else self.config.text_config
            for weight in module.parameters(recurse=False):
                init.normal_(weight, mean=0.0, std=text.initializer_range)
        elif isinstance(module, MistralLarge4TextRotaryEmbedding):
            init.zeros_(module.alpha)
        elif isinstance(module, MistralLarge4TextSoftmaxScaling):
            init.zeros_(module.scale)
            init.ones_(module.bias)


class MistralLarge4TextModel(MistralLarge4PreTrainedModel):
    config_class = MistralLarge4TextConfig
    _can_record_outputs = {
        "hidden_states": MistralLarge4TextDecoderLayer,
        "attentions": MistralLarge4TextAttention,
        "router_logits": OutputRecorder(MistralLarge4TextTopkRouter, index=0),
    }

    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(
            config.vocab,
            config.hidden_size,
            self.padding_idx,
        )
        self.layers = nn.ModuleList(
            [
                MistralLarge4TextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.layers_hidden)
            ]
        )
        self.norm = MistralLarge4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = MistralLarge4TextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        stream = _embed_tokens(self.token_embedding, input_ids, inputs_embeds)
        if cache is None and use_cache:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = 0 if cache is None else cache.get_seq_length()
            position_ids = torch.arange(start, start + stream.size(1), device=stream.device)[None]

        if isinstance(attention_mask, dict):
            mask = attention_mask["indexed_attention"]
        else:
            mask = create_compression_mask(
                config=self.config, inputs_embeds=stream, attention_mask=attention_mask, cache=cache, **kwargs
            )
        if mask.ndim == 2 and mask.size(0) == 1 and stream.size(0) > 1:
            # Both key compaction and searchsorted need one row per sequence.
            mask = mask.expand(stream.size(0), -1).contiguous()
        context = {
            "shared_kv_states": KVSharingDict(),
            "position_ids": position_ids,
            "position_embeddings": self.rotary_emb(stream, position_ids=position_ids),
            "attention_mask": mask,
            "use_cache": use_cache,
            "cache": cache,
        }
        routes = None
        for layer in self.layers:
            stream, routes = layer(stream, prev_topk_indices=routes, **context, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(stream), cache=cache)


@dataclass
class MistralLarge4ModelOutputWithPast(MultimodalMoeBaseModelOutputWithPast):
    @property
    def image_hidden_states(self):
        return None if self.image_outputs is None else self.image_outputs.pooler_output


class MistralLarge4VisionRotaryEmbedding(PixtralVisionRotaryEmbedding):
    rope_type = "axial"
    attention_scaling = 1.0

    @staticmethod
    def compute_axial_rope_parameters(config, **kwargs):
        width = config.head_dim
        base = config.rope_parameters["rope_theta"]
        frequencies = 1.0 / (base ** (torch.arange(0, width, 2, dtype=torch.float32) / width))
        return torch.cat((frequencies[::2], frequencies[1::2])), 1.0

    def rebuild_non_persistent_buffers(self):
        frequencies = self.frequencies()
        return {
            "inv_freq": frequencies,
            "original_inv_freq": frequencies.clone(),
        }


class MistralLarge4VisionAttention(nn.Module):
    def __init__(self, config: MistralLarge4VisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.num_key_value_groups = 1
        self.is_causal = False
        self.scaling = self.head_dim**-0.5
        self.dropout = config.attention_dropout
        self.q = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.k = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.out = nn.Linear(self.embed_dim, self.embed_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        def project(linear):
            return linear(hidden_states).unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

        queries = apply_rotary_prefix(project(self.q), *position_embeddings, input_interleaved=True)
        keys = apply_rotary_prefix(project(self.k), *position_embeddings, input_interleaved=True)
        values = project(self.v)
        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation,
            eager_gqa_forward,
        )
        attention_output, attention_weights = attention_interface(
            self,
            queries,
            keys,
            values,
            attention_mask,
            dropout=0.0 if not self.training else self.dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attention_output = attention_output.flatten(2).contiguous()
        return self.out(attention_output), attention_weights


class MistralLarge4VisionLayer(GradientCheckpointingLayer):
    def __init__(self, config: MistralLarge4VisionConfig):
        super().__init__()
        self.input_layernorm = MistralLarge4RMSNorm(
            config.hidden_size,
            eps=VISION_NORM_EPS,
        )
        self.self_attn = MistralLarge4VisionAttention(config)
        self.post_attention_layernorm = MistralLarge4RMSNorm(
            config.hidden_size,
            eps=VISION_NORM_EPS,
        )
        self.mlp = PixtralMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        update, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            **kwargs,
        )
        stream = hidden_states + update
        return stream + self.mlp(self.post_attention_layernorm(stream))


class MistralLarge4VisionModel(MistralLarge4PreTrainedModel):
    config_class = MistralLarge4VisionConfig
    base_model_prefix = "model"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _can_record_outputs = {
        "hidden_states": MistralLarge4VisionLayer,
        "attentions": MistralLarge4VisionAttention,
    }

    def __init__(self, config: MistralLarge4VisionConfig):
        super().__init__(config)
        self.patch_embedding = nn.Conv2d(
            in_channels=config.channels,
            out_channels=config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.patch_size = config.patch_size
        self.input_layernorm = MistralLarge4RMSNorm(
            config.hidden_size,
            eps=VISION_NORM_EPS,
        )
        self.layers = nn.ModuleList(
            [MistralLarge4VisionLayer(config) for _ in range(config.layers_hidden)]
        )
        self.rotary_emb = MistralLarge4VisionRotaryEmbedding(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.patch_embedding

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        maps = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype))
        if image_sizes is None:
            grids = [maps.shape[-2:]] * len(maps)
        else:
            grids = (torch.as_tensor(image_sizes) // self.patch_size).tolist()

        # Restart the attention position at each image boundary. The same
        # row-major index supplies the two coordinates for axial rotation.
        sequences, offsets, coordinates = [], [], []
        for feature_map, (height, width) in zip(maps, grids, strict=True):
            sequences.append(feature_map[:, :height, :width].flatten(1).T)
            index = torch.arange(height * width, device=maps.device)
            offsets.append(index)
            coordinates.append(torch.stack((index // width, index % width), dim=1))
        hidden_states = self.input_layernorm(torch.cat(sequences)[None])
        position_embeddings = self.rotary_emb(hidden_states, torch.cat(coordinates))
        attention_mask = create_bidirectional_mask(
            self.config, hidden_states, attention_mask=None, position_ids=torch.cat(offsets)[None]
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states)


MistralLarge4PatchMerger = Mistral3PatchMerger


class MistralLarge4MultiModalProjector(Mistral3MultiModalProjector):
    def forward(self, image_features, image_sizes):
        if isinstance(image_features, torch.Tensor):
            return super().forward(image_features, image_sizes)
        # Only the input projection spans more than one vision layer.
        blocks = [self.patch_merger(self.norm(layer), image_sizes) for layer in image_features]
        projected = self.linear_1(torch.cat(blocks, dim=-1))
        return self.linear_2(self.act(projected))


class MistralLarge4Model(MistralLarge4PreTrainedModel):
    config_class = MistralLarge4Config

    def __init__(self, config: MistralLarge4Config):
        super().__init__(config)
        self.vision_tower = MistralLarge4VisionModel(config.vision_config)
        self.multi_modal_projector = MistralLarge4MultiModalProjector(config)
        self.language_model = MistralLarge4TextModel(config.text_config)
        self.post_init()
        describe_multimodal_model(self, tower_paths={"language_model": "text", "vision_tower": "vision"})

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    @merge_with_config_defaults
    @can_return_tuple
    @select_hidden_states("vision_feature_layer")
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.Tensor | None = None,
        vision_feature_layer: int | list[int] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        sizes = image_sizes
        if sizes is None:
            sizes = [tuple(pixel_values.shape[-2:])] * len(pixel_values)
        vision = self.vision_tower(pixel_values, image_sizes=sizes, return_dict=True, **kwargs)
        layers = [vision_feature_layer] if isinstance(vision_feature_layer, int) else vision_feature_layer
        patches = [vision.hidden_states[index][0] for index in layers]
        merged = self.multi_modal_projector(patches[0] if len(patches) == 1 else patches, sizes)
        stride = self.config.spatial_merge_size * self.vision_tower.patch_size
        grid = torch.as_tensor(sizes) // stride
        counts = grid.prod(-1).tolist()
        vision.pooler_output = merged.split(counts)
        return vision

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor,
    ) -> torch.Tensor:
        marker = self.config.image_token_index
        if input_ids is not None:
            locations = input_ids.eq(marker).to(inputs_embeds.device)
        else:
            token = torch.tensor(marker, device=inputs_embeds.device)
            locations = inputs_embeds.eq(self.get_input_embeddings()(token)).all(dim=-1)
        count = locations.sum()
        torch_compilable_check(
            (count == image_features.size(0)) & (inputs_embeds.size(-1) == image_features.size(-1)),
            f"Image features and image tokens do not match, tokens: {count}, features: {image_features.size(0)}",
        )
        return locations[..., None]

    @merge_with_config_defaults
    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        vision_feature_layer: int | list[int] | None = None,
        use_cache: bool | None = None,
        image_sizes: torch.Tensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MistralLarge4ModelOutputWithPast:
        tokens = _embed_tokens(self.get_input_embeddings(), input_ids, inputs_embeds)
        image = None if mm_encoder_outputs is None else mm_encoder_outputs.get("image")
        if pixel_values is not None:
            if mm_encoder_outputs is not None:
                raise ValueError("You cannot specify both pixel_values and mm_encoder_outputs at the same time")
            image = self.get_image_features(
                pixel_values, image_sizes=image_sizes, vision_feature_layer=vision_feature_layer, return_dict=True
            )
        if image is not None:
            patches = torch.cat(image.pooler_output).to(tokens)
            locations = self.get_placeholder_mask(input_ids, tokens, patches)
            tokens = tokens.masked_scatter(locations, patches)

        text = self.language_model(
            inputs_embeds=tokens, cache=cache, use_cache=use_cache,
            attention_mask=attention_mask, position_ids=position_ids, **kwargs,
        )
        return MistralLarge4ModelOutputWithPast(image_outputs=image, **text)


@dataclass
class MistralLarge4CausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    @property
    def image_hidden_states(self):
        return None if self.image_outputs is None else self.image_outputs.pooler_output


class MistralLarge4ForConditionalGeneration(MistralLarge4PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {
        "lm_head.weight": "model.language_model.token_embedding.weight",
    }
    _tp_plan = {"lm_head": "colwise_gather_output"}

    def __init__(self, config: MistralLarge4Config):
        super().__init__(config)
        self.model = MistralLarge4Model(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab,
            bias=False,
        )
        self.final_logit_softcapping = (
            config.text_config.final_logit_softcapping
        )
        self.post_init()
        describe_multimodal_model(
            self, tower_paths={"model.language_model": "text", "model.vision_tower": "vision"}
        )

    def get_output_embeddings(self):
        return self.lm_head

    @staticmethod
    def _load_pretrained_model(
        model,
        state_dict,
        checkpoint_files,
        load_config,
        expected_keys=None,
    ):
        load_config = canonical_checkpoint_load_config(
            model,
            state_dict,
            checkpoint_files,
            load_config,
        )
        return load_pretrained_model(
            model,
            state_dict,
            checkpoint_files,
            load_config,
            expected_keys,
        )

    @merge_with_config_defaults
    @can_return_tuple
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.Tensor | None = None,
        vision_feature_layer: int | list[int] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        return self.model.get_image_features(
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=vision_feature_layer,
            **kwargs,
        )

    @merge_with_config_defaults
    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        image_sizes: torch.Tensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MistralLarge4CausalLMOutputWithPast:
        outputs = self.model(
            input_ids, inputs_embeds=inputs_embeds, position_ids=position_ids, attention_mask=attention_mask,
            cache=cache, use_cache=use_cache, pixel_values=pixel_values, image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs, **kwargs,
        )
        selected = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        cap = self.final_logit_softcapping
        logits = softcap_logits(self.lm_head(selected), cap if cap and cap > 0 else None)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab, **kwargs)
        return MistralLarge4CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            image_outputs=outputs.image_outputs,
        )

    def prepare_inputs_for_generation(self, *args, **kwargs):
        result = super().prepare_inputs_for_generation(*args, **kwargs)
        cache = result.get("cache")
        if cache is not None and cache.get_seq_length() > 0:
            result.pop("pixel_values", None)
            result.pop("image_sizes", None)
            result.pop("mm_encoder_outputs", None)
        return result


__all__ = [
    "MistralLarge4CausalLMOutputWithPast",
    "MistralLarge4Config",
    "MistralLarge4ForConditionalGeneration",
    "MistralLarge4Model",
    "MistralLarge4ModelOutputWithPast",
    "MistralLarge4MultiModalProjector",
    "MistralLarge4PatchMerger",
    "MistralLarge4TextAttention",
    "MistralLarge4TextDecoderLayer",
    "MistralLarge4TextExperts",
    "MistralLarge4TextIndexer",
    "MistralLarge4TextMLP",
    "MistralLarge4TextMoE",
    "MistralLarge4TextModel",
    "MistralLarge4VisionAttention",
    "MistralLarge4VisionLayer",
    "MistralLarge4VisionModel",
]
