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
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.model_nodes import describe_multimodal_model, describe_text_model, inherit_module_node
from gptqmodel_torch.pixtral_layers import PixtralVisionRotaryEmbedding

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
        self.scale = nn.Parameter(torch.empty(heads))
        self.bias = nn.Parameter(torch.empty(heads))

    def forward(
        self,
        query_states: torch.Tensor,
        position_ids: torch.Tensor,
        head_dim_first: bool,
    ) -> torch.Tensor:
        log_pos = (position_ids + 1).float().log()
        log_pos = log_pos.to(query_states.dtype)
        scale = self.scale.to(query_states.dtype)
        bias = self.bias.to(query_states.dtype)
        if head_dim_first:
            factor = scale[None, :, None] * log_pos[:, None, :] + bias[None, :, None]
        else:
            factor = scale[None, None, :] * log_pos[:, :, None] + bias[None, None, :]
        return query_states * factor.unsqueeze(-1)


def _apply_rotary_interleaved(
    query: torch.Tensor,
    key: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    half = cos.shape[-1] // 2
    cos = cos[..., :half].unsqueeze(unsqueeze_dim)
    sin = sin[..., :half].unsqueeze(unsqueeze_dim)

    query_even, query_odd = query[..., 0::2], query[..., 1::2]
    rotated_query = torch.cat(
        (query_even * cos - query_odd * sin, query_odd * cos + query_even * sin),
        dim=-1,
    )
    if key is None:
        return rotated_query, None

    key_even, key_odd = key[..., 0::2], key[..., 1::2]
    rotated_key = torch.cat(
        (key_even * cos - key_odd * sin, key_odd * cos + key_even * sin),
        dim=-1,
    )
    return rotated_query, rotated_key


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
        batch_size, seq_length, _ = hidden_states.shape
        query = self.q_input_norm(hidden_states)
        query = self.q(query).view(batch_size, seq_length, self.n_heads, self.head_dim)
        query = self.softmax_scaling(query, position_ids, head_dim_first=False)

        key = self.k_norm(self.k(hidden_states)).unsqueeze(2)
        if self.use_rope:
            cos, sin = position_embeddings
            query_rot, query_pass = torch.split(
                query,
                [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim],
                dim=-1,
            )
            key_rot, key_pass = torch.split(
                key,
                [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim],
                dim=-1,
            )
            query_rot, key_rot = _apply_rotary_interleaved(
                query_rot,
                key_rot,
                cos,
                sin,
                unsqueeze_dim=2,
            )
            query = torch.cat((query_rot, query_pass), dim=-1)
            key = torch.cat((key_rot, key_pass), dim=-1)
        key = key.squeeze(2)
        key = _prepare_indexer_keys(key, attention_mask)
        if cache is not None:
            key = cache.update_compressed_states(key, self.layer_idx, attention_mask, seq_length)

        scores = torch.matmul(query.float(), key.transpose(-1, -2).float().unsqueeze(1))
        scores = F.relu(scores * self.softmax_scale)
        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float()
        weights = weights * self.n_heads**-0.5
        scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        return _select_indexer_tokens(scores, attention_mask, self.index_topk)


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

    def _expand_kv(
        self,
        kv_nope: torch.Tensor,
        k_rot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, seq_length, _ = kv_nope.shape
        key_shape = (
            batch_size,
            seq_length,
            -1,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        expanded = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        k_nope, values = torch.split(
            expanded,
            [self.qk_nope_head_dim, self.v_head_dim],
            dim=-1,
        )
        k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)
        keys = expanded.new_empty(
            *expanded.shape[:-1],
            self.qk_nope_head_dim + self.qk_rope_head_dim,
        )
        keys[..., : self.qk_nope_head_dim].copy_(k_nope)
        keys[..., self.qk_nope_head_dim :].copy_(k_rot)
        return keys, values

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
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)
        queries = self.q(hidden_states).view(query_shape).transpose(1, 2)
        query_nope, query_rot = torch.split(
            queries,
            [self.qk_nope_head_dim, self.qk_rope_head_dim],
            dim=-1,
        )

        if self.is_kv_shared_layer:
            k_nope, k_rot = shared_kv_states[self.kv_source]
        else:
            compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
            kv_nope, k_rot = torch.split(
                compressed_kv,
                [self.kv_lora_rank, self.qk_rope_head_dim],
                dim=-1,
            )
            k_nope = self.kv_a_layernorm(kv_nope).view(
                batch_size,
                1,
                seq_length,
                self.kv_lora_rank,
            )
            k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        if self.use_rope:
            cos, sin = position_embeddings
            if self.is_kv_shared_layer:
                query_rot, _ = _apply_rotary_interleaved(query_rot, None, cos, sin)
            else:
                query_rot, k_rot = _apply_rotary_interleaved(query_rot, k_rot, cos, sin)

        if cache is not None and not self.is_kv_shared_layer:
            k_nope, k_rot = cache.update(k_nope, k_rot, self.layer_idx, kwargs=kwargs)
        if self.store_full_length_kv:
            shared_kv_states[self.kv_source] = (k_nope, k_rot)

        query_states = torch.cat((query_nope, query_rot), dim=-1)
        query_states = self.softmax_scaling(query_states, position_ids, head_dim_first=True)
        key_states, value_states = self._expand_kv(k_nope, k_rot)

        if self.indexer is not None:
            topk_indices = self.indexer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
        else:
            if prev_topk_indices is None:
                raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
            topk_indices = prev_topk_indices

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
        attention_output = attention_output.reshape(batch_size, seq_length, -1).contiguous()
        return self.out(attention_output), attention_weights, topk_indices


class MistralLarge4TextMLP(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig, intermediate_size: int | None = None):
        super().__init__()
        width = config.intermediate_size if intermediate_size is None else intermediate_size
        self.hidden_size = config.hidden_size
        self.intermediate_size = width
        self.gate = nn.Linear(config.hidden_size, width, bias=False)
        self.up = nn.Linear(config.hidden_size, width, bias=False)
        self.down = nn.Linear(width, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(self.act_fn(self.gate(hidden_states)) * self.up(hidden_states))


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
        self.num_group = config.n_group
        self.topk_group = config.topk_group

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.view(-1, self.hidden_dim)
        router_logits = F.linear(flat.float(), self.weight.float())
        scores = router_logits.softmax(-1)
        per_group = self.num_experts // self.num_group
        grouped = scores.view(-1, self.num_group, per_group)
        group_scores = deterministic_topk(grouped, 2, dim=-1, largest=True)[0].sum(dim=-1)
        group_indices = deterministic_topk(
            group_scores,
            self.topk_group,
            dim=-1,
            largest=True,
        )[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_indices, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.num_group, per_group)
            .reshape(-1, self.num_experts)
        )
        candidate_scores = scores.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = deterministic_topk(
            candidate_scores,
            self.top_k,
            dim=-1,
            largest=True,
        )[1]
        topk_weights = scores.gather(1, topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * self.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


@use_experts_implementation
class MistralLarge4TextExperts(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                self.num_experts,
                2 * self.intermediate_dim,
                self.hidden_dim,
            )
        )
        self.down_proj = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_dim,
                self.intermediate_dim,
            )
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(
                current_hidden_states,
                self.down_proj[expert_idx],
            )
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0,
                token_idx,
                current_hidden_states.to(final_hidden_states.dtype),
            )
        return final_hidden_states


class MistralLarge4TextMoE(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        self.config = config
        self.experts = MistralLarge4TextExperts(config)
        self.router = MistralLarge4TextTopkRouter(config)
        self.shared_experts = MistralLarge4TextMLP(
            config=config,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        original_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.router(hidden_states)
        routed = self.experts(
            hidden_states.view(-1, hidden_states.shape[-1]),
            topk_indices,
            topk_weights,
        ).view(*original_shape)
        return routed + self.shared_experts(residuals)


class MistralLarge4TextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: MistralLarge4TextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = MistralLarge4TextAttention(config, layer_idx)
        self.mlp = (
            MistralLarge4TextMoE(config)
            if config.mlp_layer_types[layer_idx] == "sparse"
            else MistralLarge4TextMLP(config)
        )
        self.input_layernorm = MistralLarge4RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = MistralLarge4RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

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
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _, topk_indices = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            prev_topk_indices=prev_topk_indices,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, topk_indices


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
        if isinstance(module, MistralLarge4TextTopkRouter):
            initializer_range = (
                self.config.initializer_range
                if isinstance(self.config, MistralLarge4TextConfig)
                else self.config.text_config.initializer_range
            )
            init.normal_(
                module.weight,
                mean=0.0,
                std=initializer_range,
            )
        elif isinstance(module, MistralLarge4TextExperts):
            initializer_range = (
                self.config.initializer_range
                if isinstance(self.config, MistralLarge4TextConfig)
                else self.config.text_config.initializer_range
            )
            init.normal_(
                module.gate_up_proj,
                mean=0.0,
                std=initializer_range,
            )
            init.normal_(
                module.down_proj,
                mean=0.0,
                std=initializer_range,
            )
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
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = (
                torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
                + past_seen_tokens
            ).unsqueeze(0)

        if not isinstance(attention_mask, dict):
            attention_mask = create_compression_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
            causal_mask_mapping = {"indexed_attention": attention_mask}
        else:
            causal_mask_mapping = attention_mask

        shared_kv_states = KVSharingDict()
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
        topk_indices = None
        for decoder_layer in self.layers[: self.config.layers_hidden]:
            hidden_states, topk_indices = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping["indexed_attention"],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=cache,
                shared_kv_states=shared_kv_states,
                use_cache=use_cache,
                prev_topk_indices=topk_indices,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )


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
        batch_size, patches, _ = hidden_states.shape
        queries = self.q(hidden_states).view(
            batch_size,
            patches,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)
        keys = self.k(hidden_states).view(
            batch_size,
            patches,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)
        values = self.v(hidden_states).view(
            batch_size,
            patches,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)
        cos, sin = position_embeddings
        queries, keys = _apply_rotary_interleaved(queries, keys, cos, sin, unsqueeze_dim=0)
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
        attention_output = attention_output.reshape(batch_size, patches, -1).contiguous()
        return self.out(attention_output), attention_weights


class MistralLarge4VisionMLP(nn.Module):
    def __init__(self, config: MistralLarge4VisionConfig):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(self.act_fn(self.gate(hidden_states)) * self.up(hidden_states))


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
        self.mlp = MistralLarge4VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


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
        if image_sizes is None:
            batch_size, _, height, width = pixel_values.shape
            image_sizes = [(height, width)] * batch_size
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))
        patch_embeds_list = [
            embed[
                ...,
                : (int(size[0]) // self.patch_size),
                : (int(size[1]) // self.patch_size),
            ]
            for embed, size in zip(patch_embeds, image_sizes)
        ]
        patches = torch.cat([patch.flatten(1).T for patch in patch_embeds_list], dim=0).unsqueeze(0)
        hidden_states = self.input_layernorm(patches)

        position_ids = []
        offsets = []
        for patch in patch_embeds_list:
            height, width = patch.shape[-2:]
            row_positions, column_positions = torch.meshgrid(
                torch.arange(height, device=patch.device),
                torch.arange(width, device=patch.device),
                indexing="ij",
            )
            position_ids.append(
                torch.stack(
                    (row_positions.flatten(), column_positions.flatten()),
                    dim=-1,
                )
            )
            offsets.append(torch.arange(height * width, device=patch.device))
        positions = torch.cat(position_ids, dim=0)
        position_embeddings = self.rotary_emb(hidden_states, positions)
        attention_mask = create_bidirectional_mask(
            self.config,
            hidden_states,
            attention_mask=None,
            position_ids=torch.cat(offsets).unsqueeze(0),
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states)


class MistralLarge4PatchMerger(nn.Module):
    def __init__(self, config: MistralLarge4Config):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.vision_config.patch_size
        hidden_size = config.vision_config.hidden_size
        self.merging_layer = nn.Linear(
            hidden_size * self.spatial_merge_size**2,
            hidden_size,
            bias=False,
        )

    def forward(
        self,
        image_features: torch.Tensor,
        image_sizes: torch.Tensor | list[list[int]],
    ) -> torch.Tensor:
        grids = [
            (int(size[0]) // self.patch_size, int(size[1]) // self.patch_size)
            for size in image_sizes
        ]
        tokens_per_image = [height * width for height, width in grids]
        width = image_features.shape[-1]
        permuted_tensors = []
        for image_index, image_tokens in enumerate(
            image_features.split(tokens_per_image, dim=0)
        ):
            height, width_grid = grids[image_index]
            image_grid = (
                image_tokens.view(height, width_grid, width)
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            patches = F.unfold(
                image_grid,
                kernel_size=self.spatial_merge_size,
                stride=self.spatial_merge_size,
            )
            patches = patches.view(
                width * self.spatial_merge_size**2,
                -1,
            ).t()
            permuted_tensors.append(patches)
        merged = torch.cat(permuted_tensors, dim=0)
        return self.merging_layer(merged)


class MistralLarge4MultiModalProjector(nn.Module):
    def __init__(self, config: MistralLarge4Config):
        super().__init__()
        self.norm = MistralLarge4RMSNorm(
            config.vision_config.hidden_size,
            eps=config.text_config.rms_norm_eps,
        )
        self.patch_merger = MistralLarge4PatchMerger(config)
        self.num_feature_layers = (
            1
            if isinstance(config.vision_feature_layer, int)
            else len(config.vision_feature_layer)
        )
        self.linear_1 = nn.Linear(
            config.vision_config.hidden_size * self.num_feature_layers,
            config.text_config.hidden_size,
            bias=config.multimodal_projector_bias,
        )
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.hidden_size,
            bias=config.multimodal_projector_bias,
        )

    def forward(
        self,
        image_features: torch.Tensor | list[torch.Tensor],
        image_sizes: torch.Tensor | list[list[int]],
    ) -> torch.Tensor:
        # Only linear_1 consumes the combined width of multiple vision layers.
        if isinstance(image_features, list):
            image_features = torch.cat(
                [self.patch_merger(self.norm(layer), image_sizes) for layer in image_features],
                dim=-1,
            )
        else:
            image_features = self.patch_merger(self.norm(image_features), image_sizes)
        hidden_states = self.linear_1(image_features)
        hidden_states = self.act(hidden_states)
        return self.linear_2(hidden_states)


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
        if image_sizes is None:
            height, width = pixel_values.shape[-2:]
            image_sizes = [(height, width)] * pixel_values.shape[0]
        image_outputs = self.vision_tower(
            pixel_values,
            image_sizes=image_sizes,
            return_dict=True,
            **kwargs,
        )
        if isinstance(vision_feature_layer, int):
            selected_features = image_outputs.hidden_states[vision_feature_layer].squeeze(0)
        else:
            selected_features = [image_outputs.hidden_states[index].squeeze(0) for index in vision_feature_layer]
        image_features = self.multi_modal_projector(selected_features, image_sizes)
        downsample_ratio = (
            self.vision_tower.patch_size * self.config.spatial_merge_size
        )
        split_sizes = (
            torch.as_tensor(image_sizes, device=image_features.device)
            // downsample_ratio
        ).prod(dim=-1).tolist()
        image_outputs.pooler_output = torch.split(
            image_features,
            split_sizes,
        )
        return image_outputs

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor,
    ) -> torch.Tensor:
        if input_ids is None:
            image_token = torch.full(
                (),
                self.config.image_token_index,
                dtype=torch.long,
                device=inputs_embeds.device,
            )
            special_image_mask = (
                inputs_embeds == self.get_input_embeddings()(image_token)
            ).all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_index
        n_image_tokens = special_image_mask.sum()
        n_image_features = image_features.shape[0] * image_features.shape[1]
        special_image_mask = special_image_mask.unsqueeze(-1).to(
            inputs_embeds.device
        )
        torch_compilable_check(
            n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
            (
                "Image features and image tokens do not match, "
                f"tokens: {n_image_tokens}, features: {n_image_features}"
            ),
        )
        return special_image_mask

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
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if pixel_values is not None and mm_encoder_outputs is not None:
            raise ValueError(
                "You cannot specify both pixel_values and mm_encoder_outputs at the same time"
            )
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        encoder_outputs = (
            mm_encoder_outputs if mm_encoder_outputs is not None else {}
        )
        if encoder_outputs.get("image") is None and pixel_values is not None:
            encoder_outputs["image"] = self.get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
                image_sizes=image_sizes,
                return_dict=True,
            )

        if encoder_outputs.get("image") is not None:
            image_features = torch.cat(
                encoder_outputs["image"].pooler_output,
                dim=0,
            ).to(
                inputs_embeds.device,
                inputs_embeds.dtype,
            )
            special_image_mask = self.get_placeholder_mask(
                input_ids,
                inputs_embeds=inputs_embeds,
                image_features=image_features,
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                special_image_mask,
                image_features,
            )

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        return MistralLarge4ModelOutputWithPast(
            **outputs,
            image_outputs=encoder_outputs.get("image"),
        )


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
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(
            outputs.last_hidden_state,
            logits_to_keep,
        )
        logits = self.lm_head(hidden_states)
        if (
            self.final_logit_softcapping is not None
            and self.final_logit_softcapping > 0
        ):
            logits = torch.tanh(
                logits / self.final_logit_softcapping
            ) * self.final_logit_softcapping

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab,
                **kwargs,
            )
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
