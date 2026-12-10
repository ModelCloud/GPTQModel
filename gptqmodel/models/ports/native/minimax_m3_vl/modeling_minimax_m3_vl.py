# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 vision-language decoder with indexed block-sparse attention."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations.moe import use_experts_implementation
from transformers.masking_utils import create_causal_mask, create_compression_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    MoeCausalLMOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults, is_flash_attention_requested
from transformers.utils.output_capturing import OutputRecorder, capture_outputs
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids

from .._qwen_delta import OffsetRMSNorm
from ..auto import NativePreTrainedModel
from ..mistral import modeling_mistral as mistral
from ..mixtral.modeling_mixtral import load_balancing_loss_func
from .configuration_minimax_m3_vl import MiniMaxM3VLConfig, MiniMaxM3VLTextConfig, MiniMaxM3VLVisionConfig


@dataclass
class MiniMaxM3VLModelOutputWithPast(MultimodalMoeBaseModelOutputWithPast):
    pass


@dataclass
class MiniMaxM3VLCausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    pass


class MiniMaxM3VLRMSNorm(OffsetRMSNorm):
    pass


def swiglu(projected, alpha, limit):
    gate, up = projected.chunk(2, dim=-1)
    gate = gate.clamp(max=limit)
    return gate * (alpha * gate).sigmoid() * (up.clamp(-limit, limit) + 1)


class MiniMaxM3VLDenseMLP(nn.Module):
    def __init__(self, config, inner=None):
        super().__init__()
        inner = inner or config.dense_intermediate_size
        self.swiglu_alpha, self.swiglu_limit = config.swiglu_alpha, config.swiglu_limit
        self.gate_up_proj = nn.Linear(config.hidden_size, inner * 2, bias=False)
        self.down = nn.Linear(inner, config.hidden_size, bias=False)

    def forward(self, hidden_states):
        return self.down(swiglu(self.gate_up_proj(hidden_states), self.swiglu_alpha, self.swiglu_limit))


@use_experts_implementation
class MiniMaxM3VLExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.local_experts
        self.hidden_dim, self.intermediate_dim = config.hidden_size, config.intermediate_size
        self.swiglu_alpha, self.swiglu_limit = config.swiglu_alpha, config.swiglu_limit
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))

    def _apply_gate(self, x):
        return swiglu(x, self.swiglu_alpha, self.swiglu_limit)

    @property
    def down_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``down_proj``."""
        return self.down

    def forward(self, hidden_states, top_k_index, top_k_weights):
        routed = torch.zeros_like(hidden_states)
        for i in range(self.num_experts):
            slots, tokens = torch.where(top_k_index.T == i)
            middle = self._apply_gate(F.linear(hidden_states[tokens], self.gate_up_proj[i]))
            values = F.linear(middle, self.down[i]) * top_k_weights[tokens, slots, None]
            routed.index_add_(0, tokens, values.to(routed.dtype))
        return routed


class MiniMaxM3VLTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.experts_per_token
        self.weight = nn.Parameter(torch.empty(config.local_experts, config.hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(config.local_experts))

    def forward(self, hidden_states):
        logits = F.linear(hidden_states, self.weight)
        scores = logits.float().sigmoid()
        ids = (scores + self.e_score_correction_bias).topk(self.top_k, sorted=False).indices
        weights = scores.gather(-1, ids)
        return logits, weights / weights.sum(-1, keepdim=True), ids


class MiniMaxM3VLSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = MiniMaxM3VLTopKRouter(config)
        self.experts = MiniMaxM3VLExperts(config)
        self.shared_experts = MiniMaxM3VLDenseMLP(config, config.shared_intermediate_size)
        self.scaling = config.routed_scaling_factor
        self.jitter = config.router_jitter_noise

    def forward(self, hidden_states):
        tokens = hidden_states.flatten(0, 1)
        if self.training and self.jitter:
            tokens = tokens * torch.empty_like(tokens).uniform_(1 - self.jitter, 1 + self.jitter)
        shared = self.shared_experts(tokens)
        _, weights, ids = self.router(tokens)
        return (shared + self.scaling * self.experts(tokens, ids, weights)).reshape_as(hidden_states)


class MiniMaxM3VLRotaryEmbedding(mistral.MistralRotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        width = config.rotary_dim
        powers = torch.arange(0, width, 2, device=kwargs.get("device"), dtype=torch.float32) / width
        return 1 / config.rope_parameters["rope_theta"] ** powers, 1.0


def rotate_partial(value, cos, sin):
    width = cos.shape[-1]
    rotated, tail = value.split((width, value.size(-1) - width), -1)
    left, right = rotated.chunk(2, -1)
    return torch.cat((rotated * cos + torch.cat((-right, left), -1) * sin, tail), -1)


class MiniMaxM3VLIndexer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads, self.head_dim = config.index_n_heads, config.index_head_dim
        self.block_size, self.local_blocks, self.topk_blocks = (
            config.index_block_size,
            config.index_local_blocks,
            config.index_topk_blocks,
        )
        self.q = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.q_norm = MiniMaxM3VLRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = MiniMaxM3VLRMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        cos, sin = [v.unsqueeze(1) for v in position_embeddings]
        q = self.q_norm(self.q(hidden_states).unflatten(-1, (self.num_heads, self.head_dim))).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states)).unsqueeze(1)
        q, k = rotate_partial(q, cos, sin), rotate_partial(k, cos, sin).squeeze(1)
        length = hidden_states.size(1)
        physical = torch.arange(attention_mask.size(-1), device=k.device) + attention_mask[:, :1]
        if cache is not None:
            k = cache.update_compressed_states(k, self.layer_idx, physical, length)
        total = k.size(1)
        offsets = torch.arange(total, device=k.device)
        first = attention_mask[:, :1]
        positions = physical[:, -length:] - 1
        # Convert physical offsets to the corresponding valid-token boundaries.
        mask_indices = (offsets - first).clamp(0, attention_mask.size(-1) - 2)
        valid_keys = attention_mask.diff(dim=-1).gather(1, mask_indices) > 0
        valid = (offsets <= positions[..., None]) & valid_keys[:, None, :]
        scores = (q.float() @ k.float().unsqueeze(1).transpose(-1, -2)).masked_fill(~valid[:, None], -torch.inf)
        blocks = (
            F.pad(scores, (0, (-total) % self.block_size), value=-torch.inf)
            .unflatten(-1, (-1, self.block_size))
            .amax(-1)
        )
        distance = positions[..., None] // self.block_size - torch.arange(blocks.size(-1), device=k.device)
        local = (distance >= 0) & (distance < self.local_blocks)
        ranks = blocks.masked_fill(local[:, None] & blocks.isfinite(), torch.inf)
        values, ids = ranks.topk(min(self.topk_blocks, ranks.size(-1)), dim=-1)
        ids = ids.masked_fill(values.isneginf(), -1)
        selected = (
            (ids[..., None] * self.block_size + torch.arange(self.block_size, device=k.device))
            .flatten(-2)
            .clamp_min(-1)
        )
        keep = valid[:, None].expand_as(scores).gather(-1, selected.clamp(0, total - 1)) & (selected < total)
        return ids, selected.masked_fill(~keep, -1)


class MiniMaxM3VLAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config, self.layer_idx = config, layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.is_causal = True
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        width = config.hidden_size
        self.q = nn.Linear(width, self.head_dim * config.attention_heads, bias=False)
        self.k = nn.Linear(width, self.head_dim * config.key_value_heads, bias=False)
        self.v = nn.Linear(width, self.head_dim * config.key_value_heads, bias=False)
        self.out = nn.Linear(self.q.out_features, width, bias=False)
        self.q_norm = MiniMaxM3VLRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = MiniMaxM3VLRMSNorm(self.head_dim, config.rms_norm_eps)
        self.indexer = (
            MiniMaxM3VLIndexer(config, layer_idx) if config.layer_types[layer_idx] != "full_attention" else None
        )

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        shape = (*hidden_states.shape[:2], -1, self.head_dim)
        q = self.q_norm(self.q(hidden_states).reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states).reshape(shape)).transpose(1, 2)
        v = self.v(hidden_states).reshape(shape).transpose(1, 2)
        cos, sin = [x.unsqueeze(1) for x in position_embeddings]
        q, k = rotate_partial(q, cos, sin), rotate_partial(k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        if self.indexer is not None:
            _, selected = self.indexer(hidden_states, position_embeddings, attention_mask, cache, **kwargs)
            size = k.size(-2)
            counts = torch.zeros((*selected.shape[:-1], size), device=k.device, dtype=torch.int32)
            counts.scatter_add_(-1, selected.clamp(0, size - 1), ((selected >= 0) & (selected < size)).int())
            attention_mask = torch.where(counts.bool(), q.new_tensor(0), q.new_tensor(torch.finfo(q.dtype).min))
            attention_mask = attention_mask.repeat_interleave(q.size(1) // selected.size(1), dim=1)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, mistral.eager_attention_forward
        )
        values, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(values.reshape(*hidden_states.shape[:2], -1)), weights


class MiniMaxM3VLDecoderLayer(mistral.MistralDecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.self_attn = MiniMaxM3VLAttention(config, layer_idx)
        self.mlp = (
            MiniMaxM3VLDenseMLP if config.mlp_layer_types[layer_idx] == "dense" else MiniMaxM3VLSparseMoeBlock
        )(config)
        self.input_layernorm = MiniMaxM3VLRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = MiniMaxM3VLRMSNorm(config.hidden_size, config.rms_norm_eps)


class MiniMaxM3VLPreTrainedModel(NativePreTrainedModel):
    config_class = MiniMaxM3VLConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_flash_attn = _supports_sdpa = _supports_attention_backend = True
    _can_set_experts_implementation_cached_value = True
    _can_record_outputs = {
        "hidden_states": MiniMaxM3VLDecoderLayer,
        "attentions": MiniMaxM3VLAttention,
        "router_logits": OutputRecorder(MiniMaxM3VLTopKRouter, index=0),
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, MiniMaxM3VLTopKRouter):
            nn.init.normal_(module.weight, std=self.config.get_text_config().initializer_range)
        if isinstance(module, MiniMaxM3VLExperts):
            for weight in (module.gate_up_proj, module.down):
                nn.init.normal_(weight, std=self.config.get_text_config().initializer_range)


class MiniMaxM3VLTextModel(MiniMaxM3VLPreTrainedModel, mistral.MistralModel):
    config_class = MiniMaxM3VLTextConfig
    layer_class, rotary_class, norm_class = MiniMaxM3VLDecoderLayer, MiniMaxM3VLRotaryEmbedding, MiniMaxM3VLRMSNorm

    @deprecate_kwarg("past_key_values", "5.40", new_name="cache")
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
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        offset = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = (torch.arange(x.size(1), device=x.device) + offset).unsqueeze(0)
        masks = (
            attention_mask
            if isinstance(attention_mask, dict)
            else {
                "full_attention": create_causal_mask(self.config, x, attention_mask, cache, position_ids),
                "indexed_attention": create_compression_mask(self.config, x, attention_mask, cache, group_size=1),
            }
        )
        positional = self.rotary_emb(x, position_ids)
        for kind, layer in zip(self.config.layer_types, self.layers):
            x = layer(
                x,
                attention_mask=masks[kind],
                position_embeddings=positional,
                cache=cache,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class MiniMaxM3VLForCausalLM(MiniMaxM3VLPreTrainedModel, mistral.MistralForCausalLM):
    config_class = MiniMaxM3VLTextConfig
    decoder_class = MiniMaxM3VLTextModel

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        logits_to_keep=0,
        **kwargs,
    ):
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        return language_output(self, output, attention_mask, labels, logits_to_keep, MoeCausalLMOutputWithPast, kwargs)


def language_output(model, output, attention_mask, labels, logits_to_keep, output_class, kwargs):
    config = model.config.get_text_config()
    logits = model.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
    loss = (
        model.loss_function(logits=logits, labels=labels, vocab_size=config.vocab, **kwargs)
        if labels is not None
        else None
    )
    aux = None
    if output.router_logits is not None:
        aux = load_balancing_loss_func(
            output.router_logits, config.local_experts, config.experts_per_token, attention_mask
        )
        if loss is not None:
            loss = loss + config.router_aux_loss_coef * aux.to(loss.device)
    multimodal = (
        {k: output.get(k) for k in ("image_outputs", "video_outputs")} if hasattr(output, "image_outputs") else {}
    )
    return output_class(
        logits=logits,
        loss=loss,
        aux_loss=aux,
        cache=output.cache,
        hidden_states=output.hidden_states,
        attentions=output.attentions,
        router_logits=output.router_logits,
        **multimodal,
    )


class MiniMaxM3VLVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.channels, config.hidden_size, kernel, stride=kernel, bias=False)

    def forward(self, hidden_states):
        packed = hidden_states.reshape(-1, self.proj.in_channels, *self.proj.kernel_size)
        return self.proj(packed.to(self.proj.weight.dtype)).flatten(1)


class MiniMaxM3VLVisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rope_type = "axial"
        freq, self.attention_scaling = self.compute_axial_rope_parameters(config)
        self.register_buffer("inv_freq", freq, persistent=False)
        self.register_buffer("original_inv_freq", freq.clone(), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(config, **kwargs):
        pairs = (config.hidden_size // config.attention_heads) // 6
        exponents = torch.arange(pairs, device=kwargs.get("device"), dtype=torch.float32) / pairs
        return 1 / config.rope_parameters["rope_theta"] ** exponents, 1.0

    def forward(self, x, position_ids):
        angles = (position_ids.float().unsqueeze(-1) * self.inv_freq.float()).flatten(1)
        return tuple(torch.cat((p, p), -1).to(x.dtype) for p in (angles.cos(), angles.sin()))


class MiniMaxM3VLVisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_heads = config.attention_heads
        self.num_key_value_groups = 1
        self.is_causal = False
        self.scaling = (config.hidden_size // self.num_heads) ** -0.5
        self.k = nn.Linear(config.hidden_size, config.hidden_size)
        self.v = nn.Linear(config.hidden_size, config.hidden_size)
        self.q = nn.Linear(config.hidden_size, config.hidden_size)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states, cu_seqlens, position_embeddings, max_seqlen=None, **kwargs):
        length = hidden_states.size(0)
        shape = (length, self.num_heads, -1)
        cos, sin = [p.unsqueeze(1) for p in position_embeddings]
        q = rotate_partial(self.q(hidden_states).reshape(shape), cos, sin)
        k = rotate_partial(self.k(hidden_states).reshape(shape), cos, sin)
        v = self.v(hidden_states).reshape(shape)
        q, k, v = [item.transpose(0, 1).unsqueeze(0) for item in (q, k, v)]
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, mistral.eager_attention_forward
        )
        options = dict(
            scaling=self.scaling,
            is_causal=False,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        if is_flash_attention_requested(self.config):
            values, weights = attend(
                self,
                q,
                k,
                v,
                None,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                **options,
            )
        else:
            segments = cu_seqlens.diff().tolist()
            groups = zip(*(item.split(segments, dim=2) for item in (q, k, v)))
            outputs = [attend(self, *group, None, **options) for group in groups]
            values = torch.cat([item[0] for item in outputs], dim=1)
            weights = [item[1] for item in outputs]
        return self.out(values.reshape(length, -1)), weights


class MiniMaxM3VLVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states):
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class MiniMaxM3VLVisionEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.self_attn = MiniMaxM3VLVisionAttention(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = MiniMaxM3VLVisionMLP(config)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        update, _ = self.self_attn(self.input_layernorm(hidden_states).squeeze(0), **kwargs)
        hidden_states = hidden_states + update
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class MiniMaxM3VLVisionModel(MiniMaxM3VLPreTrainedModel):
    config_class = MiniMaxM3VLVisionConfig
    _can_record_outputs = {"hidden_states": MiniMaxM3VLVisionEncoderLayer, "attentions": MiniMaxM3VLVisionAttention}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = MiniMaxM3VLVisionEmbeddings(config)
        self.pre_layrnorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = nn.ModuleList(MiniMaxM3VLVisionEncoderLayer(config) for _ in range(config.layers_hidden))
        self.rotary_emb = MiniMaxM3VLVisionRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, grid_thw, **kwargs):
        patches = self.embeddings(pixel_values)
        pos = get_vision_position_ids(grid_thw, self.config.spatial_merge_size, include_temporal=True, kwargs=kwargs)
        rotary = self.rotary_emb(patches, pos)
        lengths, maximum = get_vision_attention_seqlens(grid_thw, self.config, merge_temporal=True, kwargs=kwargs)
        hidden = self.pre_layrnorm(patches).unsqueeze(0)
        for layer in self.layers:
            hidden = layer(hidden, position_embeddings=rotary, cu_seqlens=lengths, max_seqlen=maximum, **kwargs)
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=hidden[:, 0])


class MiniMaxM3VLMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.text_config.hidden_size
        self.spatial_merge_size = config.vision_config.spatial_merge_size
        self.linear_1 = nn.Linear(config.vision_config.hidden_size, config.projector_hidden_size)
        self.act = ACT2FN["gelu"]
        self.linear_2 = nn.Linear(config.projector_hidden_size, width)
        self.merge_linear_1 = nn.Linear(config.merged_hidden_size, config.projector_hidden_size)
        self.merge_act = ACT2FN["gelu"]
        self.merge_linear_2 = nn.Linear(config.projector_hidden_size, width)

    def forward(self, image_features):
        projected = self.linear_2(self.act(self.linear_1(image_features)))
        merged = projected.reshape(-1, projected.size(-1) * self.spatial_merge_size**2)
        return self.merge_linear_2(self.merge_act(self.merge_linear_1(merged)))


class MiniMaxM3VLModel(MiniMaxM3VLPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = MiniMaxM3VLVisionModel(config.vision_config)
        self.multi_modal_projector = MiniMaxM3VLMultiModalProjector(config)
        self.language_model = MiniMaxM3VLTextModel(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        output = self.vision_tower(pixel_values=pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs)
        features = self.multi_modal_projector(output.last_hidden_state.squeeze(0))
        sizes = image_grid_thw.prod(-1) // self.vision_tower.config.spatial_merge_size**2
        output.pooler_output = features.split(sizes.tolist())
        return output

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features=None, video_features=None):
        masks = []
        for token, features in (
            (self.config.image_token_index, image_features),
            (self.config.video_token_index, video_features),
        ):
            if input_ids is None:
                embedding = self.get_input_embeddings().weight[token]
                match = (inputs_embeds == embedding).all(-1)
            else:
                match = input_ids == token
            mask = match.unsqueeze(-1)
            if features is not None and match.sum() * inputs_embeds.shape[-1] != features.numel():
                raise ValueError("Media feature count differs from the number of placeholder tokens")
            masks.append(mask)
        return tuple(masks)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        media = dict(mm_encoder_outputs or {})
        if pixel_values is not None and "image" not in media:
            media["image"] = self.get_image_features(pixel_values, image_grid_thw, **kwargs)
        if pixel_values_videos is not None and "video" not in media:
            media["video"] = self.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)
        for i, modality in enumerate(("image", "video")):
            if modality in media:
                feats = torch.cat(media[modality].pooler_output).to(inputs_embeds)
                masks = self.get_placeholder_mask(input_ids, inputs_embeds, **{modality + "_features": feats})
                inputs_embeds = inputs_embeds.masked_scatter(masks[i], feats)
        output = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            return_dict=True,
            **kwargs,
        )
        return MiniMaxM3VLModelOutputWithPast(
            **output, image_outputs=media.get("image"), video_outputs=media.get("video")
        )


class MiniMaxM3SparseForConditionalGeneration(MiniMaxM3VLPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = MiniMaxM3VLModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        output_router_logits=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        output = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            output_router_logits=output_router_logits,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )
        return language_output(
            self, output, attention_mask, labels, logits_to_keep, MiniMaxM3VLCausalLMOutputWithPast, kwargs
        )

    def prepare_inputs_for_generation(self, input_ids, inputs_embeds=None, **kwargs):
        values = super().prepare_inputs_for_generation(input_ids, inputs_embeds=inputs_embeds, **kwargs)
        cache = values.get("cache")
        if cache is not None and cache.get_seq_length():
            for key in (
                "pixel_values",
                "pixel_values_videos",
                "image_grid_thw",
                "video_grid_thw",
                "mm_encoder_outputs",
            ):
                values.pop(key, None)
        return values
