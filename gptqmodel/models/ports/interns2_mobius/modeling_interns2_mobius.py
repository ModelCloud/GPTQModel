# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Intern-S2-Mobius text, vision and multimodal model."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

import torch
from torch import nn

from gptqmodel.utils.leapquant import (
    LeapQuantDynamicCache,
    LeapQuantGenerationMixin,
    make_leapquant_cache,
    validate_leapquant_inputs,
)
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD, TOKEN_FORWARD
from gptqmodel_torch.model_nodes import (
    describe_multimodal_model,
    describe_text_model,
    inherit_module_node,
)
from gptqmodel_torch.qwen3_vl_ops import Qwen3VLVisionMLP, Qwen3VLVisionPatchMerger
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.vision_patches import SpatiotemporalPatchEmbedding

from ..native._qwen2_vision import AxialRotaryEmbedding, apply_rotary_pos_emb_vision
from ..native._qwen_delta import GatedDeltaNet, GatedRMSNorm, OffsetRMSNorm
from ..native._qwen_hybrid import HybridAttn, HybridModelBase, HybridMultimodalRotaryEmbedding
from ..native.causal_lm_forward import RoutedCausalLMForward
from ..native.qwen2.modeling_qwen2 import eager_attn_forward
from ..native.qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from ..native.qwen3_moe.modeling_qwen3_moe import load_balancing_loss_func
from ..runtime import (
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    get_vision_attn_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
    is_flash_attn_requested,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import (
    initialization as init,
)
from ..runtime.cache import cache_multimodal_rope_delta
from .configuration_interns2_mobius import (
    InternS2MobiusConfig,
    InternS2MobiusTextConfig,
    InternS2MobiusVisionConfig,
)


class InternS2MobiusRMSNorm(OffsetRMSNorm):
    pass


class InternS2MobiusRMSNormGated(GatedRMSNorm):
    pass


class InternS2MobiusAttn(HybridAttn):
    norm_class = InternS2MobiusRMSNorm


class InternS2MobiusTextRotaryEmbedding(HybridMultimodalRotaryEmbedding):
    pass


class InternS2MobiusGatedDeltaNet(GatedDeltaNet):
    gated_norm_class = InternS2MobiusRMSNormGated
    combined_projections = False
    out_name = "out_proj"


class InternS2MobiusSharedExpert(Qwen2MoeMLP):
    def __init__(self, config):
        super().__init__(config, config.shared_expert_intermediate_size)


class InternS2MobiusLocalExpert(nn.Module):
    """Layer-local shared expert and scalar gate."""

    def __init__(self, config):
        super().__init__()
        self.shared_expert = InternS2MobiusSharedExpert(config)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        gate = self.shared_expert_gate(flat).sigmoid()
        return (self.shared_expert(flat) * gate).reshape_as(hidden_states)


class InternS2MobiusRouter(nn.Module):
    """FP32 router with Torch top-k tie ordering and renormalized weights."""

    def __init__(self, config):
        super().__init__()
        self.top_k = config.experts_per_token
        self.routed_experts = config.experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.routed_experts, self.hidden_dim))

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = nn.functional.linear(flat, self.weight)
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        weights, indices = scores.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights, indices


class InternS2MobiusExperts(nn.Module):
    """Fused routed experts with FP32 weighted accumulation."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def down_proj(self):
        return self.down

    def forward(self, hidden_states, top_k_index, top_k_weights):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        output = torch.zeros_like(flat, dtype=torch.float32)
        slots = top_k_index.transpose(0, 1)
        for expert in range(self.num_experts):
            rank, tokens = torch.where(slots == expert)
            if tokens.numel() == 0:
                continue
            gate, up = nn.functional.linear(flat[tokens], self.gate_up_proj[expert]).chunk(2, dim=-1)
            update = nn.functional.linear(self.act_fn(gate) * up, self.down[expert])
            weighted = update.float() * top_k_weights[tokens, rank, None]
            output.index_add_(0, tokens, weighted)
        return output.to(hidden_states.dtype).reshape_as(hidden_states)


class InternS2MobiusBank(nn.Module):
    """Routed expert bank shared by layers modulo ``num_blocks``."""

    def __init__(self, config):
        super().__init__()
        self.router = InternS2MobiusRouter(config)
        self.experts = InternS2MobiusExperts(config)

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        _, weights, indices = self.router(flat.to(self.router.weight.device))
        device = self.experts.gate_up_proj.device
        routed = self.experts(flat.to(device), indices.to(device), weights.to(device))
        return routed.to(hidden_states.device).reshape_as(hidden_states)


class InternS2MobiusDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]
        self.routed = (
            layer_idx not in config.mlp_only_layers
            and config.experts > 0
            and (layer_idx + 1) % config.decoder_sparse_step == 0
        )
        if self.block_type == "linear_attention":
            self.linear_attn = InternS2MobiusGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = InternS2MobiusAttn(config, layer_idx)
        self.mlp = InternS2MobiusLocalExpert(config)
        self.input_layernorm = InternS2MobiusRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = InternS2MobiusRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        position_ids=None,
        cache=None,
        bank=None,
        **kwargs,
    ):
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            update = self.linear_attn(normed, cache=cache, attention_mask=attention_mask, **kwargs)
        else:
            update, _ = self.self_attn(normed, position_embeddings, attention_mask, cache, **kwargs)
        hidden_states = residual + update

        residual = hidden_states
        normed = self.post_attn_layernorm(hidden_states)
        combined = self.mlp(normed)
        if self.routed:
            if bank is None:
                raise ValueError("A routed layer requires its expert bank")
            combined = bank(normed) + combined
        return residual + combined


class InternS2MobiusModelBase(HybridModelBase):
    config_class = InternS2MobiusConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["InternS2MobiusDecoderLayer", "InternS2MobiusVisionBlock"]

    def save(self, *args, **kwargs):
        # Canonical runtime exports are part of the port contract.  The load
        # side translates released spellings, while exports stay canonical.
        kwargs.setdefault("save_original_format", False)
        return super().save(*args, **kwargs)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(self.config, InternS2MobiusConfig):
            std = self.config.text_config.initializer_range
        else:
            std = self.config.initializer_range
        if isinstance(module, InternS2MobiusExperts):
            init.normal_(module.gate_up_proj, std=std)
            init.normal_(module.down, std=std)
        elif isinstance(module, InternS2MobiusRouter):
            init.normal_(module.weight, std=std)


def _create_linear_mask(attention_mask, hidden_states, cache):
    if attention_mask is None or attention_mask.ndim != 2:
        return None
    if hidden_states.shape[0] <= 1 or hidden_states.shape[1] <= 1:
        return None
    if cache is not None and cache.get_seq_length() > 0:
        return None
    if torch.all(attention_mask == 1):
        return None
    return attention_mask[:, -hidden_states.shape[1] :].contiguous()


class InternS2MobiusTextModel(InternS2MobiusModelBase):
    config_class = InternS2MobiusTextConfig
    output_class = MoeModelOutputWithPast
    _gptqmodel_state_quant = None
    _can_record_outputs = {
        "hidden_states": InternS2MobiusDecoderLayer,
        "attentions": InternS2MobiusAttn,
        "router_logits": OutputRecorder(InternS2MobiusRouter, index=0),
    }

    def __init__(self, config):
        super().__init__(config)
        self.supports_state_quant = "linear_attention" in config.layer_types
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            InternS2MobiusDecoderLayer(config, index) for index in range(config.layers_hidden)
        )
        self.meta_mlp = nn.ModuleList(InternS2MobiusBank(config) for _ in range(config.num_blocks))
        self.norm = InternS2MobiusRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = InternS2MobiusTextRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    def bank_for_layer(self, layer):
        return self.meta_mlp[layer.layer_idx % len(self.meta_mlp)] if layer.routed else None

    def _full_attn_layer(self):
        for index, layer_type in enumerate(self.config.layer_types):
            if layer_type == "full_attention":
                return index
        return None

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
            raise ValueError("Supply exactly one of input_ids and inputs_embeds.")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        state_quant = self._gptqmodel_state_quant
        cache_state_quant = (
            cache.state_quant if isinstance(cache, LeapQuantDynamicCache) else None
        )
        if state_quant is not None or cache_state_quant is not None:
            validate_leapquant_inputs(attention_mask, kwargs)

        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(hidden.size(1), device=hidden.device)[None, :] + offset
        if position_ids.ndim == 2:
            spatial_positions = position_ids.unsqueeze(0).expand(3, -1, -1)
            text_positions = position_ids
        elif position_ids.ndim == 3 and position_ids.size(0) == 3:
            spatial_positions = position_ids
            text_positions = position_ids[0]
        elif position_ids.ndim == 3 and position_ids.size(0) == 4:
            spatial_positions = position_ids[-3:]
            text_positions = position_ids[0]
        else:
            raise ValueError("position_ids must be [batch, length], [3, batch, length], or [4, batch, length]")

        rotary = self.rotary_emb(hidden, spatial_positions)
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            masks = {}
            full_layer = self._full_attn_layer()
            if full_layer is not None:
                masks["full_attention"] = create_causal_mask(
                    self.config,
                    hidden,
                    attention_mask,
                    cache,
                    position_ids=text_positions,
                    layer_idx=full_layer,
                )
            masks["linear_attention"] = _create_linear_mask(attention_mask, hidden, cache)

        if use_cache and cache is None:
            cache = make_leapquant_cache(self.config, state_quant)

        for layer in self.layers:
            hidden = layer(
                hidden,
                position_embeddings=rotary,
                attention_mask=masks[layer.block_type],
                position_ids=text_positions,
                cache=cache,
                bank=self.bank_for_layer(layer),
                **kwargs,
            )
        return self.output_class(last_hidden_state=self.norm(hidden), cache=cache)


class InternS2MobiusVisionPatchEmbedding(SpatiotemporalPatchEmbedding):
    def __init__(self, config):
        super().__init__(
            config.in_channels,
            config.hidden_size,
            config.temporal_patch_size,
            config.patch_size,
            bias=True,
        )


class InternS2MobiusVisionAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.attn_heads = config.attn_heads
        self.kv_groups = 1
        self.is_causal = False
        self.scaling = (config.hidden_size // self.attn_heads) ** -0.5
        self.fused_qkv = nn.Linear(config.hidden_size, config.hidden_size * 3)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)

    def project(self, hidden_states):
        return (
            self.fused_qkv(hidden_states)
            .reshape(hidden_states.size(0), 3, self.attn_heads, -1)
            .unbind(1)
        )

    def forward(self, hidden_states, cu_seqlens, position_embeddings, max_seqlen=None, **kwargs):
        length = hidden_states.shape[0]
        q, k, v = self.project(hidden_states)
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        q, k, v = [tensor.transpose(0, 1).unsqueeze(0) for tensor in (q, k, v)]
        options = dict(scaling=self.scaling, is_causal=False, **kwargs)
        if is_flash_attn_requested(self.config):
            values, _ = attn(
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
            lengths = cu_seqlens.diff().tolist()
            groups = zip(*(tensor.split(lengths, dim=2) for tensor in (q, k, v)))
            values = torch.cat([attn(self, *group, None, **options)[0] for group in groups], dim=1)
        return self.out(values.reshape(length, -1))


class InternS2MobiusVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.self_attn = InternS2MobiusVisionAttn(config)
        self.mlp = Qwen3VLVisionMLP(config)

    def forward(self, hidden_states, **kwargs):
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), **kwargs
        )
        return hidden_states + self.mlp(self.post_attn_layernorm(hidden_states))


class InternS2MobiusVisionModel(InternS2MobiusModelBase):
    config_class = InternS2MobiusVisionConfig
    vision_output_class = BaseModelOutputWithPooling
    input_modalities = ("image", "video")
    _can_record_outputs = {
        "hidden_states": InternS2MobiusVisionBlock,
        "attentions": InternS2MobiusVisionAttn,
    }

    def __init__(self, config):
        super().__init__(config)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embedding = InternS2MobiusVisionPatchEmbedding(config)
        self.position_embedding = nn.Embedding(
            config.position_embeddings, config.hidden_size
        )
        self.rotary_emb = AxialRotaryEmbedding(config)
        self.blocks = nn.ModuleList(
            InternS2MobiusVisionBlock(config) for _ in range(config.layers_hidden)
        )
        self.merger = Qwen3VLVisionPatchMerger(config)
        self.post_init()
        describe_multimodal_model(
            self,
            tower_paths={"": "vision"},
            layer_containers=("blocks",),
        )

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states, grid_thw, **kwargs):
        x = self.patch_embedding(hidden_states)
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            isqrt(self.position_embedding.num_embeddings),
            align_corners=True,
            spatial_merge_size=self.spatial_merge_size,
            kwargs=kwargs,
        )
        x = x + (
            self.position_embedding(indices) * weights.unsqueeze(-1)
        ).sum(1).to(x.dtype)
        positions = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        rotary = self.rotary_emb(x, positions)
        lengths, maximum = get_vision_attn_seqlens(
            grid_thw, self.config, kwargs=kwargs
        )
        for block in self.blocks:
            x = block(
                x,
                cu_seqlens=lengths,
                position_embeddings=rotary,
                max_seqlen=maximum,
                **kwargs,
            )
        return self.vision_output_class(
            last_hidden_state=x, pooler_output=self.merger(x)
        )


@dataclass
class InternS2MobiusBaseModelOutputWithPast(MultimodalMoeBaseModelOutputWithPast):
    pass


@dataclass
class InternS2MobiusCausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    pass


class InternS2MobiusModel(InternS2MobiusModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    config_class = InternS2MobiusConfig
    output_class = InternS2MobiusBaseModelOutputWithPast
    input_modalities = ("image", "video", "text")
    _can_record_outputs = None

    def __init__(self, config):
        super().__init__(config)
        if isinstance(config, InternS2MobiusTextConfig):
            self.visual = None
            self.language_model = InternS2MobiusTextModel.build(config)
        else:
            self.visual = (
                InternS2MobiusVisionModel.build(config.vision_config)
                if config.vision_config is not None
                else None
            )
            self.language_model = InternS2MobiusTextModel.build(config.text_config)
        self.post_init()
        if self.visual is None:
            describe_text_model(self, backbone="language_model")
        else:
            describe_multimodal_model(
                self,
                tower_paths={"language_model": "text", "visual": "vision"},
                layer_containers=("layers", "blocks"),
            )

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def _text_config(self):
        if isinstance(self.config, InternS2MobiusTextConfig):
            return self.config
        return self.config.text_config

    def _vision_config(self):
        return self.config.vision_config

    def get_vision_position_ids(
        self,
        start_position,
        grid_thw,
        temp_merge_size=1,
        spatial_merge_size=1,
        time_interval=1.0,
        device=None,
    ):
        t, h, w = (int(value) for value in grid_thw)
        axes = torch.meshgrid(
            torch.arange(t // temp_merge_size, device=device),
            torch.arange(h // spatial_merge_size, device=device),
            torch.arange(w // spatial_merge_size, device=device),
            indexing="ij",
        )
        return (
            torch.stack([(axes[0] * time_interval).long(), axes[1], axes[2]])
            .flatten(1)
            + start_position
        )

    def _infer_token_types(self, input_ids):
        types = torch.zeros_like(input_ids)
        if isinstance(self.config, InternS2MobiusConfig):
            types[input_ids == self.config.image_token_id] = 1
            types[input_ids == self.config.video_token_id] = 2
        return types

    def _placeholder_matches(self, input_ids, inputs_embeds, token_id):
        if input_ids is not None:
            return input_ids == token_id
        token = torch.tensor(token_id, dtype=torch.long, device=inputs_embeds.device)
        placeholder = self.get_input_embeddings()(token)
        return (inputs_embeds == placeholder).all(-1)

    def get_rope_index(
        self,
        input_ids,
        mm_token_type_ids=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        if input_ids is not None:
            batch_size, length = input_ids.shape
            device = input_ids.device
            types = self._infer_token_types(input_ids)
        elif mm_token_type_ids is not None:
            batch_size, length = mm_token_type_ids.shape
            device = mm_token_type_ids.device
            types = mm_token_type_ids
        else:
            raise ValueError("Multimodal positions require input_ids or mm_token_type_ids")

        positions = torch.zeros((3, batch_size, length), dtype=torch.long, device=device)
        deltas = []
        merge = self.visual.spatial_merge_size if self.visual is not None else self._vision_config().spatial_merge_size

        image_rows = []
        if image_grid_thw is not None:
            for t, h, w in image_grid_thw.tolist():
                image_rows.append((int(t), int(h) // merge, int(w) // merge))
        video_groups = []
        if video_grid_thw is not None:
            for t, h, w in video_grid_thw.tolist():
                for _ in range(int(t)):
                    video_groups.append((int(h) // merge, int(w) // merge))

        image_cursor = 0
        video_cursor = 0
        for batch in range(batch_size):
            row_types = types[batch]
            if attention_mask is not None:
                mask = attention_mask[batch, :length].bool()
                visible = torch.nonzero(mask, as_tuple=False).flatten()
            else:
                visible = torch.arange(length, device=device)
            cursor = 0
            base = 0
            while cursor < visible.numel():
                index = int(visible[cursor])
                kind = int(row_types[index])
                end = cursor + 1
                while end < visible.numel() and int(row_types[int(visible[end])]) == kind:
                    end += 1
                count = end - cursor
                if kind == 0:
                    coords = torch.arange(
                        base, base + count, dtype=torch.long, device=device
                    ).expand(3, -1)
                elif kind == 1:
                    if image_cursor >= len(image_rows):
                        raise ValueError("Image placeholder tokens exceed image_grid_thw")
                    t_size, h_size, w_size = image_rows[image_cursor]
                    image_cursor += 1
                    expected = t_size * h_size * w_size
                    if count != expected:
                        raise ValueError(
                            "Image placeholder count does not match image_grid_thw"
                        )
                    t_ids = torch.arange(t_size, device=device).view(t_size, 1, 1)
                    h_ids = torch.arange(h_size, device=device).view(1, h_size, 1)
                    w_ids = torch.arange(w_size, device=device).view(1, 1, w_size)
                    coords = (
                        torch.stack(
                            torch.broadcast_tensors(t_ids, h_ids, w_ids)
                        ).reshape(3, -1)
                        + base
                    )
                else:
                    if video_cursor >= len(video_groups):
                        raise ValueError("Video placeholder tokens exceed video_grid_thw")
                    group_coords = []
                    remaining = count
                    while remaining:
                        h_size, w_size = video_groups[video_cursor]
                        size = h_size * w_size
                        if remaining < size:
                            raise ValueError(
                                "Video placeholder run does not align with temporal groups"
                            )
                        video_cursor += 1
                        h_ids = torch.arange(h_size, device=device).view(h_size, 1)
                        w_ids = torch.arange(w_size, device=device).view(1, w_size)
                        coords = (
                            torch.stack(
                                torch.broadcast_tensors(
                                    torch.zeros_like(h_ids + w_ids),
                                    h_ids.expand(h_size, w_size),
                                    w_ids.expand(h_size, w_size),
                                )
                            ).reshape(3, -1)
                            + base
                        )
                        group_coords.append(coords)
                        base = int(coords.max()) + 1
                        remaining -= size
                    coords = torch.cat(group_coords, dim=1)

                positions[:, batch, visible[cursor:end]] = coords
                if kind != 2:
                    base = int(coords.max()) + 1
                cursor = end
            deltas.append(base - length)

        if image_grid_thw is not None and image_cursor != len(image_rows):
            raise ValueError("image_grid_thw rows do not match image placeholders")
        if video_grid_thw is not None and video_cursor != len(video_groups):
            raise ValueError("video_grid_thw rows do not match video placeholders")
        return positions, torch.tensor(deltas, dtype=torch.long, device=device)[:, None]

    def _has_media_tokens(self, input_ids, mm_token_type_ids):
        if isinstance(self.config, InternS2MobiusConfig):
            if input_ids is not None:
                return bool(
                    (input_ids == self.config.image_token_id).any()
                    or (input_ids == self.config.video_token_id).any()
                )
            if mm_token_type_ids is not None:
                return bool((mm_token_type_ids > 0).any())
        return False

    def compute_3d_position_ids(
        self,
        input_ids=None,
        inputs_embeds=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        cache=None,
        mm_token_type_ids=None,
        second_per_grid_ts=None,
    ):
        has_grids = image_grid_thw is not None or video_grid_thw is not None
        length = inputs_embeds.size(1) if inputs_embeds is not None else (
            input_ids.size(1) if input_ids is not None else mm_token_type_ids.size(1)
        )
        has_media = self._has_media_tokens(input_ids, mm_token_type_ids)

        if has_media and has_grids:
            positions, _ = self.get_rope_index(
                input_ids,
                mm_token_type_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask[:, -length:] if attention_mask is not None else None,
                second_per_grid_ts,
            )
            if cache is not None and cache.get_seq_length():
                # Grid coordinates are local to this chunk. Resume after the
                # previous maximum spatial coordinate, including text prefixes.
                positions = positions + cache.get_seq_length()
                delta = cache_multimodal_rope_delta(cache)
                if delta is not None:
                    positions = positions + delta.to(positions.device)
            return positions
        if has_media and not has_grids:
            raise ValueError("Media placeholder tokens require image_grid_thw or video_grid_thw")

        delta = cache_multimodal_rope_delta(cache)
        if delta is not None:
            source = inputs_embeds if inputs_embeds is not None else input_ids
            device = source.device if source is not None else mm_token_type_ids.device
            positions = torch.arange(length, device=device) + cache.get_seq_length() + delta.to(device)
            return positions.unsqueeze(0).expand(3, -1, -1)
        return None

    def _feature_list(self, output, grid):
        pooler = output.pooler_output
        if isinstance(pooler, torch.Tensor):
            if grid is None:
                raise ValueError("A media grid is required for unsplit visual features")
            sizes = (
                grid.prod(dim=-1) // self.visual.spatial_merge_size**2
            ).tolist()
            return tuple(pooler.split(sizes))
        return tuple(pooler)

    def _features(self, pixels, grid, **kwargs):
        if self.visual is None:
            raise ValueError("This configuration does not include a vision tower")
        output = self.visual(pixels, grid_thw=grid, return_dict=True, **kwargs)
        output.pooler_output = self._feature_list(output, grid)
        return output

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        if image_grid_thw is None:
            raise ValueError("image_grid_thw is required with pixel_values")
        return self._features(pixel_values, image_grid_thw, **kwargs)

    @can_return_tuple
    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        if video_grid_thw is None:
            raise ValueError("video_grid_thw is required with pixel_values_videos")
        return self._features(pixel_values_videos, video_grid_thw, **kwargs)

    def _placeholder_mask(
        self, input_ids, inputs_embeds, token_id, features, modality
    ):
        match = self._placeholder_matches(input_ids, inputs_embeds, token_id)
        if features is not None:
            expected = int(match.sum()) * inputs_embeds.size(-1)
            if expected != features.numel():
                raise ValueError(
                    f"{modality} features and placeholder counts differ: "
                    f"{features.numel()} feature values for {int(match.sum())} placeholders"
                )
        elif match.any():
            raise ValueError(f"{modality} placeholders present without {modality} features")
        return match.unsqueeze(-1)

    def get_placeholder_mask(
        self, input_ids, inputs_embeds, image_features=None, video_features=None
    ):
        if isinstance(self.config, InternS2MobiusConfig):
            image_token = self.config.image_token_id
            video_token = self.config.video_token_id
        else:
            raise ValueError("Text-only configurations do not accept media features")
        return (
            self._placeholder_mask(
                input_ids, inputs_embeds, image_token, image_features, "image"
            ),
            self._placeholder_mask(
                input_ids, inputs_embeds, video_token, video_features, "video"
            ),
        )

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        second_per_grid_ts=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds.")
        hidden = (
            self.get_input_embeddings()(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        media = dict(mm_encoder_outputs or {})
        if pixel_values is not None:
            media["image"] = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True, **kwargs
            )
        if pixel_values_videos is not None:
            media["video"] = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True, **kwargs
            )

        replacements = []
        inferred_mm_types = None
        if isinstance(self.config, InternS2MobiusConfig):
            for name, token_id, grid in (
                ("image", self.config.image_token_id, image_grid_thw),
                ("video", self.config.video_token_id, video_grid_thw),
            ):
                output = media.get(name)
                if output is not None:
                    features = torch.cat(self._feature_list(output, grid)).to(hidden)
                    mask = self._placeholder_mask(
                        input_ids, hidden, token_id, features, name
                    )
                    replacements.append((mask, features))
                    if input_ids is None:
                        if inferred_mm_types is None:
                            inferred_mm_types = torch.zeros(
                                hidden.shape[:2], dtype=torch.long, device=hidden.device
                            )
                        inferred_mm_types[mask.squeeze(-1)] = 1 if name == "image" else 2
                elif input_ids is not None or self.visual is not None:
                    self._placeholder_mask(input_ids, hidden, token_id, None, name)
        for mask, features in replacements:
            hidden = hidden.masked_scatter(mask, features)

        if position_ids is None:
            if input_ids is None and inferred_mm_types is not None:
                mm_token_type_ids = inferred_mm_types
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                inputs_embeds=hidden,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                second_per_grid_ts=second_per_grid_ts,
            )

        past_length = cache.get_seq_length() if cache is not None else 0
        # Linear layers advance their scalar length tensor in place during forward.
        if isinstance(past_length, torch.Tensor):
            past_length = past_length.clone()
        previous_delta = cache_multimodal_rope_delta(cache)
        output = self.language_model(
            inputs_embeds=hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        if output.cache is not None and position_ids is not None and position_ids.ndim == 3:
            next_position = position_ids[-3:].amax(dim=(0, 2)).unsqueeze(-1) + 1
            if previous_delta is not None:
                next_position = torch.maximum(next_position, previous_delta.to(next_position.device) + past_length)
            output.cache.multimodal_rope_delta = next_position - output.cache.get_seq_length()
        elif cache is not None and past_length == 0:
            cache.multimodal_rope_delta = None
        return self.output_class(
            last_hidden_state=output.last_hidden_state,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            router_logits=output.router_logits,
            image_outputs=media.get("image"),
            video_outputs=media.get("video"),
        )


class InternS2MobiusForCausalLM(LeapQuantGenerationMixin, RoutedCausalLMForward, InternS2MobiusModelBase):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = InternS2MobiusTextConfig
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = InternS2MobiusTextModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.routed_experts = config.experts
        self.experts_per_token = config.experts_per_token
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)


class InternS2MobiusForConditionalGeneration(LeapQuantGenerationMixin, InternS2MobiusModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = InternS2MobiusConfig
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}
    output_class = InternS2MobiusCausalLMOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        if isinstance(config, InternS2MobiusTextConfig):
            self.model = InternS2MobiusTextModel(config)
            self._tied_weights_keys = InternS2MobiusForCausalLM._tied_weights_keys
            text_config = config
        else:
            self.model = InternS2MobiusModel(config)
            text_config = config.text_config
            if self.model.visual is not None:
                self.input_modalities = self.model.input_modalities
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab, bias=False)
        self.post_init()
        if isinstance(self.model, InternS2MobiusTextModel):
            describe_text_model(self)
        else:
            describe_multimodal_model(
                self,
                tower_paths={"model.language_model": "text", "model.visual": "vision"},
                layer_containers=("layers", "blocks"),
            )

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        if isinstance(self.model, InternS2MobiusTextModel):
            raise ValueError("Text-only Intern-S2-Mobius configurations do not include a vision tower")
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        if isinstance(self.model, InternS2MobiusTextModel):
            raise ValueError("Text-only Intern-S2-Mobius configurations do not include a vision tower")
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        text_positions = super()._prepare_position_ids_for_generation(
            inputs_tensor, model_kwargs
        )
        if "image" not in self.input_modalities:
            return text_positions
        delta = cache_multimodal_rope_delta(model_kwargs.get("cache"))
        if delta is not None:
            # The generation loop provides a full-length mask during cache continuation.
            physical = torch.arange(text_positions.size(-1), device=text_positions.device)
            spatial = physical + delta.to(text_positions.device)
            return torch.cat((text_positions[None], spatial.expand(3, -1, -1)))

        has_grids = (
            model_kwargs.get("image_grid_thw") is not None
            or model_kwargs.get("video_grid_thw") is not None
        )
        if not has_grids:
            return text_positions
        input_ids = model_kwargs.get("input_ids")
        if inputs_tensor.ndim == 2:
            input_ids = inputs_tensor
        token_types = model_kwargs.get("mm_token_type_ids")
        if inputs_tensor.ndim == 3 and (input_ids is None or input_ids.size(-1) == 0):
            input_ids = None
            token_types = torch.zeros(inputs_tensor.shape[:2], dtype=torch.long, device=inputs_tensor.device)
            for modality, token_id in ((1, self.config.image_token_id), (2, self.config.video_token_id)):
                token_types[self.model._placeholder_matches(None, inputs_tensor, token_id)] = modality
        positions, _ = self.model.get_rope_index(
            input_ids,
            token_types,
            model_kwargs.get("image_grid_thw"),
            model_kwargs.get("video_grid_thw"),
            model_kwargs.get("attention_mask"),
            model_kwargs.get("second_per_grid_ts"),
        )
        return torch.cat([text_positions[None], positions], dim=0)

    def _update_model_kwargs_for_generation(
        self,
        outputs,
        model_kwargs,
        is_encoder_decoder=False,
        num_new_tokens=1,
    ):
        position_ids = model_kwargs.get("position_ids")
        multimodal_next = None
        if (
            position_ids is not None
            and position_ids.ndim == 3
            and position_ids.size(0) in (3, 4)
        ):
            spatial = position_ids[1:] if position_ids.size(0) == 4 else position_ids
            # Continued generation resumes one past the largest multimodal
            # coordinate on every axis rather than incrementing each axis's
            # final position independently.
            next_position = spatial.amax(dim=(0, 2)).unsqueeze(-1)
            offsets = torch.arange(
                num_new_tokens,
                dtype=position_ids.dtype,
                device=position_ids.device,
            )
            multimodal_next = next_position + 1 + offsets

        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=is_encoder_decoder,
            num_new_tokens=num_new_tokens,
        )
        if multimodal_next is not None and "position_ids" in model_kwargs:
            updated = model_kwargs["position_ids"]
            updated[-3:, :, -num_new_tokens:] = multimodal_next.unsqueeze(0)
        return model_kwargs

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
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        second_per_grid_ts=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if isinstance(self.model, InternS2MobiusTextModel):
            if any(
                value is not None
                for value in (
                    pixel_values,
                    pixel_values_videos,
                    image_grid_thw,
                    video_grid_thw,
                    mm_token_type_ids,
                    second_per_grid_ts,
                    mm_encoder_outputs,
                )
            ):
                raise ValueError("Text-only Intern-S2-Mobius configurations do not accept media inputs")
            output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        else:
            output = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                second_per_grid_ts=second_per_grid_ts,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        logits = self.lm_head(
            slice_logits_to_keep(output.last_hidden_state, logits_to_keep)
        )
        loss = (
            self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=logits.size(-1),
                **kwargs,
            )
            if labels is not None
            else None
        )
        extra = {}
        if output.router_logits is not None:
            text_config = self.model.config.get_text_config()
            auxiliary_loss = load_balancing_loss_func(
                output.router_logits,
                text_config.experts,
                text_config.experts_per_token,
                attention_mask,
            )
            if loss is not None:
                loss = loss + text_config.router_aux_loss_coef * auxiliary_loss.to(
                    loss.device
                )
            extra.update(aux_loss=auxiliary_loss, router_logits=output.router_logits)
        if isinstance(self.model, InternS2MobiusTextModel):
            return self.output_class(
                **extra,
                loss=loss,
                logits=logits,
                cache=output.cache,
                hidden_states=output.hidden_states,
                attentions=output.attentions,
            )
        return self.output_class(
            **extra,
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            image_outputs=output.image_outputs,
            video_outputs=output.video_outputs,
        )


__all__ = [
    "InternS2MobiusBaseModelOutputWithPast",
    "InternS2MobiusCausalLMOutputWithPast",
    "InternS2MobiusForCausalLM",
    "InternS2MobiusForConditionalGeneration",
    "InternS2MobiusModel",
    "InternS2MobiusModelBase",
    "InternS2MobiusTextModel",
    "InternS2MobiusVisionModel",
]
