# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 language, vision and audio networks."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD, TOKEN_FORWARD
from gptqmodel_torch.expert_storage import ExpertStorageTraits
from gptqmodel_torch.gemma4_media import (
    AudioTowerLayers as AudioTowerLayers,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4AudioAttn,
    Gemma4UnifiedMultimodalEmbedder,
    Gemma4VisionAttn,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4AudioFeedForward as Gemma4AudioFeedForward,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4AudioLayer as Gemma4AudioLayer,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4AudioLightConv1d as Gemma4AudioLightConv1d,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4AudioRelPositionalEncoding as Gemma4AudioRelPositionalEncoding,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4AudioSubSampleConvProjection as Gemma4AudioSubSampleConvProjection,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4AudioSubSampleConvProjectionLayer as Gemma4AudioSubSampleConvProjectionLayer,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4ClippableLinear as Gemma4ClippableLinear,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4VisionEncoder as Gemma4VisionEncoder,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4VisionEncoderLayer as Gemma4VisionEncoderLayer,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4VisionMLP as Gemma4VisionMLP,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4VisionPatchEmbedder as Gemma4VisionPatchEmbedder,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4VisionPooler as Gemma4VisionPooler,
)
from gptqmodel_torch.gemma4_media import (
    Gemma4VisionRotaryEmbedding as Gemma4VisionRotaryEmbedding,
)
from gptqmodel_torch.gemma4_media import (
    VisionTowerLayers as VisionTowerLayers,
)
from gptqmodel_torch.nn import scaled_embedding_ids
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPooling,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
    use_experts_implementation,
)
from ...runtime import initialization as init
from ..gemma3.modeling_gemma3 import Gemma3TextScaledWordEmbedding, eager_attn_forward
from ..gemma3n.modeling_gemma3n import Gemma3nRMSNorm


Gemma4RMSNorm = Gemma3nRMSNorm
from ..gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedAudioModelOutput,
    Gemma4UnifiedCausalLMOutputWithPast,
    Gemma4UnifiedForCausalLM,
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedModel,
    Gemma4UnifiedModelBase,
    Gemma4UnifiedModelOutputWithPast,
    Gemma4UnifiedTextAttn,
    Gemma4UnifiedTextDecoderLayer,
    Gemma4UnifiedTextModel,
    Gemma4UnifiedTextModelOutputWithPast,
)
from .configuration_gemma4 import Gemma4AudioConfig, Gemma4Config, Gemma4TextConfig, Gemma4VisionConfig


@dataclass
class Gemma4TextModelOutputWithPast(Gemma4UnifiedTextModelOutputWithPast):
    router_logits: tuple | None = None


@dataclass
class Gemma4ModelOutputWithPast(Gemma4UnifiedModelOutputWithPast):
    shared_kv_states: dict | None = None
    router_logits: tuple | None = None


@dataclass
class Gemma4CausalLMOutputWithPast(Gemma4UnifiedCausalLMOutputWithPast):
    shared_kv_states: dict | None = None
    router_logits: tuple | None = None


class Gemma4TextRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(config.hidden_size))
        self.per_expert_scale = nn.Parameter(torch.ones(config.experts))
        self.norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps, False)
        self.proj = nn.Linear(config.hidden_size, config.experts, bias=False)
        self.scalar_root_size = config.hidden_size**-0.5
        self.top_k = config.top_k_experts

    def forward(self, x):
        logits = self.proj(self.norm(x) * self.scale * self.scalar_root_size)
        probabilities = logits.softmax(-1, dtype=torch.float32)
        weights, indices = probabilities.topk(self.top_k)
        weights = weights / weights.sum(-1, keepdim=True) * self.per_expert_scale[indices]
        return probabilities, weights, indices


@use_experts_implementation
class Gemma4TextExperts(nn.Module):
    expert_storage = ExpertStorageTraits()

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.experts
        width = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * width, config.hidden_size))
        self.down = nn.Parameter(torch.empty(self.num_experts, config.hidden_size, width))
        self.act_fn = ACT2FN[config.hidden_activation]

    @property
    def down_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``down_proj``."""
        return self.down

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            token, slot = torch.where(top_k_index == expert)
            gate, up = F.linear(hidden_states[token], self.gate_up_proj[expert]).chunk(2, -1)
            result = F.linear(self.act_fn(gate) * up, self.down[expert])
            out.index_add_(0, token, (result * top_k_weights[token, slot, None]).to(out.dtype))
        return out


class Gemma4TextDecoderLayer(Gemma4UnifiedTextDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        size = config.hidden_size
        self.hidden_size_per_layer_input = config.ple.embed_dim
        if self.hidden_size_per_layer_input:
            self.act_fn = ACT2FN[config.hidden_activation]
            self.per_layer_input_gate = nn.Linear(size, self.hidden_size_per_layer_input, bias=False)
            self.per_layer_projection = nn.Linear(self.hidden_size_per_layer_input, size, bias=False)
            self.post_per_layer_input_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.enable_moe_block = config.enable_moe_block
        if self.enable_moe_block:
            self.router = Gemma4TextRouter(config)
            self.experts = Gemma4TextExperts(config)
            for name in (
                "post_feedforward_layernorm_1",
                "post_feedforward_layernorm_2",
                "pre_feedforward_layernorm_2",
            ):
                setattr(self, name, Gemma3nRMSNorm(size, config.rms_norm_eps))

    def forward(
        self, hidden_states, per_layer_input=None, position_embeddings=None, attention_mask=None, cache=None, **kwargs
    ):
        attended, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, attention_mask, cache, **kwargs
        )
        residual = hidden_states + self.post_attn_layernorm(attended)
        dense = self.mlp(self.pre_feedforward_layernorm(residual))
        if self.enable_moe_block:
            flat = residual.flatten(0, 1)
            _, weights, indices = self.router(flat)
            moe = self.experts(self.pre_feedforward_layernorm_2(flat), indices, weights).reshape_as(dense)
            dense = self.post_feedforward_layernorm_1(dense) + self.post_feedforward_layernorm_2(moe)
        x = residual + self.post_feedforward_layernorm(dense)
        if self.hidden_size_per_layer_input:
            branch = self.act_fn(self.per_layer_input_gate(x)) * per_layer_input
            x = x + self.post_per_layer_input_norm(self.per_layer_projection(branch))
        return x * self.layer_scalar


class Gemma4ModelBase(Gemma4UnifiedModelBase):
    supports_experts = True

    config_class = Gemma4Config
    no_split_modules = ["Gemma4TextDecoderLayer", "Gemma4VisionEncoderLayer", "Gemma4AudioLayer"]

    @torch.no_grad()
    def _init_weights(self, module):
        if isinstance(module, Gemma4VisionRotaryEmbedding):
            freq = module.frequencies(module.inv_freq.device)
            init.copy_(module.inv_freq, freq)
            init.copy_(module.original_inv_freq, freq)
            return
        super()._init_weights(module)
        if isinstance(module, Gemma4TextRouter):
            init.ones_(module.scale)
            init.ones_(module.per_expert_scale)
        elif isinstance(module, Gemma4TextExperts):
            for weight in (module.gate_up_proj, module.down):
                init.normal_(weight, std=self.config.initializer_range)
        elif isinstance(module, Gemma4AudioAttn):
            init.constant_(module.softcap, module.cap)
            init.zeros_(module.per_dim_scale)
        elif isinstance(module, Gemma4AudioRelPositionalEncoding):
            init.copy_(module.inv_timescales, module.timescales(module.inv_timescales.device))
        elif isinstance(module, Gemma4VisionPatchEmbedder):
            init.normal_(module.position_embedding_table, std=self.config.initializer_range)


class Gemma4TextModel(Gemma4UnifiedTextModel, Gemma4ModelBase):
    supports_experts = True
    config_class = Gemma4TextConfig
    layer_class = Gemma4TextDecoderLayer
    output_class = Gemma4TextModelOutputWithPast
    _can_record_outputs = {
        "hidden_states": Gemma4TextDecoderLayer,
        "attentions": Gemma4UnifiedTextAttn,
        "router_logits": OutputRecorder(Gemma4TextRouter, index=0),
    }

    def __init__(self, config):
        super().__init__(config)
        size = self.hidden_size_per_layer_input = config.ple.embed_dim
        if size:
            width = config.layers_hidden * size
            self.embed_tokens_per_layer = Gemma3TextScaledWordEmbedding(
                config.ple.vocab, width, config.pad_token_id, math.sqrt(size)
            )
            self.per_layer_model_projection = nn.Linear(config.hidden_size, width, bias=False)
            self.per_layer_projection_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.post_init()

    def get_per_layer_input_embeddings(self):
        return self.embed_tokens_per_layer

    def set_per_layer_input_embeddings(self, value):
        self.embed_tokens_per_layer = value

    def get_per_layer_inputs(self, input_ids, inputs_embeds=None):
        if input_ids is None:
            if inputs_embeds is None:
                raise ValueError("Per-layer inputs require token ids or embeddings")
            input_ids = scaled_embedding_ids(self.token_embedding.weight, self.token_embedding.embed_scale, inputs_embeds)
        return self.embed_tokens_per_layer(input_ids).unflatten(-1, (-1, self.hidden_size_per_layer_input))

    def project_per_layer_inputs(self, inputs_embeds, per_layer_inputs=None):
        x = self.per_layer_model_projection(inputs_embeds) * self.config.hidden_size**-0.5
        x = self.per_layer_projection_norm(x.unflatten(-1, (-1, self.hidden_size_per_layer_input)))
        return x if per_layer_inputs is None else (x + per_layer_inputs) * 2**-0.5


class Gemma4ForCausalLM(Gemma4UnifiedForCausalLM, Gemma4ModelBase):
    supports_experts = True
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Gemma4TextConfig
    text_class = Gemma4TextModel
    output_class = Gemma4CausalLMOutputWithPast


class Gemma4AudioModelOutput(Gemma4UnifiedAudioModelOutput):
    pass


class Gemma4AudioModel(AudioTowerLayers, Gemma4ModelBase):
    supports_experts = True
    config_class = Gemma4AudioConfig
    base_model_prefix = "model.audio_tower"
    main_input_name = "input_features"
    _can_record_outputs = {"hidden_states": Gemma4AudioLayer, "attentions": Gemma4AudioAttn}

    def __init__(self, config):
        super().__init__(config)
        self.build_audio(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_features, attention_mask=None, **kwargs):
        features, mask = self.encode_audio(input_features, attention_mask)
        return Gemma4AudioModelOutput(last_hidden_state=features, attention_mask=mask)


class Gemma4VisionModel(VisionTowerLayers, Gemma4ModelBase):
    supports_experts = True
    config_class = Gemma4VisionConfig
    main_input_name = "pixel_values"
    base_model_prefix = "model.vision_tower"
    _can_record_outputs = {"hidden_states": Gemma4VisionEncoderLayer, "attentions": Gemma4VisionAttn}

    def __init__(self, config):
        super().__init__(config)
        self.build_vision(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, pixel_position_ids, **kwargs):
        from ...runtime import create_bidirectional_mask

        attn = self.config.attention_plan.kernel or eager_attn_forward
        result = self.encode_vision(
            pixel_values, pixel_position_ids, vision_mask_factory=create_bidirectional_mask, vision_attention=attn, **kwargs
        )
        return BaseModelOutputWithPooling(last_hidden_state=result)


class Gemma4Model(Gemma4UnifiedModel, Gemma4ModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_position_ids",))

    supports_experts = True
    config_class = Gemma4Config
    output_class = Gemma4ModelOutputWithPast

    def get_per_layer_input_embeddings(self):
        return self.language_model.get_per_layer_input_embeddings()

    def set_per_layer_input_embeddings(self, value):
        self.language_model.set_per_layer_input_embeddings(value)

    def __init__(self, config):
        Gemma4ModelBase.__init__(self, config)
        if config.vision_config is not None:
            self.vision_tower = Gemma4VisionModel(config.vision_config)
        self.language_model = Gemma4TextModel(config.text_config)
        if config.audio_config is not None:
            self.audio_tower = Gemma4AudioModel(config.audio_config)
        if config.vision_config is not None:
            self.embed_vision = Gemma4UnifiedMultimodalEmbedder(
                config.vision_config.hidden_size, config.text_config.hidden_size, config.vision_config.rms_norm_eps
            )
        if config.audio_config is not None:
            self.embed_audio = Gemma4UnifiedMultimodalEmbedder(
                config.audio_config.output_proj_dims, config.text_config.hidden_size, config.audio_config.rms_norm_eps
            )
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, image_position_ids=None, **kwargs):
        out = self.vision_tower(pixel_values, image_position_ids, return_dict=True, **kwargs)
        projected = self.embed_vision(out.last_hidden_state)
        kernel = self.config.vision_config.patches.pooling_kernel
        cells = image_position_ids.clamp_min(0) // kernel
        sizes = [row.unique(dim=0).size(0) for row in cells]
        out.pooler_output = projected.split(sizes)
        return out

    @can_return_tuple
    def get_audio_features(self, input_features, input_features_mask=None, **kwargs):
        out = self.audio_tower(input_features, input_features_mask, return_dict=True, **kwargs)
        out.pooler_output = self.embed_audio(out.last_hidden_state)
        return out


class Gemma4ForConditionalGeneration(Gemma4UnifiedForConditionalGeneration, Gemma4ModelBase):
    supports_experts = True
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = Gemma4Config
    model_class = Gemma4Model

    def get_per_layer_input_embeddings(self):
        return self.model.get_per_layer_input_embeddings()

    def set_per_layer_input_embeddings(self, value):
        self.model.set_per_layer_input_embeddings(value)

    output_class = Gemma4CausalLMOutputWithPast


__all__ = [
    "Gemma4AudioModel",
    "Gemma4ForCausalLM",
    "Gemma4ForConditionalGeneration",
    "Gemma4Model",
    "Gemma4ModelBase",
    "Gemma4TextModel",
    "Gemma4VisionModel",
]
