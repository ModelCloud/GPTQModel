# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Janus image understanding using native SigLIP blocks and a Llama decoder."""

from functools import partial

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.auto import NativeModel, NativeModelBase
from ..native.deepseek_vl.modeling_deepseek_vl import DeepseekVLModelBase, ImageTokenDecoder, ImageTokenGeneration
from ..native.siglip.modeling_siglip import (
    SiglipAttn,
    SiglipEncoder,
    SiglipEncoderLayer,
    SiglipMLP,
    SiglipVisionEmbeddings,
    SiglipVisionModel,
)
from ..runtime import (
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    capture_outputs,
)
from ..runtime import (
    initialization as init,
)
from .checkpoint import normalized_state, vision_checkpoint_key
from .configuration import JanusConfig, JanusVisionConfig


class JanusVisionAttn(SiglipAttn):
    def __init__(self, config):
        super().__init__(config, qkv_bias=config.attention_bias)
        self.output_dropout = nn.Dropout(config.projection_dropout)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        features, weights = super().forward(hidden_states, attention_mask, **kwargs)
        return self.output_dropout(features), weights


class JanusVisionMLP(SiglipMLP):
    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_rate)

    def forward(self, hidden_states):
        return self.dropout(self.down(self.dropout(self.activation_fn(self.up(hidden_states)))))


class JanusVisionLayer(SiglipEncoderLayer):
    attn_class = JanusVisionAttn
    mlp_type = JanusVisionMLP


class JanusVisionEncoder(SiglipEncoder):
    layer_type = JanusVisionLayer


class JanusVisionModel(SiglipVisionModel):
    config_class = JanusVisionConfig
    encoder_type = JanusVisionEncoder
    _can_record_outputs = {"hidden_states": JanusVisionLayer, "attentions": JanusVisionAttn}
    _normalize_checkpoint_state_dict = staticmethod(partial(normalized_state, key_for_load=vision_checkpoint_key))

    def _init_weights(self, module):
        NativeModelBase._init_weights(self, module)
        if isinstance(module, SiglipVisionEmbeddings):
            ids = torch.arange(module.num_positions, device=module.position_ids.device)
            init.copy_(module.position_ids, ids[None])

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        features = self._encode_patches(self.embeddings(pixel_values, interpolate_pos_encoding), None, **kwargs)
        features.pooler_output = self.final_layernorm(features.last_hidden_state[:, 0])
        return features


class JanusImageProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.projection_dim
        self.projections = nn.ModuleList(
            [nn.Linear(config.hidden_size, width)] + [nn.Linear(width, width) for _ in range(config.depth - 1)]
        )
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, patches):
        features = self.projections[0](patches)
        for layer in self.projections[1:]:
            features = layer(self.activation(features))
        return features


class JanusModel(ImageTokenDecoder, DeepseekVLModelBase):
    image_inputs = EncoderInputTraits("pixel_values")

    config_class = JanusConfig
    output_type = MultimodalBaseModelOutputWithPast
    _normalize_checkpoint_state_dict = staticmethod(normalized_state)

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = JanusVisionModel(config.vision_config)
        self.modality_projector = JanusImageProjector(config.vision_config)
        self.language_model = NativeModel.build(config.text_config)
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        image = self.vision_tower(pixel_values, return_dict=True, **kwargs)
        image.pooler_output = self.modality_projector(image.last_hidden_state)
        return image


class JanusForConditionalGeneration(ImageTokenGeneration, DeepseekVLModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values")

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = JanusConfig
    decoder_type = JanusModel
    output_type = MultimodalCausalLMOutputWithPast
    _normalize_checkpoint_state_dict = staticmethod(normalized_state)

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values, **kwargs)

    def generate(self, *args, generation_mode="text", **kwargs):
        if generation_mode != "text":
            raise ValueError("Janus supports text generation from text and images")
        # The released guidance default belongs to VQ image synthesis.
        kwargs["guidance_scale"] = None
        return super().generate(*args, **kwargs)
