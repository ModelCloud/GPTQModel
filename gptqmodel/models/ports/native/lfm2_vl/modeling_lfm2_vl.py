# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import MultimodalBaseModelOutputWithPast, MultimodalCausalLMOutputWithPast
from transformers.utils import can_return_tuple

from ..auto import AutoModel, NativePreTrainedModel
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenDecoder, ImageTokenGeneration
from .configuration_lfm2_vl import Lfm2VlConfig


class Lfm2VlModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class Lfm2VlCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class Lfm2VlMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.factor = config.downsample_factor
        width = config.vision_config.hidden_size * self.factor**2
        self.layer_norm = nn.LayerNorm(width) if config.projector_use_layernorm else nn.Identity()
        self.linear_1 = nn.Linear(width, config.projector_hidden_size, bias=config.projector_bias)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(
            config.projector_hidden_size, config.text_config.hidden_size, bias=config.projector_bias
        )

    def pixel_unshuffle(self, hidden_states):
        batch, height, width, channels = hidden_states.shape
        f = self.factor
        blocks = hidden_states.reshape(batch, height // f, f, width // f, f, channels)
        return blocks.transpose(2, 3).reshape(batch, height // f, width // f, channels * f**2)

    def forward(self, image_features):
        tokens = self.layer_norm(self.pixel_unshuffle(image_features))
        return self.linear_2(self.act(self.linear_1(tokens)))


class Lfm2VlPreTrainedModel(NativePreTrainedModel):
    config_class = Lfm2VlConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _supports_sdpa = True
    _supports_flash_attn = True


class Lfm2VlModel(ImageTokenDecoder, Lfm2VlPreTrainedModel):
    output_type = Lfm2VlModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = AutoModel.from_config(config.vision_config)
        self.multi_modal_projector = Lfm2VlMultiModalProjector(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, spatial_shapes, pixel_attention_mask, **kwargs):
        output = self.vision_tower(
            pixel_values=pixel_values,
            spatial_shapes=spatial_shapes,
            pixel_attention_mask=pixel_attention_mask,
            return_dict=True,
            **kwargs,
        )
        factor = self.config.downsample_factor
        strips = []
        counts = []
        for patches, (height, width) in zip(output.last_hidden_state, spatial_shapes.tolist()):
            grid = patches[: height * width].reshape(height, width, -1)
            rows = height // factor
            cols = width // factor
            blocks = grid[: rows * factor, : cols * factor].reshape(rows, factor, cols * factor, -1)
            strips.append(blocks.transpose(0, 1).flatten(1, 2))
            counts.append(rows * cols)
        projected = self.multi_modal_projector(torch.cat(strips, dim=1).unsqueeze(0))
        output.pooler_output = list(projected.flatten(0, 2).split(counts))
        return output

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        pixel_values=None,
        spatial_shapes=None,
        pixel_attention_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values, spatial_shapes, pixel_attention_mask)
        return self.decode_images(
            input_ids,
            inputs_embeds,
            image,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )


class Lfm2VlForConditionalGeneration(ImageTokenGeneration, Lfm2VlPreTrainedModel, GenerationMixin):
    decoder_type = Lfm2VlModel
    output_type = Lfm2VlCausalLMOutputWithPast

    def get_image_features(self, pixel_values, spatial_shapes, pixel_attention_mask, **kwargs):
        return self.model.get_image_features(pixel_values, spatial_shapes, pixel_attention_mask, **kwargs)

    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        spatial_shapes=None,
        pixel_attention_mask=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        return super().forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            spatial_shapes=spatial_shapes,
            pixel_attention_mask=pixel_attention_mask,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )


__all__ = ["Lfm2VlPreTrainedModel", "Lfm2VlModel", "Lfm2VlForConditionalGeneration"]
