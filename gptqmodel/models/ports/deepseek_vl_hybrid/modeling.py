# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent dual-resolution image encoding for DeepSeek-VL Hybrid."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, FLASH
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.deepseek_ocr2.modeling_deepseek_ocr2 import DeepseekOcr2SamVisionProj
from ..native.deepseek_vl.modeling_deepseek_vl import (
    DeepseekVLBaseModelOutputWithPast,
    DeepseekVLCausalLMOutputWithPast,
    DeepseekVLModelBase,
    ImageTokenDecoder,
    ImageTokenGeneration,
)
from ..native.got_ocr2.modeling_got_ocr2 import GotOcr2VisionAttn, GotOcr2VisionEncoder, GotOcr2VisionNeck
from ..native.llama.modeling_llama import LlamaModel
from ..native.siglip.modeling_siglip import SiglipVisionModel
from ..runtime import BaseModelOutputWithPooling, GenerationMixin, can_return_tuple
from ..runtime import initialization as init
from ..runtime.output_capturing import select_hidden_states, selected_hidden_states
from .checkpoint import normalize_checkpoint
from .configuration import DeepseekVLHybridConfig, DeepseekVLHybridSamConfig


@dataclass
class DeepseekVLHybridVisionOutput(BaseModelOutputWithPooling):
    high_res_vision_last_hidden_state: torch.Tensor | None = None
    high_res_vision_hidden_states: tuple | None = None
    high_res_vision_attentions: tuple | None = None


class DeepseekVLHybridSamEncoder(GotOcr2VisionEncoder):
    config_class = DeepseekVLHybridSamConfig
    attn_features = GotOcr2VisionEncoder.attn_features | {FEATURE.ATTN_SDPA}

    @classmethod
    def _can_set_attn_implementation(cls):
        return True

    def __init__(self, config):
        super().__init__(config)
        for layer in self.layers:
            layer.self_attn.dispatch_sdpa = True

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DeepseekVLHybridSamEncoder) and module.pos_embed is not None:
            init.zeros_(module.pos_embed)
        elif isinstance(module, GotOcr2VisionAttn) and module.rel_pos_h is not None:
            init.zeros_(module.rel_pos_h)
            init.zeros_(module.rel_pos_w)


class DeepseekVLHybridAligner(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.text_config.hidden_size
        self.vision_proj = nn.Linear(config.vision_config.hidden_size, width // 2)
        self.high_res_vision_proj = nn.Linear(config.high_res_vision_config.output_channels * 4, width // 2)
        self.proj = nn.Linear(width, width)

    def forward(self, low_res, high_res):
        paired = torch.cat((self.high_res_vision_proj(high_res), self.vision_proj(low_res)), dim=-1)
        return self.proj(F.gelu(paired))


class DeepseekVLHybridModelBase(DeepseekVLModelBase):
    config_class = DeepseekVLHybridConfig
    attn_features = DeepseekVLModelBase.attn_features - FLASH
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DeepseekVLHybridModel):
            init.zeros_(module.high_res_vision_alpha)


class DeepseekVLHybridModel(ImageTokenDecoder, DeepseekVLHybridModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("high_res_pixel_values",))

    output_type = DeepseekVLBaseModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        high_res = config.high_res_vision_config
        self.first_global_layer = high_res.global_attn_indexes[0]
        self.patch_grid_size = config.vision_config.image_size // config.vision_config.patch_size
        self.high_res_vision_alpha = nn.Parameter(torch.zeros(1))
        self.high_res_vision_model = DeepseekVLHybridSamEncoder(high_res)
        self.high_res_vision_neck = GotOcr2VisionNeck(high_res)
        self.high_res_vision_proj = DeepseekOcr2SamVisionProj(high_res)
        self.vision_model = SiglipVisionModel(config.vision_config)
        self.aligner = DeepseekVLHybridAligner(config)
        self.language_model = LlamaModel(config.text_config)
        self.post_init()

    def _project_high_res(self, features):
        side = 4 * self.patch_grid_size
        features = F.interpolate(features, (side, side), mode="bilinear", align_corners=False)
        return self.high_res_vision_proj(features)

    @select_hidden_states(lambda self: self.first_global_layer + 1)
    def get_high_res_image_features(self, high_res_pixel_values, **kwargs):
        early_index = self.first_global_layer + 1
        selected = selected_hidden_states(kwargs.get("output_hidden_states"))
        if selected is not None:
            kwargs["output_hidden_states"] = [*selected, early_index]
        pixel_values = high_res_pixel_values.to(dtype=self.high_res_vision_model.patch_embed.projection.weight.dtype)
        output = self.high_res_vision_model(pixel_values, return_dict=True, **kwargs)
        early = self.high_res_vision_neck(output.hidden_states[early_index])
        projected = self._project_high_res(output.last_hidden_state)
        # Lazy calibration materializes standalone tensors on the host before placing the vision modules.
        alpha = self.high_res_vision_alpha.to(device=projected.device)
        projected = projected + alpha * self._project_high_res(early)
        output.last_hidden_state = projected.flatten(2).transpose(1, 2)
        return output

    @can_return_tuple
    def get_image_features(self, pixel_values, high_res_pixel_values, **kwargs):
        if pixel_values is None or high_res_pixel_values is None or pixel_values.shape[0] != high_res_pixel_values.shape[0]:
            raise ValueError("DeepSeek-VL Hybrid requires a low- and high-resolution view of each image")
        low_res = self.vision_model(pixel_values, return_dict=True, **kwargs)
        high_res = self.get_high_res_image_features(high_res_pixel_values, **kwargs)
        return DeepseekVLHybridVisionOutput(
            last_hidden_state=low_res.last_hidden_state,
            pooler_output=self.aligner(low_res.last_hidden_state, high_res.last_hidden_state),
            hidden_states=low_res.hidden_states,
            attentions=low_res.attentions,
            high_res_vision_last_hidden_state=high_res.last_hidden_state,
            high_res_vision_hidden_states=high_res.hidden_states,
            high_res_vision_attentions=high_res.attentions,
        )

    @can_return_tuple
    def forward(
        self, input_ids=None, pixel_values=None, high_res_pixel_values=None, attention_mask=None,
        position_ids=None, cache=None, inputs_embeds=None, use_cache=None, mm_encoder_outputs=None, **kwargs,
    ):
        if (pixel_values is None) != (high_res_pixel_values is None):
            raise ValueError("DeepSeek-VL Hybrid requires both image resolutions")
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply pixels or precomputed image features")
            image = self.get_image_features(pixel_values, high_res_pixel_values, return_dict=True)
        return self.decode_images(input_ids, inputs_embeds, image, attention_mask=attention_mask,
                                  position_ids=position_ids, cache=cache, use_cache=use_cache, **kwargs)


class DeepseekVLHybridForConditionalGeneration(ImageTokenGeneration, DeepseekVLHybridModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("high_res_pixel_values",))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    decoder_type = DeepseekVLHybridModel
    output_type = DeepseekVLCausalLMOutputWithPast

    def get_image_features(self, pixel_values, high_res_pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values, high_res_pixel_values, **kwargs)

    def _prepare_multimodal_encoder_kwargs_for_generation(self, model_kwargs):
        if (model_kwargs.get("pixel_values") is None) != (model_kwargs.get("high_res_pixel_values") is None):
            raise ValueError("DeepSeek-VL Hybrid requires both image resolutions")
        return super()._prepare_multimodal_encoder_kwargs_for_generation(model_kwargs)

    def forward(
        self, input_ids=None, pixel_values=None, high_res_pixel_values=None, attention_mask=None,
        position_ids=None, cache=None, inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0,
        mm_encoder_outputs=None, **kwargs,
    ):
        return super().forward(
            input_ids=input_ids, pixel_values=pixel_values, high_res_pixel_values=high_res_pixel_values,
            attention_mask=attention_mask, position_ids=position_ids, cache=cache, inputs_embeds=inputs_embeds,
            labels=labels, use_cache=use_cache, logits_to_keep=logits_to_keep, mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
