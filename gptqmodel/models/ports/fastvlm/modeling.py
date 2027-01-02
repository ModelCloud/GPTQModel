# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compose the FastViT spatial features with the existing LLaVA decoder."""

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.llava.modeling_llava import LlavaForConditionalGeneration, LlavaModel
from ..runtime import can_return_tuple
from .configuration import FastVlmConfig


class FastVlmModel(LlavaModel):
    image_inputs = EncoderInputTraits("pixel_values", ("vision_feature_layer", "vision_feature_select_strategy", "image_sizes"))

    config_class = FastVlmConfig

    @can_return_tuple
    def get_image_features(
        self, pixel_values, vision_feature_layer=None, vision_feature_select_strategy=None, image_sizes=None, **kwargs,
    ):
        layer = self.config.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        strategy = vision_feature_select_strategy or self.config.vision_feature_select_strategy
        if layer != -1 or strategy != "full":
            raise ValueError("FastVLM requires the full final vision feature map")
        # FastViT exposes an NCHW map. Preserve the row-major spatial order
        # when turning it into visual tokens for the text decoder.
        output = self.vision_tower(
            pixel_values, do_pooling=False, output_hidden_states=False, return_dict=True,
        )
        tokens = output.last_hidden_state.flatten(2).transpose(1, 2)
        output.pooler_output = self.multi_modal_projector(tokens)
        return output


class FastVlmForConditionalGeneration(LlavaForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = FastVlmConfig
    decoder_type = FastVlmModel
