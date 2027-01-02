# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Route still images and frames through the two released CLIP towers."""

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..llava_next.multimodal import LlavaImageVideoForConditionalGeneration, LlavaImageVideoModel
from ..native.auto import NativeModel
from ..native.llava.modeling_llava import LlavaModel
from ..runtime import can_return_tuple
from .configuration import VideoLlavaConfig


class VideoLlavaModel(LlavaImageVideoModel, LlavaModel):
    video_inputs = EncoderInputTraits("pixel_values_videos", ("vision_feature_layer", "vision_feature_select_strategy"))

    config_class = VideoLlavaConfig

    def __init__(self, config):
        super().__init__(config)
        self.video_tower = NativeModel.build(config.vision_config)
        self.post_init()

    @can_return_tuple
    def get_video_features(self, pixel_values_videos, vision_feature_layer=None,
                           vision_feature_select_strategy=None, **kwargs):
        if pixel_values_videos.ndim != 5 or not pixel_values_videos.size(0) or not pixel_values_videos.size(1):
            raise ValueError("Supply a nonempty video batch with shape [clips, frames, channels, height, width]")
        # Video-LLaVA retains the class token from every frame.
        output, features = self._select_vision_features(
            pixel_values_videos.flatten(0, 1), vision_feature_layer, "full", tower=self.video_tower, **kwargs,
        )
        output.pooler_output = self.multi_modal_projector(features)
        return output


class VideoLlavaForConditionalGeneration(LlavaImageVideoForConditionalGeneration):
    image_inputs = EncoderInputTraits("pixel_values")

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = VideoLlavaConfig
    decoder_type = VideoLlavaModel

    def get_image_features(self, pixel_values, **kwargs):
        return self.model.get_image_features(pixel_values, **kwargs)
