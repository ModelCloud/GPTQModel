# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LLaVA-NeXT video with frame-wise pooling before language projection."""

from torch import nn

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..llava_next.modeling import LlavaNextConfig, LlavaNextModel
from ..llava_next.multimodal import LlavaImageVideoForConditionalGeneration, LlavaImageVideoModel
from ..runtime import BaseModelOutputWithPooling


class LlavaNextVideoConfig(LlavaNextConfig):
    model_type = "llava_next_video"
    attribute_map = {"image_token_id": "image_token_index", "video_token_id": "video_token_index"}
    image_token_index: int = 32001
    video_token_index: int = 32000
    spatial_pool_mode: str = "average"
    spatial_pool_stride: int = 2
    spatial_pool_out_channels: int | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.spatial_pool_stride <= 0 or self.spatial_pool_stride > self.vision_config.image_size // self.vision_config.patch_size:
            raise ValueError("Video pooling stride must fit the patch grid")
        if self.spatial_pool_mode not in ("average", "max", "conv"):
            raise ValueError(f"Unsupported video pooling mode {self.spatial_pool_mode}")
        layers = self.vision_feature_layer
        width = self.vision_config.hidden_size * (len(layers) if isinstance(layers, list) else 1)
        if self.spatial_pool_out_channels is None:
            self.spatial_pool_out_channels = width
        if self.spatial_pool_mode == "conv" and self.spatial_pool_out_channels != width:
            raise ValueError("Video convolution output width must match the projector input")


class LlavaNextVideoModel(LlavaImageVideoModel, LlavaNextModel):
    video_inputs = EncoderInputTraits("pixel_values_videos", ("vision_feature_layer", "vision_feature_select_strategy"))

    config_class = LlavaNextVideoConfig

    def __init__(self, config):
        super().__init__(config)
        stride = config.spatial_pool_stride
        if config.spatial_pool_mode == "conv":
            width = config.spatial_pool_out_channels
            self.video_pool = nn.Conv2d(width, width, kernel_size=stride, stride=stride)
        elif config.spatial_pool_mode == "average":
            self.video_pool = nn.AvgPool2d(kernel_size=stride, stride=stride)
        else:
            self.video_pool = nn.MaxPool2d(kernel_size=stride, stride=stride)
        self.post_init()

    def get_video_features(self, pixel_values_videos, vision_feature_layer=None, vision_feature_select_strategy=None, **kwargs):
        if pixel_values_videos.ndim != 5 or not pixel_values_videos.size(0) or not pixel_values_videos.size(1):
            raise ValueError("Supply a nonempty video batch with shape [clips, frames, channels, height, width]")
        batch, frames, *shape = pixel_values_videos.shape
        _, patches = self._select_vision_features(pixel_values_videos.reshape(batch * frames, *shape),
                                                 vision_feature_layer, vision_feature_select_strategy)
        side = self.config.vision_config.image_size // self.config.vision_config.patch_size
        # CLIP's class token has no location on the spatial patch grid.
        if patches.shape[1] == side ** 2 + 1:
            patches = patches[:, 1:]
        grid = patches.transpose(1, 2).reshape(batch * frames, patches.shape[-1], side, side)
        pooled = self.video_pool(grid).flatten(2).transpose(1, 2)
        features = self.multi_modal_projector(pooled).reshape(batch, frames * pooled.shape[1], -1)
        return BaseModelOutputWithPooling(pooler_output=features)


class LlavaNextVideoForConditionalGeneration(LlavaImageVideoForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = LlavaNextVideoConfig
    decoder_type = LlavaNextVideoModel
