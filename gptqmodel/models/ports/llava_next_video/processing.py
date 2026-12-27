# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LLaVA-NeXT image tiles and uniformly sized video clips."""

from ..llava_next.video_processing import LlavaImageVideoProcessor
from .modeling import LlavaNextVideoConfig


class LlavaNextVideoProcessor(LlavaImageVideoProcessor):
    config_class = LlavaNextVideoConfig

    def _video_defaults(self):
        tile = self.config.vision_config.image_size
        return {"size": {"shortest_edge": tile}, "crop_size": {"height": tile, "width": tile},
                "do_center_crop": True, "do_resize": True, "do_rescale": True, "do_normalize": True,
                "do_convert_rgb": True, "image_mean": self.image_processor.image_mean,
                "image_std": self.image_processor.image_std, "resample": self.image_processor.resample}

    def _video_token_count(self, patches, frames):
        return frames * (patches // self.config.spatial_pool_stride) ** 2
