# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare Granite 4.0 Vision tiles and expand downsampled image placeholders."""

import json

from ....utils.hub import cached_file
from ....utils.loading import load_tokenizer
from ..llava_next.geometry import feature_count
from ..llava_next.processing import LlavaNextProcessor
from ..native.auto import _hub_options
from ..native.clip.image_processing_clip import CLIPImageProcessor
from .configuration import Granite4VisionConfig


class Granite4VisionProcessor(LlavaNextProcessor):
    model_input_names = ["input_ids", "attention_mask", "pixel_values", "image_sizes"]

    @classmethod
    def load(cls, src, tokenizer=None, config=None, subfolder="", auth=None, **kwargs):
        hub_options = _hub_options(auth, kwargs)
        if config is None:
            config = Granite4VisionConfig.load(src, subfolder=subfolder, auth=auth, **kwargs)
        if tokenizer is None:
            tokenizer = load_tokenizer(src, model_config=config, subfolder=subfolder, **hub_options)
        metadata = cached_file(src, "processor_config.json", subfolder=subfolder, **hub_options)
        with open(metadata, encoding="utf-8") as handle:
            settings = json.load(handle)
        image_settings = settings.get("image_processor")
        if image_settings is None:
            processor = CLIPImageProcessor.load(src, subfolder=subfolder, auth=auth, **kwargs)
        else:
            processor = CLIPImageProcessor.from_dict(image_settings)
        return cls(processor, tokenizer, config, settings.get("image_token", "<image>"), tokenizer.chat_template)

    def _tile(self, image):
        pixels, size, grid = self._image_tiles(image)
        vision = self.config.vision_config
        tile_side = vision.image_size // vision.patch_size
        downsized = tile_side // self.config.window_side * self.config.query_side
        count = feature_count(size, grid, downsized, False, self.config.use_image_newline_parameter)
        return pixels, size, count
