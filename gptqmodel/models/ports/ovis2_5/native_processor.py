# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Patch preparation and media delimiters for native-format Ovis2.5 inputs."""

from PIL import Image

from ..native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from ..native.qwen2_vl.processing_qwen2_vl import Qwen2VLProcessor
from ..native.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor


class Ovis2_5ImageProcessor(Qwen2VLImageProcessor):
    patch_size = 16
    temporal_patch_size = 1
    resample = Image.Resampling.BILINEAR
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)
    size = {"shortest_edge": 448 * 448, "longest_edge": 1344 * 1792}


class Ovis2_5VideoProcessor(Qwen2VLVideoProcessor):
    patch_size = 16
    temporal_patch_size = 1
    resample = Image.Resampling.BILINEAR
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)
    size = {"shortest_edge": 448 * 448, "longest_edge": 1344 * 1792}


class Ovis2_5Processor(Qwen2VLProcessor):
    return_mm_token_type_ids = False

    def __init__(self, image_processor=None, tokenizer=None, video_processor=None, chat_template=None, **kwargs):
        super().__init__(image_processor, tokenizer, video_processor, chat_template=chat_template, **kwargs)
        for kind in ("image", "video"):
            for marker in ("start", "end"):
                name = f"{kind}_{marker}_token"
                setattr(self, name, getattr(tokenizer, name))
                setattr(self, name + "_id", getattr(tokenizer, name + "_id"))

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        atoms = super().replace_image_token(image_inputs, image_idx, **kwargs)
        return self.image_start_token + atoms + self.image_end_token

    def replace_video_token(self, video_inputs, video_idx, **kwargs):
        atoms = super().replace_video_token(video_inputs, video_idx, **kwargs)
        return self.video_start_token + atoms + self.video_end_token
