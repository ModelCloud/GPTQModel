# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LLaVA-OneVision input preparation for single images, photo groups, and video."""

import torch
from torch.nn import functional as F

from ..llava_next.video_processing import LlavaImageVideoProcessor
from ..runtime.image_utils import SizeDict, is_valid_image, make_nested_list_of_images
from .geometry import image_layout
from .modeling import LlavaOnevisionConfig


class LlavaOnevisionProcessor(LlavaImageVideoProcessor):
    config_class = LlavaOnevisionConfig

    def _video_defaults(self):
        tile = self.config.vision_config.image_size
        return {"size": {"height": tile, "width": tile}, "do_resize": True, "do_rescale": True, "do_normalize": True,
                "do_convert_rgb": True, "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "resample": 3}

    def _video_token_count(self, patches, frames):
        return frames * ((patches + 1) // 2) ** 2 + int(self.config.use_image_newline_parameter)

    def _single_view(self, image):
        pixels = self._rgb(image)
        h, w = pixels.shape[-2:]
        side = max(h, w)
        color = torch.tensor(self.image_processor.image_mean).mul(255).to(pixels)
        square = color.reshape(-1, 1, 1).expand(pixels.shape[0], side, side).clone()
        y, x = (side - h) // 2, (side - w) // 2
        square[:, y:y+h, x:x+w] = pixels
        tile = self.config.vision_config.image_size
        resized = self.image_processor.resize(square, SizeDict(height=tile, width=tile), self.image_processor.resample)
        values = self.image_processor(resized, do_resize=False, do_center_crop=False, return_tensors="pt")
        return values.pixel_values, (h, w)

    def _image_batch(self, images):
        vision = self.config.vision_config
        patches = vision.image_size // vision.patch_size
        # A flat list describes independent views. Nest images to group them
        # into the same conversation and use an overview for each image.
        if isinstance(images, (list, tuple)) and images and all(is_valid_image(image) for image in images):
            images = [[image] for image in images]
        groups = make_nested_list_of_images(images)
        if not any(groups):
            raise ValueError("Supply at least one OneVision image")
        sizes, counts, tiles = [], [], []
        newline = int(self.config.use_image_newline_parameter)
        for group in groups:
            for image in group:
                if len(group) == 1:
                    pixels, size, grid = self._image_tiles(image)
                    _, _, (height, width) = image_layout(size, grid, patches, self.config.max_image_tiles)
                    count = patches ** 2 + height * (width + newline)
                else:
                    pixels, size = self._single_view(image)
                    count = patches ** 2 + newline
                sizes.append(size)
                counts.append(count)
                tiles.append(pixels)
        width = max(t.shape[0] for t in tiles)
        batch = torch.stack([F.pad(t, (0, 0, 0, 0, 0, 0, 0, width - t.shape[0])) for t in tiles])
        return {
            "pixel_values": batch,
            "image_sizes": torch.tensor(sizes),
            "batch_num_images": torch.tensor([len(group) for group in groups]),
        }, counts
