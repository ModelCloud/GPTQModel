# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..groupvit.processing import GroupViTProcessor
from ..native.clip.image_processing_clip import CLIPImageProcessor
from ..runtime import SizeDict
from .configuration import BridgeTowerConfig


class BridgeTowerImageProcessor(CLIPImageProcessor):
    size = {"shortest_edge": 288}
    crop_size = {"height": 288, "width": 288}
    size_divisor = 32

    def resize(self, image, size, **kwargs):
        h, w = image.shape[-2:]
        scale = min(size.shortest_edge / min(h, w), int(size.shortest_edge * 1333 / 800) / max(h, w))

        def aligned(x):
            return max(1, int(x * scale + 0.5) // self.size_divisor) * self.size_divisor

        return super().resize(image, SizeDict(height=aligned(h), width=aligned(w)), **kwargs)

    def center_crop(self, image, size, **kwargs):
        if size.shortest_edge is not None:
            size = SizeDict(height=size.shortest_edge, width=size.shortest_edge)
        return super().center_crop(image, size, **kwargs)


class BridgeTowerProcessor(GroupViTProcessor):
    image_processor_class = BridgeTowerImageProcessor
    config_class = BridgeTowerConfig
