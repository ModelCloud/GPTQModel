# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..groupvit.processing import GroupViTProcessor
from ..native.clip.image_processing_clip import CLIPImageProcessor
from ..runtime import ImagesKwargs, SizeDict
from .configuration import BridgeTowerConfig


class BridgeTowerImageKwargs(ImagesKwargs, total=False):
    size_divisor: int


class BridgeTowerImageProcessor(CLIPImageProcessor):
    valid_kwargs = BridgeTowerImageKwargs
    size = {"shortest_edge": 288}
    crop_size = {"height": 288, "width": 288}
    size_divisor = 32

    def _preprocess(self, images, *, size_divisor, **kwargs):
        # The shared resize loop calls self.resize without custom options.
        # Keep the request-specific alignment local to this call.
        if size_divisor != self.size_divisor:
            from copy import copy

            processor = copy(self)
            processor.size_divisor = size_divisor
            return super(BridgeTowerImageProcessor, processor)._preprocess(images, **kwargs)
        return super()._preprocess(images, **kwargs)

    def resize(self, image, size, size_divisor=None, **kwargs):
        divisor = self.size_divisor if size_divisor is None else size_divisor
        if divisor <= 0:
            raise ValueError("BridgeTower size_divisor must be positive")
        h, w = image.shape[-2:]
        scale = min(size.shortest_edge / min(h, w), int(size.shortest_edge * 1333 / 800) / max(h, w))

        def aligned(x):
            return max(1, int(x * scale + 0.5) // divisor) * divisor

        return super().resize(image, SizeDict(height=aligned(h), width=aligned(w)), **kwargs)

    def center_crop(self, image, size, **kwargs):
        if size.shortest_edge is not None:
            size = SizeDict(height=size.shortest_edge, width=size.shortest_edge)
        return super().center_crop(image, size, **kwargs)


class BridgeTowerProcessor(GroupViTProcessor):
    image_processor_class = BridgeTowerImageProcessor
    config_class = BridgeTowerConfig
