# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bridgetower.processing import BridgeTowerImageProcessor
from ..groupvit.processing import GroupViTProcessor
from .configuration import ViltConfig


class ViltImageProcessor(BridgeTowerImageProcessor):
    size = {"shortest_edge": 384}
    image_mean = image_std = [0.5] * 3
    do_center_crop = False


class ViltProcessor(GroupViTProcessor):
    image_processor_class = ViltImageProcessor
    config_class = ViltConfig


class ViltPairProcessor(ViltProcessor):
    def __call__(self, images, text=None, *, return_tensors="pt", **kwargs):
        inputs = super().__call__(images, text, return_tensors=return_tensors, **kwargs)
        if text is None or len(inputs["pixel_values"]) != 2 * len(inputs["input_ids"]):
            raise ValueError("ViLT NLVR2 requires two consecutive images per statement")
        for key in ("pixel_values", "pixel_mask"):
            if key in inputs:
                values = inputs[key]
                inputs[key] = values.reshape(len(values) // 2, 2, *values.shape[1:])
        return inputs
