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
