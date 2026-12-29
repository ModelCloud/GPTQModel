# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..depth_anything.configuration import DepthAnythingDinoV2Config


class Dinov2Config(DepthAnythingDinoV2Config):
    def __post_init__(self, **kwargs):
        self.out_indices = (self.layers_hidden,)
        self.out_features = None
        super().__post_init__(**kwargs)
        if self.architectures and self.architectures != ["Dinov2Model"]:
            raise ValueError("DINOv2 feature extraction requires a standalone Dinov2Model")
