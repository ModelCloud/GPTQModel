# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class BeitConfig(ViTConfig):
    model_type = "beit"
    use_mask_token: bool = False
    use_absolute_position_embeddings: bool = False
    use_relative_position_bias: bool = True
    use_shared_relative_position_bias: bool = False
    use_mean_pooling: bool = True
    layer_scale_init_value: float = 0.1

    classifier_architecture = "BeitForImageClassification"

    @property
    def layerscale_value(self):
        return self.layer_scale_init_value

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and self.classifier_architecture not in self.architectures:
            raise ValueError(f"{self.model_type} requires an image classification checkpoint")
        if self.use_mask_token or self.use_absolute_position_embeddings or not self.use_mean_pooling:
            raise ValueError(f"{self.model_type} requires mean pooling without absolute positions or a mask token")
        if not self.use_relative_position_bias or self.use_shared_relative_position_bias:
            raise ValueError(f"{self.model_type} requires per-layer relative position bias")
        if self.layer_scale_init_value <= 0 or not self.qkv_bias:
            raise ValueError(f"{self.model_type} requires residual scales and query/value biases")
