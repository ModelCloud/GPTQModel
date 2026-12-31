# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class BeitConfig(ViTConfig):
    model_type = "beit"
    vocab_size: int = 8192
    use_mask_token: bool = False
    use_absolute_position_embeddings: bool = False
    use_relative_position_bias: bool = True
    use_shared_relative_position_bias: bool = False
    use_mean_pooling: bool = True
    layer_scale_init_value: float = 0.1

    segmentation_indices: list[int] | tuple[int, ...] = (3, 5, 7, 11)
    pool_scales: list[int] | tuple[int, ...] = (1, 2, 3, 6)
    auxiliary_channels: int = 256
    auxiliary_num_convs: int = 1
    auxiliary_concat_input: bool = False
    use_auxiliary_head: bool = True

    classifier_architecture = "BeitForImageClassification"
    feature_architecture = "BeitModel"

    @property
    def layerscale_value(self):
        return self.layer_scale_init_value

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        features = self.feature_architecture is not None and self.architectures == [self.feature_architecture]
        masked = self.model_type == "beit" and self.architectures == ["BeitForMaskedImageModeling"]
        if masked:
            if not self.use_mask_token or not self.use_shared_relative_position_bias or self.use_relative_position_bias:
                raise ValueError("Masked BEiT requires a mask token and only shared relative bias")
            if not self.use_mean_pooling or self.vocab_size < 1:
                raise ValueError("Masked BEiT requires the mean-pooling backbone and positive vocabulary size")
        elif self.model_type == "beit" and self.architectures == ["BeitForSemanticSegmentation"]:
            if min(self.pool_scales, default=0) < 1 or self.image_size < 2 * self.patch_size:
                raise ValueError("BEiT segmentation requires positive pooling scales and at least a 2x2 grid")
            indices = tuple(self.segmentation_indices)
            if (
                len(indices) != 4
                or indices != tuple(sorted(set(indices)))
                or not 1 <= indices[0] <= indices[-1] <= self.layers_hidden + 1
            ):
                raise ValueError("BEiT segmentation requires four ordered, one-based hidden state indices")
            if self.use_auxiliary_head and (self.auxiliary_num_convs != 1 or self.auxiliary_concat_input):
                raise ValueError("BEiT segmentation requires a single auxiliary convolution")
        elif not features and self.architectures and self.classifier_architecture not in self.architectures:
            raise ValueError(f"{self.model_type} requires an image classification checkpoint")
        if self.use_absolute_position_embeddings and (
            self.model_type != "beit" or self.architectures != [self.classifier_architecture]
        ):
            raise ValueError("Absolute positions require a BEiT image classifier")
        if features and self.model_type != "beit":
            if self.use_mean_pooling or self.use_relative_position_bias or not self.use_shared_relative_position_bias:
                raise ValueError(f"{self.model_type} features require shared relative position bias without mean pooling")
        elif not masked:
            if not self.use_mean_pooling:
                raise ValueError(f"{self.model_type} requires mean pooling")
            if self.use_relative_position_bias == self.use_absolute_position_embeddings or self.use_shared_relative_position_bias:
                raise ValueError(f"{self.model_type} requires either per-layer relative bias or absolute classifier positions")
        if self.use_mask_token and not masked:
            raise ValueError(f"{self.model_type} requires no mask token")
        if self.layer_scale_init_value <= 0 or not self.qkv_bias:
            raise ValueError(f"{self.model_type} requires residual scales and query/value biases")
