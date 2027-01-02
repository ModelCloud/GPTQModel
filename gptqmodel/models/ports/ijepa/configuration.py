# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class IJepaConfig(ViTConfig):
    model_type = "ijepa"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and self.architectures not in (["IJepaModel"], ["IJepaForImageClassification"]):
            raise ValueError("I-JEPA supports the feature encoder and image classifier")
