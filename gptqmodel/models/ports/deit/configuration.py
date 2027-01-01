# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class DeiTConfig(ViTConfig):
    model_type = "deit"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and self.architectures not in (
            ["DeiTForImageClassificationWithTeacher"],
            ["DeiTForImageClassification"],
            ["DeiTModel"],
            ["DeiTForMaskedImageModeling"],
        ):
            raise ValueError(f"Unsupported DeiT architecture {self.architectures}")
