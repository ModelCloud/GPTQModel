# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class DeiTConfig(ViTConfig):
    model_type = "deit"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and "DeiTForImageClassificationWithTeacher" not in self.architectures:
            raise ValueError("DeiT requires a distilled classifier checkpoint with both prediction heads")
