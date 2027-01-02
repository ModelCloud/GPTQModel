# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 The HuggingFace Team
# SPDX-License-Identifier: Apache-2.0
"""Native computation with temporal-pooling ownership and native-format saving."""

from typing import TYPE_CHECKING

import torch
from torch import nn

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.auto import NativeModel
from ..native.kimi_k25.configuration_kimi_k25 import Kimi_K25Config
from ..native.kimi_k25.modeling_kimi_k25 import (
    Kimi_K25ForConditionalGeneration as NativeKimiForConditionalGeneration,
)
from ..native.kimi_k25.modeling_kimi_k25 import Kimi_K25Model as NativeKimiModel
from ..native.kimi_k25.modeling_kimi_k25 import (
    Kimi_K25ModelBase,
    Kimi_K25MultimodalProjection,
    Kimi_K25VisionModel,
)
from ..runtime import can_return_tuple


if TYPE_CHECKING:
    from .processing_kimi_k25 import Kimi_K25Processor


def __getattr__(name):
    # The processor imports the torchvision image processor. Keep config/model
    # importable in a base install by resolving the processor only on access.
    if name == "Kimi_K25Processor":
        from .processing_kimi_k25 import Kimi_K25Processor

        globals()[name] = Kimi_K25Processor
        return Kimi_K25Processor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class Kimi_K25Model(NativeKimiModel):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))

    def __init__(self, config):
        Kimi_K25ModelBase.__init__(self, config)
        self.vision_tower = Kimi_K25VisionModel.build(config.vision_config)
        self.language_model = NativeModel.build(config.text_config)
        self.mm_projector = Kimi_K25MultimodalProjection(config)
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        if image_grid_thw is None:
            raise ValueError("Kimi-K2.5 requires image_grid_thw for vision feature splitting.")
        vision_outputs = self.vision_tower(pixel_values, grid_thw=image_grid_thw, **kwargs)
        image_embeds = self.mm_projector(vision_outputs.pooler_output).squeeze(1)
        merge_area = self.vision_tower.merge_kernel_size[0] * self.vision_tower.merge_kernel_size[1]
        # The vision tower pools time already: each clip owns only its spatial grid.
        split_sizes = (image_grid_thw[:, 1:].prod(-1) // merge_area).tolist()
        vision_outputs.pooler_output = torch.split(image_embeds, split_sizes)
        return vision_outputs


class Kimi_K25ForConditionalGeneration(NativeKimiForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    def __init__(self, config):
        Kimi_K25ModelBase.__init__(self, config)
        self.model = Kimi_K25Model(config)
        text_config = self.model.language_model.config
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab, bias=False)
        self.post_init()

    def save(self, *args, save_original_format=False, **kwargs):
        # Native reverse QKV conversion also matches dense text q in 5.23.
        return super().save(*args, save_original_format=save_original_format, **kwargs)


__all__ = ["Kimi_K25Config", "Kimi_K25ForConditionalGeneration", "Kimi_K25Processor"]
