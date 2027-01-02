# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PP-Chart2Table uses the native GOT-OCR2 vision and Qwen2 text stacks."""

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.got_ocr2.modeling_got_ocr2 import GotOcr2ForConditionalGeneration, GotOcr2Model
from ..runtime import can_return_tuple
from .configuration import PPChart2TableConfig


class PPChart2TableModel(GotOcr2Model):
    image_inputs = EncoderInputTraits("pixel_values")

    config_class = PPChart2TableConfig

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        weight = self.vision_tower.get_input_embeddings().projection.weight
        return super().get_image_features(pixel_values.to(dtype=weight.dtype), **kwargs)


class PPChart2TableForConditionalGeneration(GotOcr2ForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = PPChart2TableConfig
    decoder_type = PPChart2TableModel
