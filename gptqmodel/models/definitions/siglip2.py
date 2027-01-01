# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NaFlex calibration keeps the per-image patch mask and grid together."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .siglip import (
    SiglipQModel,
    SiglipTextQModel,
    SiglipVisionQModel,
    checkpoint_key,
    text_checkpoint_key,
    vision_checkpoint_key,
)


class Siglip2QModel(SiglipQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.siglip2.configuration_siglip2.Siglip2Config",
        model_class="gptqmodel.models.ports.native.siglip2.modeling_siglip2.Siglip2Model",
        processor_class="gptqmodel.models.ports.native.siglip2.processing_siglip2.Siglip2Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        tokenicer_options=(("pad_tokens", (0,)),),
        checkpoint_key_for_load=checkpoint_key,
    )

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.vision_model(
            example["pixel_values"], example["pixel_attention_mask"], example["spatial_shapes"]
        )


class Siglip2VisionQModel(SiglipVisionQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.siglip2.configuration_siglip2.Siglip2VisionConfig",
        model_class="gptqmodel.models.ports.native.siglip2.modeling_siglip2.Siglip2VisionModel",
        processor_class="gptqmodel.models.ports.native.siglip2.image_processing_siglip2.Siglip2ImageProcessor",
        checkpoint_key_for_load=vision_checkpoint_key,
    )


class Siglip2TextQModel(SiglipTextQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT, caps.TRAIT.DENSE})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.siglip2.configuration_siglip2.Siglip2TextConfig",
        model_class="gptqmodel.models.ports.native.siglip2.modeling_siglip2.Siglip2TextModel",
        checkpoint_key_for_load=text_checkpoint_key,
    )


class Siglip2ClassificationQModel(Siglip2QModel):
    """Reuse NaFlex capture and encoder AWQ groups, keeping the classification head dense."""

    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.siglip2.configuration_siglip2.Siglip2Config",
        model_class="gptqmodel.models.ports.native.siglip2.modeling_siglip2.Siglip2ForImageClassification",
        processor_class="gptqmodel.models.ports.native.siglip2.image_processing_siglip2.Siglip2ImageProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_tokenizer = False
    lm_head = "classifier"
