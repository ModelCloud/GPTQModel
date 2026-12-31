# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.clipseg.checkpoint import checkpoint_key
from .vit import ViTQModel


class CLIPSegQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.clipseg.configuration.CLIPSegConfig",
        model_class="gptqmodel.models.ports.clipseg.modeling.CLIPSegForImageSegmentation",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("clip.vision_model.embeddings", "clip.vision_model.pre_layrnorm")
    lm_head = "decoder.transposed_convolution"
    module_tree = ["clip", "vision_model", *ViTQModel.module_tree[1:]]

    def awq_fold_declarations(self, layer):
        return []
