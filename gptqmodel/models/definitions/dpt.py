# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.dpt.checkpoint import checkpoint_key
from .vit import ViTQModel


class DPTQModel(ViTQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dpt.configuration.DPTConfig",
        model_class="gptqmodel.models.ports.dpt.modeling.DPTForDepthEstimation",
        processor_class="gptqmodel.models.ports.depth_anything.processing.DepthAnythingProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.IMAGE_TO_DEPTH]
    lm_head = "depth_head"
