# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..local import LocalModelLoader
from ..ports.rf_detr.checkpoint import checkpoint_key
from .depth_anything import DepthAnythingQModel


class RfDetrQModel(DepthAnythingQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.rf_detr.configuration.RfDetrConfig",
        model_class="gptqmodel.models.ports.rf_detr.modeling.RfDetrForObjectDetection",
        processor_class="gptqmodel.models.ports.rf_detr.processing.RfDetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = []
    lm_head = "class_embed"
