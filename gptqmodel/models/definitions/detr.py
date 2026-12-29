# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..local import LocalModelLoader
from ..ports.detr.checkpoint import checkpoint_key
from .d_fine import DFineQModel


class DetrQModel(DFineQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.detr.configuration.DetrConfig",
        model_class="gptqmodel.models.ports.detr.modeling.DetrForObjectDetection",
        processor_class="gptqmodel.models.ports.detr.processing.DetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("model.backbone", "model.input_projection")
    lm_head = "class_labels_classifier"


class TableTransformerQModel(DetrQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.detr.configuration.TableTransformerConfig",
        model_class="gptqmodel.models.ports.detr.modeling.TableTransformerForObjectDetection",
        processor_class="gptqmodel.models.ports.detr.processing.DetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
