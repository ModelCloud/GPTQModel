# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.vitpose.checkpoint import checkpoint_key
from .vit import ViTQModel


class VitPoseQModel(ViTQModel):
    modality = [MODALITY.POSE_ESTIMATION]
    lm_head = "head"
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vitpose.configuration.VitPoseConfig",
        model_class="gptqmodel.models.ports.vitpose.modeling.VitPoseForPoseEstimation",
        processor_class="gptqmodel.models.ports.vitpose.processing.VitPoseProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
