# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.vitpose.checkpoint import backbone_key, checkpoint_key
from .vit import ViTQModel


class VitPoseQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    # Per-dataset projections can see no calibration rows. Only pack the shared MLP and attention.
    module_tree = [*ViTQModel.module_tree[:-1], {
        **ViTQModel.module_tree[-1],
        "mlp.experts": tuple(f"{i}:!" for i in range(6)),
    }]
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

    def finalize_input_capture_example(self, example):
        # Input capture prepends a dimension to 1-D rows. Restore one expert ID per crop.
        if "dataset_index" in example:
            example["dataset_index"] = example["dataset_index"].squeeze(0)
        return super().finalize_input_capture_example(example)


class VitPoseBackboneQModel(VitPoseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    modality = []
    lm_head = "vit.final_layernorm"
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vitpose.configuration.VitPoseBackboneConfig",
        model_class="gptqmodel.models.ports.vitpose.modeling.VitPoseBackbone",
        processor_class=VitPoseQModel.loader.processor_class,
        checkpoint_key_for_load=backbone_key,
    )
    checkpoint_key_for_load = staticmethod(backbone_key)
    checkpoint_key_for_lazy_load = staticmethod(backbone_key)
