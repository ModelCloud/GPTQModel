# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the final PVTv2 classification stage."""

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.pvt_v2.checkpoint import checkpoint_key
from .segformer import SegformerQModel


class PvtV2QModel(SegformerQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pvt_v2.configuration.PvtV2Config",
        model_class="gptqmodel.models.ports.pvt_v2.modeling.PvtV2ForImageClassification",
        processor_class="gptqmodel.models.ports.swin.processing.SwinProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.IMAGE_CLASSIFICATION]
    lm_head = "classifier"
