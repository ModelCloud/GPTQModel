# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.qianfan_ocr.checkpoint import checkpoint_key
from .internvl import InternVLQModel
from .qwen3 import Qwen3QModel


class QianfanOCRQModel(InternVLQModel):
    """Quantize Qianfan-OCR's language decoder, retaining its dense image path."""
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.qianfan_ocr.configuration.QianfanOCRConfig",
        model_class="gptqmodel.models.ports.qianfan_ocr.modeling.QianfanOCRForConditionalGeneration",
        processor_class="gptqmodel.models.ports.qianfan_ocr.processing.QianfanOCRProcessor",
        checkpoint_key_for_load=checkpoint_key,
        # Three tensors in the original release are indexed under the wrong shard.
        checkpoint_index_from_shard_headers=True,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    CHECKPOINT_MAP = ()
    fusable = None
    accept_processor_calibration_rows = True
    module_tree = ["model", "language_model", *Qwen3QModel.module_tree[1:]]

    def awq_fold_declarations(self, layer):
        return []
