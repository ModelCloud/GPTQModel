# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from .base_qwen3_vl import DeepStackReplayMixin


class GraniteDoclingQModel(DeepStackReplayMixin, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.granite_docling.GraniteDoclingConfig",
        model_class="gptqmodel.models.ports.granite_docling.GraniteDoclingForConditionalGeneration",
        processor_class="gptqmodel.models.ports.granite_docling.GraniteDoclingProcessor",
    )
    # The release carries auxiliary multi-token-prediction weights outside the inference graph.
    out_of_model_tensors = {"prefixes": ["mtp"]}
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    require_load_processor = True
    conversation_calibration = True
    pre_lm_head_norm_module = "model.text_model.norm"
    rotary_embedding = "model.text_model.rotary_emb"
    module_tree = [
        "model",
        "text_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": ("q:0:q:in=x", "k:0:k:in=x", "v:0:v:in=x", "out:1:o"),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
        },
    ]

    def calibration_device_module_paths(self):
        paths = ("model.vision_model", "model.text_model.token_embedding", "model.text_model.rotary_emb")
        return paths + (("model.density_router",) if self.model.model.density_router is not None else ())

    def awq_fold_declarations(self, layer):
        # Plain AWQ until scale searches have been qualified with deep-stack residuals.
        return []
