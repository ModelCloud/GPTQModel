# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader


class LlavaOnevision15QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    lazy_checkpoint_aliases = (
        (r"\.visual\.blocks\.(\d+)\.self_attn\.", r".visual.blocks.\1.attn."),
    )

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.llava_onevision1_5.LlavaOnevision15Config",
        model_class="gptqmodel.models.ports.llava_onevision1_5.LlavaOnevision15ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.llava_onevision1_5.processing.LlavaOnevision15Processor",
    )
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    require_load_processor = True
    conversation_calibration = True
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": (
                "q:0:q:in=x",
                "k:0:k:in=x",
                "v:0:v:in=x",
                "out:1:o",
                "q_norm:!",
                "k_norm:!",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
        },
    ]

    def calibration_device_module_paths(self):
        return ("model.visual", "model.language_model.token_embedding", "model.language_model.rotary_emb")

    def awq_fold_declarations(self, layer):
        # Plain AWQ until scale searches have been qualified on multimodal calibration.
        return []
