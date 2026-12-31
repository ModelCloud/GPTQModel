# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..fusable import FusableConfig
from ..local import LocalModelLoader
from .llama import LlamaQModel


class SmolVLMQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    fusable = FusableConfig("smolvlm").merge(LlamaQModel.fusable)

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    pre_lm_head_norm_module = "model.text_model.norm"
    rotary_embedding = "model.text_model.rotary_emb"

    module_tree = [
        "model",
        "text_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"padding": True}
    require_trust_remote_code = False
    # `SmolVLMProcessor.__init__` in transformers raises without `num2words`, so
    # surface the dependency here instead of failing deep inside the processor.
    require_pkgs = ["num2words"]

    calibration_device_modules = (
        "model.text_model.token_embedding",
        "model.text_model.norm",
        "model.text_model.rotary_emb",
        "model.vision_model",
        "model.connector",
    )


__all__ = ["SmolVLMQModel"]
