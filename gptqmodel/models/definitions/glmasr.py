# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium


from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class GlmASRGPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA | caps.FLASH

    # `AutoModel` builds `GlmAsrModel`, which has no `lm_head` and nests the
    # text decoder directly under `language_model`. The checkpoint is a
    # `GlmAsrForConditionalGeneration`, so load the complete wrapper and
    # quantize the decoder through `model.language_model`.
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForMultimodalLM",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    require_load_processor = True

    # GLM-ASR keeps the speech encoder and projector at the top level while the
    # text decoder stays under `model.language_model`.
    lm_head = "lm_head"
    pre_lm_head_norm_module = ["model.language_model.norm", "language_model.norm"]
    rotary_embedding = "model.language_model.rotary_emb"

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

__all__ = ["GlmASRGPTQ"]
