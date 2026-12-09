# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..base import BaseQModel
from ..local import LocalModelLoader


class Molmo3QModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.molmo3.configuration_molmo3.Molmo3Config",
        model_class="gptqmodel.models.ports.molmo3.modeling_molmo3.Molmo3ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    require_load_processor = True
    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    module_tree = [
        "model", "language_model", "layers", "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q_proj:0", "k_proj:0", "v_proj:0",
                "q_norm:!", "k_norm:!", "o_proj:1",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
        },
    ]

    def awq_fold_declarations(self, layer):
        return []
