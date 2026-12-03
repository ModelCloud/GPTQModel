# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class ModernBertDecoderQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.modernbert_decoder.ModernBertDecoderConfig",
        model_class="gptqmodel.models.ports.modernbert_decoder.ModernBertDecoderForCausalLM",
    )
    lm_head = "decoder"
    pre_lm_head_norm_module = "lm_head.norm"
    module_tree = ["model", "layers", "#", {
        "attn_norm": ("attn_norm:!:nosrc",),
        "attn": ("q_proj:0", "k_proj:0", "v_proj:0", "Wo:1"),
        "mlp_norm": ("mlp_norm:!:norm",),
        "mlp": ("Wi:0", "Wo:1"),
    }]

    def awq_fold_declarations(self, layer):
        # The fused gated MLP prevents a linear fold into its output projection.
        return []
