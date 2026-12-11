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
        "attn": ("q:0", "k:0", "v:0", "out:1"),
        "mlp_norm": ("mlp_norm:!:norm",),
        "mlp": ("fused_gate_up:0", "down:1"),
    }]

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Emit the published ``Wi``/``Wo`` leaves for ModernBERT checkpoints."""
        if ".attn.out." in name:
            return name.replace(".attn.out.", ".attn.Wo.")
        if ".mlp.gate_up." in name:
            return name.replace(".mlp.gate_up.", ".mlp.Wi.")
        if ".mlp.down." in name:
            return name.replace(".mlp.down.", ".mlp.Wo.")
        return name

    def awq_fold_declarations(self, layer):
        # The fused gated MLP prevents a linear fold into its output projection.
        return []
