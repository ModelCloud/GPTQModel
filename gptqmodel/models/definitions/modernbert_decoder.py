# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class ModernBertDecoderQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.modernbert_decoder.ModernBertDecoderConfig",
        model_class="gptqmodel.models.ports.modernbert_decoder.ModernBertDecoderForCausalLM",
    )
    lm_head = "decoder"
    pre_lm_head_norm_module = "lm_head.norm"
    module_tree = ["model", "layers", "#", {
        "attn_norm": ("attn_norm:!:nosrc",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "mlp_norm": ("mlp_norm:!:norm",),
        "mlp": ("fused_gate_up:0", "down:1"),
    }]

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Emit the published ``Wi``/``Wo`` leaves for ModernBERT checkpoints."""
        if ".token_embedding." in name:
            return name.replace(".token_embedding.", ".tok_embeddings.")
        if ".self_attn.out." in name:
            return name.replace(".self_attn.out.", ".self_attn.Wo.")
        if ".mlp.fused_gate_up." in name:
            return name.replace(".mlp.fused_gate_up.", ".mlp.Wi.")
        if ".mlp.down." in name:
            return name.replace(".mlp.down.", ".mlp.Wo.")
        return name

    def awq_fold_declarations(self, layer):
        # The fused gated MLP prevents a linear fold into its output projection.
        return []


class ModernBertDecoderSequenceQModel(ModernBertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ModernBertDecoderQModel.loader,
        model_class="gptqmodel.models.ports.modernbert_decoder.ModernBertDecoderForSequenceClassification",
    )
    calibration_inputs = "tensor_kwargs"
    lm_head = "classifier"
    pre_lm_head_norm_module = "head.norm"


def modernbert_decoder_definition(architectures):
    if architectures == ["ModernBertDecoderForSequenceClassification"]:
        return ModernBertDecoderSequenceQModel
    return ModernBertDecoderQModel
