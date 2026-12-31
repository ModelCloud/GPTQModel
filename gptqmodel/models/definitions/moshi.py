# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader


class MoshiQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    lazy_checkpoint_aliases = (
        (r"\.fused_gate_up\.", ".fc1."),
        (r"\.down\.", ".fc2."),
    )
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.moshi.MoshiConfig",
        model_class="gptqmodel.models.ports.moshi.MoshiForCausalLM",
    )
    pre_lm_head_norm_module = "model.norm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": {key: (f"linear:{int(key == 'out')}",) for key in ("q", "k", "v", "out")},
        "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
        "mlp": ("fused_gate_up:0", "down:1"),
    }]

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return (
            name.replace(".mlp.fc1.", ".mlp.fused_gate_up.")
            .replace(".mlp.up.", ".mlp.fused_gate_up.")
            .replace(".mlp.fc2.", ".mlp.down.")
        )

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        return name.replace(".mlp.fused_gate_up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")

    def awq_fold_declarations(self, layer):
        return []
