# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class RecurrentGemmaQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.recurrent_gemma.RecurrentGemmaConfig",
        model_class="gptqmodel.models.ports.recurrent_gemma.RecurrentGemmaForCausalLM",
    )
    pre_lm_head_norm_module = "model.final_norm"
    layer_modules_strict = False
    @staticmethod
    def checkpoint_key_for_load(name: str) -> str:
        return name.replace(".mlp_block.", ".mlp.")

    @staticmethod
    def checkpoint_key_for_save(name: str) -> str:
        return name.replace(".mlp.", ".mlp_block.")

    module_tree = ["model", "layers", "#", {
        "temporal_pre_norm": ("temporal_pre_norm:!",),
        "temporal_block": ("linear_x:0", "linear_y:0", "linear_out:1", "conv_1d:!", "rg_lru:!",
                           "q:0", "k:0", "v:0", "out:1", "rotary_emb:!"),
        "channel_pre_norm": ("channel_pre_norm:!",),
        "mlp": ("gate:0", "up:0", "down:1"),
    }]

    def awq_fold_declarations(self, layer):
        # Keep offsets in the Gemma norms and diagonal RG-LRU gates in source precision.
        return []
