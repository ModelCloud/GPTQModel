# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class RwkvQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.rwkv.RwkvConfig",
        model_class="gptqmodel.models.ports.rwkv.RwkvForCausalLM",
    )
    lm_head = "head"
    pre_lm_head_norm_module = "rwkv.ln_out"
    layer_modules_strict = False
    module_tree = ["rwkv", "blocks", "#", {
        "pre_ln": ("pre_ln:!",),
        "ln1": ("ln1:!",),
        "attention:!": ("key:0:nosrc", "value:0:nosrc", "receptance:0:nosrc", "output:1:nosrc"),
        "ln2": ("ln2:!",),
        "feed_forward:!": ("key:0:nosrc", "receptance:0:nosrc", "value:1:nosrc"),
    }]

    def awq_fold_declarations(self, layer):
        # Inputs contain independent learned mixtures of two sequence steps.
        return []
