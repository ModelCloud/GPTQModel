# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class ReformerQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.reformer.ReformerConfig",
        model_class="gptqmodel.models.ports.reformer.ReformerModelWithLMHead",
    )
    lm_head = "lm_head.decoder"
    pre_lm_head_norm_module = "reformer.encoder.layer_norm"
    layer_modules_strict = False
    module_tree = ["reformer.encoder", "layers", "#", {
        "attention": {
            "layer_norm": ("layer_norm:!",),
            "self_attention": ("query:0", "key:0", "query_key:0", "value:0"),
            "output": ("dense:1",),
        },
        "feed_forward": {
            "layer_norm": ("layer_norm:!",),
            "dense.dense": ("dense:0",),
            "output": ("dense:1",),
        },
    }]

    def awq_fold_declarations(self, layer):
        # Shared LSH query/key vectors have per-token normalization.
        return []
