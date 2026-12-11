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
    lazy_checkpoint_aliases = (
        (r"\.attention\.output\.out\.", ".attention.output.dense."),
        (r"\.feed_forward\.dense\.up\.", ".feed_forward.dense.dense."),
        (r"\.feed_forward\.output\.down\.", ".feed_forward.output.dense."),
        (r"\.attention\.self_attention\.qk\.", ".attention.self_attention.query_key."),
        (r"\.attention\.self_attention\.q\.", ".attention.self_attention.query."),
        (r"\.attention\.self_attention\.k\.", ".attention.self_attention.key."),
        (r"\.attention\.self_attention\.v\.", ".attention.self_attention.value."),
        (r"\.embeddings\.token_embedding\.", ".embeddings.word_embeddings."),
    )
    module_tree = ["reformer.encoder", "layers", "#", {
        "attention": {
            "layer_norm": ("layer_norm:!",),
            "self_attention": ("q:0", "k:0", "fused_qk:0", "v:0"),
            "output": ("out:1",),
        },
        "feed_forward": {
            "layer_norm": ("layer_norm:!",),
            "dense": ("up:0",),
            "output": ("down:1",),
        },
    }]

    def awq_fold_declarations(self, layer):
        # Shared LSH query/key vectors have per-token normalization.
        return []
