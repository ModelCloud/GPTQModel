# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class ReformerQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.reformer.ReformerConfig",
        model_class="gptqmodel.models.ports.reformer.ReformerModelWithLMHead",
    )
    lm_head = "lm_head.decoder"
    pre_lm_head_norm_module = "reformer.encoder.layer_norm"
    layer_modules_strict = False
    lazy_checkpoint_aliases = (
        (r"^lm_head\.decoder\.bias$", "lm_head.bias"),
        (r"\.self_attn\.layer_norm\.", ".attention.layer_norm."),
        (r"\.self_attn\.output\.out\.", ".attention.output.dense."),
        (r"\.mlp\.layer_norm\.", ".feed_forward.layer_norm."),
        (r"\.mlp\.dense\.up\.", ".feed_forward.dense.dense."),
        (r"\.mlp\.output\.down\.", ".feed_forward.output.dense."),
        (r"\.self_attn\.attn\.fused_qk\.", ".attention.self_attention.query_key."),
        (r"\.self_attn\.attn\.q\.", ".attention.self_attention.query."),
        (r"\.self_attn\.attn\.k\.", ".attention.self_attention.key."),
        (r"\.self_attn\.attn\.v\.", ".attention.self_attention.value."),
        (r"\.embeddings\.token_embedding\.", ".embeddings.word_embeddings."),
    )
    module_tree = ["reformer.encoder", "layers", "#", {
        "self_attn": {
            "layer_norm": ("layer_norm:!",),
            "attn": ("q:0", "k:0", "fused_qk:0", "v:0"),
            "output": ("out:1",),
        },
        "mlp": {
            "layer_norm": ("layer_norm:!",),
            "dense": ("up:0",),
            "output": ("down:1",),
        },
    }]

    def awq_fold_declarations(self, layer):
        # Shared LSH query/key vectors have per-token normalization.
        return []


class ReformerSequenceClassificationQModel(ReformerQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class=ReformerQModel.loader.config_class,
        model_class="gptqmodel.models.ports.reformer.classification.ReformerForSequenceClassification",
    )
    lm_head = None
