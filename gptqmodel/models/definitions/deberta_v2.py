# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration
from ..local import LocalModelLoader
from ..ports.deberta_v2.checkpoint import checkpoint_key
from .bert_decoders import BertDecoderQModel


class DebertaV2QModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.deberta_v2.modeling.DebertaV2Config",
        model_class="gptqmodel.models.ports.deberta_v2.modeling.DebertaV2Model",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    lazy_checkpoint_aliases = ()
    module_tree = ["encoder", "layer", "#", {
        "attn.self": ("q:0:in=x", "k:0:in=x", "v:0:in=x"),
        "attn.output": ("out:0", "LayerNorm:!:nosrc"),
        "intermediate": ("up:0:nosrc",),
        "output": ("down:0", "LayerNorm:!:nosrc"),
    }]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings", "encoder.rel_embeddings", "encoder.LayerNorm")
    lm_head = None
    awq_folds = (AWQFoldDeclaration("attn.self.v", "attn.output.out"),)
