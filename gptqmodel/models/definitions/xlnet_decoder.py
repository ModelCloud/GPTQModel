# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import DecoderCheckpointLoader


class XLNetDecoderQModel(BaseQModel):
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.xlnet_decoder.XLNetConfig",
        model_class="gptqmodel.models.ports.xlnet_decoder.XLNetLMHeadModel",
    )
    lm_head = "lm_loss"
    # XLNet attention owns raw rank-three projection tensors, shared across both streams.
    # The feed-forward intermediate GELU/other activation prevents a linear scale fold.
    module_tree = [
        "transformer",
        "layer",
        "#",
        {
            "rel_attn": ("rel_attn:!:nosrc",),
            "ff": ("layer_1:0:nosrc", "layer_2:1", "layer_norm:1:!:nosrc"),
        },
    ]
    awq_folds = ()
