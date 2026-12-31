# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader


class XLNetDecoderQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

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
            "mlp": ("up:0:nosrc", "down:1", "layer_norm:1:!:nosrc"),
        },
    ]
    awq_folds = ()

    @staticmethod
    def checkpoint_key_for_load(name: str) -> str:
        return name.replace(".ff.", ".mlp.")

    @staticmethod
    def checkpoint_key_for_save(name: str) -> str:
        return name.replace(".mlp.", ".ff.")
