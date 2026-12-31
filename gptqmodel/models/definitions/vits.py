# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pack MMS VITS text-attention linears and preserve dense synthesis."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.vits.checkpoint import checkpoint_key


class VitsQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.vits.configuration.VitsConfig",
        model_class="gptqmodel.models.ports.vits.modeling.VitsModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    module_tree = ["text_encoder", "encoder", "layers", "#", {
        "self_attn": ("q:0", "k:0", "v:0", "out:1", "relative:!"),
        "self_attn_layer_norm:!": (),
        "mlp": ("up:!", "down:!"),
        "final_layernorm:!": (),
    }]

    def awq_fold_declarations(self, layer):
        return []
