# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the Transformer projections in the LASR acoustic encoder."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.lasr.checkpoint import checkpoint_key


class LasrCTCQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.lasr.configuration.LasrCTCConfig",
        model_class="gptqmodel.models.ports.lasr.modeling.LasrForCTC",
        processor_class="gptqmodel.models.ports.lasr.processing.LasrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_processor = True
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = ["encoder", "layers", "#", {
        "mlp_before_layernorm:!": (),
        "mlp_before": ("up:0", "down:1"),
        "self_attn_layer_norm:!": (),
        "self_attn": ("q:2", "k:2", "v:2", "out:3"),
        "conv_layernorm:!": (),
        "conv": ("up_conv:!", "depth_conv:!", "batchnorm:!", "down_conv:!"),
        "mlp_layernorm:!": (),
        "mlp": ("up:4", "down:5"),
        "final_layernorm:!": (),
    }]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.encoder(example["input_features"], attention_mask=example.get("attention_mask"))

    def awq_fold_declarations(self, layer):
        return []
