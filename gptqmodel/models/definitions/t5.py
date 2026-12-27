# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize T5 and FLAN-T5 text decoders from paired source and target batches."""

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.t5.checkpoint import LAZY_CHECKPOINT_ALIASES, checkpoint_key, checkpoint_key_for_lazy_load


class T5QModel(BaseQModel):
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.t5.configuration.T5Config",
        model_class="gptqmodel.models.ports.t5.modeling.T5ForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)
    lazy_checkpoint_aliases = LAZY_CHECKPOINT_ALIASES
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    pre_lm_head_norm_module = "decoder.norm"
    module_tree = ["decoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1", "relative_attention_bias:!"),
        "cross_attn_layer_norm:!": (),
        "cross_attn": ("q:2", "k:3", "v:3", "out:4"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:5", "down:6"),
    }]
    _gated_module_tree = [*module_tree[:-1], {**module_tree[-1], "mlp": ("gate:5", "up:5", "down:6")}]

    @classmethod
    def _model_module_tree(cls, model, quantize_config, detector=None):
        config = getattr(model, "config", None)
        if config is None:
            return cls.module_tree
        return cls._gated_module_tree if config.decoder.gated_mlp else T5QModel.module_tree

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "encoder"]

    def awq_fold_declarations(self, layer):
        return []


class MT5QModel(T5QModel):
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.t5.configuration.MT5Config",
        model_class="gptqmodel.models.ports.t5.modeling.MT5ForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = T5QModel._gated_module_tree
