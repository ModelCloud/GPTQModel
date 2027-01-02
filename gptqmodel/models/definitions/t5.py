# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize T5-family decoders or standalone text encoders."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader, _checkpoint_keys
from ..ports.t5.checkpoint import (
    LAZY_CHECKPOINT_ALIASES,
    checkpoint_key,
    checkpoint_key_for_lazy_load,
    classification_checkpoint_key,
    classification_lazy_key,
)


class T5SharedHeadCheckpointLoader(DecoderCheckpointLoader):
    def validate_checkpoint(self, config):
        if config.model_type == "t5" and config.architectures in (["T5EncoderModel"], ["T5ForSequenceClassification"]):
            return
        super().validate_checkpoint(config)

    def load_config(self, src, **kwargs):
        config = super().load_config(src, **kwargs)
        if config.is_encoder_decoder and not config.tie_word_embeddings and kwargs.get("gguf_file") is None:
            keys = _checkpoint_keys(src, subfolder=kwargs.get("subfolder"))
            # These legacy exports can omit the output head independently of its logit scaling.
            if "shared.weight" in keys and not any(name.startswith("lm_head.") for name in keys):
                config.tie_word_embeddings = True
        return config


class T5QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = T5SharedHeadCheckpointLoader(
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
        "self_attn": ("q:0", "k:0", "v:0", "out:1", "relative_attn_bias:!"),
        "cross_attn_layer_norm:!": (),
        "cross_attn": ("q:2", "k:3", "v:3", "out:4"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:5", "down:6"),
    }]
    _gated_module_tree = [*module_tree[:-1], {**module_tree[-1], "mlp": ("gate:5", "up:5", "down:6")}]

    @classmethod
    def _model_module_tree(cls, model, quantization, detector=None):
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
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = T5SharedHeadCheckpointLoader(
        config_class="gptqmodel.models.ports.t5.configuration.MT5Config",
        model_class="gptqmodel.models.ports.t5.modeling.MT5ForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = T5QModel._gated_module_tree


class UMT5QModel(T5QModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = T5SharedHeadCheckpointLoader(
        config_class="gptqmodel.models.ports.t5.configuration.UMT5Config",
        model_class="gptqmodel.models.ports.t5.modeling.UMT5ForConditionalGeneration",
        config_architectures=("UMT5ForConditionalGeneration",),
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = T5QModel._gated_module_tree


class T5EncoderQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.t5.configuration.T5Config",
        model_class="gptqmodel.models.ports.t5.modeling.T5EncoderModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)
    lazy_checkpoint_aliases = LAZY_CHECKPOINT_ALIASES
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    lm_head = "encoder.norm"
    module_tree = ["encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1", "relative_attn_bias:!"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]
    _gated_module_tree = [*module_tree[:-1], {**module_tree[-1], "mlp": ("gate:2", "up:2", "down:3")}]

    @classmethod
    def _model_module_tree(cls, model, quantization, detector=None):
        return cls._gated_module_tree if model is not None and model.config.encoder.gated_mlp else cls.module_tree

    def awq_fold_declarations(self, layer):
        return []


class T5SequenceClassificationQModel(T5QModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=T5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.sequence_classification.T5ForSequenceClassification",
        checkpoint_key_for_load=classification_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(classification_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(classification_lazy_key)
    lm_head = None
