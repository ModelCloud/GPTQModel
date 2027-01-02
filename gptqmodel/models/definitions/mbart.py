# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the mBART decoder for translation, classification and span extraction."""

from dataclasses import replace

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import BART_SHARED_EMBEDDING_ALIASES

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.mbart.checkpoint import checkpoint_key
from .seq_decoders import MBartQModel


class MBartTranslationQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=MBartQModel.loader.config_class,
        model_class="gptqmodel.models.ports.mbart.modeling.MBartForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    pre_lm_head_norm_module = "model.decoder.final_layernorm"
    module_tree = ["model", "decoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm:!": (),
        "cross_attn": ("q:2", "k:3", "v:3", "out:4"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:5", "down:6"),
    }]

    @classmethod
    def get_lazy_checkpoint_aliases(cls, config):
        return BART_SHARED_EMBEDDING_ALIASES if config.tie_word_embeddings else ()

    def awq_fold_declarations(self, layer):
        return []


class MBartClassificationQModel(MBartTranslationQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = replace(
        MBartTranslationQModel.loader,
        model_class="gptqmodel.models.ports.mbart.modeling.MBartForSequenceClassification",
    )
    # There is no vocabulary projection. The embedding tie joins the two stacks.
    lm_head = None


class MBartQuestionAnsweringQModel(MBartTranslationQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = replace(
        MBartTranslationQModel.loader,
        model_class="gptqmodel.models.ports.mbart.modeling.MBartForQuestionAnswering",
    )
    lm_head = None


def mbart_definition(architectures, is_encoder_decoder):
    if architectures == ["MBartForQuestionAnswering"]:
        return MBartQuestionAnsweringQModel
    if architectures == ["MBartForSequenceClassification"]:
        return MBartClassificationQModel
    if architectures == ["MBartForConditionalGeneration"] or (not architectures and is_encoder_decoder):
        return MBartTranslationQModel
    return MBartQModel
