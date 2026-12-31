# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native FSMT translations with packed decoder attention and MLP projections."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.fsmt.checkpoint import TIED_CHECKPOINT_ALIASES, checkpoint_key
from .marian import MarianTranslationQModel


class FSMTQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA_FLEX

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.fsmt.configuration.FSMTConfig",
        model_class="gptqmodel.models.ports.fsmt.modeling.FSMTForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    module_tree = MarianTranslationQModel.module_tree

    @classmethod
    def get_lazy_checkpoint_aliases(cls, config):
        return TIED_CHECKPOINT_ALIASES if config.tie_word_embeddings else ()

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "model.encoder"]

    def awq_fold_declarations(self, layer):
        return []
