# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from .bert_decoders import BERT_ROBERTA_CHECKPOINT_ALIASES


class GitQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.git.GitConfig",
        model_class="gptqmodel.models.ports.git.GitForCausalLM",
        processor_class="gptqmodel.models.ports.git.processing.GitProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    conversation_calibration = True
    accept_processor_calibration_rows = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    calibration_vision_module = "git.image_encoder"
    lm_head = "output"
    lazy_checkpoint_aliases = BERT_ROBERTA_CHECKPOINT_ALIASES
    calibration_device_modules = ("git.embeddings", "git.image_encoder", "git.visual_projection",
                                  "git.img_temporal_embedding")
    module_tree = ["git", "encoder", "layer", "#", {
        "attention.self": ("q:0", "k:0", "v:0"),
        "attention.output": ("out:1", "LayerNorm:!"),
        "intermediate": ("up:2",),
        "output": ("down:3", "LayerNorm:!"),
    }]
    awq_hand_declared_folds = True

    def awq_fold_declarations(self, layer):
        # The text decoder normalizes after each residual, and its FFN uses GELU.
        return ()
