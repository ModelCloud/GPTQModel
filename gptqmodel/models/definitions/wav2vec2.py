# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the six Transformer linears per block of a Wav2Vec2 acoustic encoder."""

from dataclasses import replace

import torch
from torch import nn

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.wav2vec2.checkpoint import checkpoint_key, encoder_checkpoint_key


class Wav2Vec2CTCQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.wav2vec2.configuration.Wav2Vec2Config",
        model_class="gptqmodel.models.ports.wav2vec2.modeling.Wav2Vec2ForCTC",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_processor = True
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = ["wav2vec2", "encoder", "layers", "#", {
        "self_attn_layer_norm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "final_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]

    def pre_quantize_generate_hook_start(self):
        source = self.checkpoint_source
        embedding = self.model.base_model.mask_embedding
        if source is not None and embedding is not None and embedding.weight.is_meta:
            owner = ".".join(filter(None, (self.model.base_model_prefix, "mask_embedding")))
            if source.resolve_tensor_source(owner, "weight")[0] is None:
                values = torch.empty_like(embedding.weight, device="cpu").uniform_()
                embedding.weight = nn.Parameter(values)
        super().pre_quantize_generate_hook_start()

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.base_model(example["input_values"], attention_mask=example.get("attention_mask"))

    def awq_fold_declarations(self, layer):
        return []


class Wav2Vec2ClassificationQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.wav2vec2.configuration.Wav2Vec2Config",
        model_class="gptqmodel.models.ports.wav2vec2.modeling.Wav2Vec2ForSequenceClassification",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2AudioProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_tokenizer = False
    modality = []
    lm_head = "classifier"


class Wav2Vec2XVectorQModel(Wav2Vec2ClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2ClassificationQModel.loader,
        model_class="gptqmodel.models.ports.wav2vec2.xvector.Wav2Vec2ForXVector",
    )


class Wav2Vec2FrameClassificationQModel(Wav2Vec2ClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2ClassificationQModel.loader,
        model_class="gptqmodel.models.ports.wav2vec2.modeling.Wav2Vec2ForAudioFrameClassification",
    )


class Wav2Vec2EncoderQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.wav2vec2.configuration.Wav2Vec2Config",
        model_class="gptqmodel.models.ports.wav2vec2.modeling.Wav2Vec2Model",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2AudioProcessor",
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(encoder_checkpoint_key)
    require_load_tokenizer = False
    modality = []
    module_tree = Wav2Vec2CTCQModel.module_tree[1:]

    @classmethod
    def get_base_modules(cls, model):
        frontend = [name for name, _ in model.named_children() if name != "encoder"]
        return frontend + super().get_base_modules(model)


def wav2vec2_definition(architectures):
    if "Wav2Vec2Model" in (architectures or ()):
        return Wav2Vec2EncoderQModel
    if "Wav2Vec2ForSequenceClassification" in (architectures or ()):
        return Wav2Vec2ClassificationQModel
    if "Wav2Vec2ForXVector" in (architectures or ()):
        return Wav2Vec2XVectorQModel
    if "Wav2Vec2ForAudioFrameClassification" in (architectures or ()):
        return Wav2Vec2FrameClassificationQModel
    return Wav2Vec2CTCQModel
