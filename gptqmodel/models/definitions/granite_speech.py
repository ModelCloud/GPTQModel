# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Granite Speech's base language projections."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


def checkpoint_key(name):
    from ..ports.granite_speech.checkpoint import checkpoint_key as translate

    return translate(name)


class GraniteSpeechQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.granite_speech.configuration.GraniteSpeechConfig",
        model_class="gptqmodel.models.ports.granite_speech.modeling.GraniteSpeechForConditionalGeneration",
        processor_class="gptqmodel.models.ports.granite_speech.processing.GraniteSpeechProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    require_load_processor = True
    accept_processor_calibration_rows = True
    pre_lm_head_norm_module = "model.language_model.norm"
    calibration_device_modules = (
        "model.audio_tower", "model.projector", "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
    )
    module_tree = [
        "model", "language_model", "layers", "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # The speech LoRA adapter on q/v stays in the source dtype.
            "self_attn": (
                "q.base_layer:0:q", "q.lora_a:!", "q.lora_b:!", "k:0",
                "v.base_layer:0:v", "v.lora_a:!", "v.lora_b:!", "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    def awq_fold_declarations(self, layer):
        return []

    def after_model_load(self, model, load_quantized_model):
        model = super().after_model_load(model, load_quantized_model)
        if self.model_local_path is not None and model.config.has_lora_adapter and not model.config.speech_adapter_embedded:
            from ..ports.granite_speech.checkpoint import load_speech_adapter

            load_speech_adapter(model, self.model_local_path)
        return model
