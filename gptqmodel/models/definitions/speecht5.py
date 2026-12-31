# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the SpeechT5 ASR text decoder from waveform and transcript rows."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.speecht5.checkpoint import checkpoint_key
from .moonshine import MoonshineQModel


class SpeechT5QModel(MoonshineQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.speecht5.configuration.SpeechT5Config",
        model_class="gptqmodel.models.ports.speecht5.modeling.SpeechT5ForSpeechToText",
        processor_class="gptqmodel.models.ports.speecht5.processing.SpeechT5Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    pre_lm_head_norm_module = None
    calibration_device_modules = ("model.encoder", "model.decoder.token_embedding")
    module_tree = [*MoonshineQModel.module_tree[:-1], {
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "cross_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm": ("cross_attn_layer_norm:!",),
        "mlp": ("up:0", "down:1"),
        "final_layernorm": ("final_layernorm:!",),
    }]
