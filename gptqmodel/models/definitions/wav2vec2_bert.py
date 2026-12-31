# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the split Conformer projections in Wav2Vec2-BERT CTC."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.wav2vec2_bert.checkpoint import checkpoint_key
from .wav2vec2 import Wav2Vec2CTCQModel


class Wav2Vec2BertCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.wav2vec2_bert.configuration.Wav2Vec2BertConfig",
        model_class="gptqmodel.models.ports.wav2vec2_bert.modeling.Wav2Vec2BertForCTC",
        processor_class="gptqmodel.models.ports.wav2vec2_bert.processing.Wav2Vec2BertProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = ["wav2vec2_bert", "encoder", "layers", "#", {
        "mlp_before_layernorm:!": (),
        "mlp_before": ("up:0", "down:1"),
        "self_attn_layer_norm:!": (),
        "self_attn": ("q:2", "k:2", "v:2", "out:3", "relative_key_embedding:!"),
        "conv": ("layernorm:!", "up_conv:!", "depth_conv:!", "depth_layernorm:!", "down_conv:!"),
        "mlp_layernorm:!": (),
        "mlp": ("up:4", "down:5"),
        "final_layernorm:!": (),
    }]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.base_model(example["input_features"], attention_mask=example.get("attention_mask"))
