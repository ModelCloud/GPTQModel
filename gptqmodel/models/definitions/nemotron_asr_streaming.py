# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.nemotron_asr_streaming.checkpoint import checkpoint_key_for_load
from .parakeet import ParakeetRNNTQModel


class NemotronAsrStreamingQModel(ParakeetRNNTQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.nemotron_asr_streaming.configuration.NemotronAsrStreamingConfig",
        model_class="gptqmodel.models.ports.nemotron_asr_streaming.modeling.NemotronAsrStreamingForRNNT",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    module_tree = ["encoder", "layers", "#", {
        "mlp_before_layernorm:!": (),
        "mlp_before": ("up:0:up", "down:1:down"),
        "self_attn_layer_norm:!": (),
        "self_attn:!": ("q:2", "k:2", "v:2", "out:3", "relative_k_proj:!"),
        "conv_layernorm:!": (),
        "conv:!": ("up_conv:!", "depth_conv:!", "norm:!", "down_conv:!"),
        "mlp_layernorm:!": (),
        "mlp": ("up:4:up", "down:5:down"),
        "final_layernorm:!": (),
    }]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.encoder(
            example["input_features"],
            attention_mask=example.get("attention_mask"),
            num_lookahead_tokens=example.get("num_lookahead_tokens"),
        )
