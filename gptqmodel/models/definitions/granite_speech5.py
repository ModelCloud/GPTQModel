# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the Conformer attention and feed-forward projections."""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader
from ..ports.granite_speech5.checkpoint import checkpoint_key, conditioning_owner
from ..ports.granite_speech5.modeling import subsample_mask


class GraniteSpeech5CTCQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.granite_speech5.configuration.GraniteSpeech5CTCConfig",
        model_class="gptqmodel.models.ports.granite_speech5.modeling.GraniteSpeech5ForCTC",
        processor_class="gptqmodel.models.ports.granite_speech5.processing.GraniteSpeech5Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_processor = True
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = ["encoder", "layers", "#", {
        "self_conditioning:!": ("ctc_head:!", "feedback:!"),
        "mlp_before_layernorm:!": (),
        "mlp_before": ("up:0", "down:1"),
        "self_attn_layer_norm:!": (),
        "self_attn": ("q:2", "k:2", "v:2", "out:3", "relative_key_embedding:!"),
        "conv_layernorm:!": (),
        "conv:!": ("up:!", "depth_conv:!", "batchnorm:!", "down:!"),
        "mlp_layernorm:!": (),
        "mlp": ("up:4", "down:5"),
        "final_layernorm:!": (),
    }]

    @classmethod
    def get_lazy_checkpoint_aliases(cls, config):
        owner = conditioning_owner(config.encoder_config).replace(".", r"\.")
        return (
            (rf"^encoder\.{owner}\.ctc_head(?=\.)", "encoder.out"),
            (rf"^encoder\.{owner}\.feedback(?=\.)", "encoder.out_mid"),
            (r"^lm_head(?=\.)", "ctc_head"),
        )

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.encoder(example["input_features"], attention_mask=example.get("attention_mask"))

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        keep = additional_inputs.get("attention_mask")
        if keep is not None:
            additional_inputs["attention_mask"] = subsample_mask(keep.bool(), layer.prior_subsampling)
        return additional_inputs

    def prepare_layer_replay_keep_mask(self, layer, layer_input, additional_inputs, keep_mask, target_device):
        return additional_inputs.get("attention_mask")

    def awq_fold_declarations(self, layer):
        return []
