# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class StandaloneDecoderLoader(LocalModelLoader):
    def load_config(self, model_id_or_path, **kwargs):
        config = super().load_config(model_id_or_path, **kwargs)
        architectures = tuple(config.architectures or ())
        task_class = self.model_class.rsplit(".", 1)[-1]
        if architectures:
            standalone = architectures == (task_class,)
        else:
            standalone = getattr(config, "is_decoder", False) and not config.is_encoder_decoder
        if not standalone:
            raise ValueError(f"This quantization definition requires a standalone {task_class} checkpoint.")
        return config


def _loader(family):
    prefix = "gptqmodel.models.ports.seq_decoders."
    return StandaloneDecoderLoader(config_class=prefix + family + "Config", model_class=prefix + family + "ForCausalLM")


class BartQModel(BaseQModel):
    loader = StandaloneDecoderLoader(config_class="gptqmodel.models.ports.native.bart.configuration_bart.BartConfig",
                                     model_class="gptqmodel.models.ports.native.bart.modeling_bart.BartForCausalLM")
    module_tree = ["model", "decoder", "layers", "#", {
        "self_attn_layer_norm:!": (), "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "out_proj:1"),
        "encoder_attn_layer_norm:!": (), "encoder_attn:!": (),
        "final_layer_norm:!": (), "fc1": ("fc1",), "fc2": ("fc2",),
    }]

    def awq_fold_declarations(self, layer):
        # The standalone calibration dataset executes self-attention and the FFN.
        # Cross-attention retains its trained weights for callers supplying encoder states.
        return []


class WhisperDecoderQModel(BartQModel):
    loader = StandaloneDecoderLoader(config_class="gptqmodel.models.ports.native.whisper.configuration_whisper.WhisperConfig",
                                     model_class="gptqmodel.models.ports.native.whisper.modeling_whisper.WhisperForCausalLM")
    pre_lm_head_norm_module = "model.decoder.layer_norm"
    lm_head = "proj_out"


class BigBirdPegasusQModel(BartQModel):
    loader = _loader("BigBirdPegasus")


class BlenderbotQModel(BartQModel):
    loader = _loader("Blenderbot")


class BlenderbotSmallQModel(BartQModel):
    loader = _loader("BlenderbotSmall")


class MarianQModel(BartQModel):
    loader = _loader("Marian")


class MBartQModel(BartQModel):
    loader = _loader("MBart")


class MvpQModel(BartQModel):
    loader = _loader("Mvp")


class PegasusQModel(BartQModel):
    loader = _loader("Pegasus")


class PLBartQModel(BartQModel):
    loader = _loader("PLBart")


class TrOCRQModel(BartQModel):
    loader = _loader("TrOCR")
    lm_head = "output_projection"
