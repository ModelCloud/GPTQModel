# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..base import BaseQModel
from ..local import DecoderCheckpointLoader, LocalModelLoader
from .moonshine import MoonshineQModel


class StandaloneDecoderLoader(DecoderCheckpointLoader):
    def validate_checkpoint(self, config):
        super().validate_checkpoint(config)
        if not config.architectures and (not getattr(config, "is_decoder", False) or config.is_encoder_decoder):
            task = self.model_class.rsplit(".", 1)[-1]
            raise ValueError(f"This quantization definition requires a standalone {task} checkpoint.")


def _loader(family):
    prefix = "gptqmodel.models.ports.seq_decoders."
    return StandaloneDecoderLoader(config_class=prefix + family + "Config", model_class=prefix + family + "ForCausalLM")


class BartQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    lazy_checkpoint_aliases = (
        (r"\.cross_attn\.", ".encoder_attn."),
        (r"\.cross_attn_layer_norm\.", ".encoder_attn_layer_norm."),
        (r"\.up\.", ".fc1."),
        (r"\.down\.", ".fc2."),
    )

    loader = StandaloneDecoderLoader(config_class="gptqmodel.models.ports.native.bart.configuration_bart.BartConfig",
                                     model_class="gptqmodel.models.ports.native.bart.modeling_bart.BartForCausalLM")
    module_tree = ["model", "decoder", "layers", "#", {
        "self_attn_layer_norm:!": (), "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm:!": (), "cross_attn:!": (),
        "final_layernorm:!": (), "up": ("up",), "down": ("down",),
    }]

    def awq_fold_declarations(self, layer):
        # The standalone calibration dataset executes self-attention and the FFN.
        # Cross-attention retains its trained weights for callers supplying encoder states.
        return []


class WhisperDecoderQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = StandaloneDecoderLoader(config_class="gptqmodel.models.ports.native.whisper.configuration_whisper.WhisperConfig",
                                     model_class="gptqmodel.models.ports.native.whisper.modeling_whisper.WhisperForCausalLM")
    pre_lm_head_norm_module = "model.decoder.layer_norm"
    lm_head = "proj_out"


class WhisperConditionalQModel(MoonshineQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = DecoderCheckpointLoader(
        config_class=WhisperDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.native.whisper.modeling_whisper.WhisperForConditionalGeneration",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        checkpoint_key_for_load=canonicalize_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(canonicalize_checkpoint_key)
    checkpoint_key_for_lazy_load = canonicalize_checkpoint_key
    calibration_device_modules = ("model.encoder", "model.decoder.token_embedding", "model.decoder.embed_positions")
    pre_lm_head_norm_module = WhisperDecoderQModel.pre_lm_head_norm_module
    lm_head = WhisperDecoderQModel.lm_head
    module_tree = [*WhisperDecoderQModel.module_tree[:-1], {
        **WhisperDecoderQModel.module_tree[-1],
        "cross_attn:!": ("q:!", "k:!", "v:!", "out:!"),
    }]


class WhisperClassifierQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class=WhisperDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.native.whisper.modeling_whisper.WhisperForAudioClassification",
        processor_class="gptqmodel.models.ports.native.whisper.feature_extraction_whisper.WhisperFeatureExtractor",
        checkpoint_key_for_load=canonicalize_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(canonicalize_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(canonicalize_checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = []
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("encoder.conv1", "encoder.conv2", "encoder.embed_positions")
    lm_head = "classifier"
    module_tree = ["encoder", "layers", "#", {
        "self_attn_layer_norm:!": (), "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "final_layernorm:!": (), "up": ("up",), "down": ("down",),
    }]

    def awq_fold_declarations(self, layer):
        return []


def whisper_definition(architectures):
    if architectures == ["WhisperForAudioClassification"]:
        return WhisperClassifierQModel
    if architectures == ["WhisperForConditionalGeneration"]:
        return WhisperConditionalQModel
    return WhisperDecoderQModel


class BigBirdPegasusQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("BigBirdPegasus")


class BlenderbotQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("Blenderbot")


class BlenderbotSmallQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("BlenderbotSmall")


class MarianQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("Marian")


class MBartQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("MBart")


class MvpQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("Mvp")


class PegasusQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("Pegasus")


class PLBartQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("PLBart")


class TrOCRQModel(BartQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = _loader("TrOCR")
    lm_head = "output_projection"
