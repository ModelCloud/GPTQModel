# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class MusicgenQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    lazy_checkpoint_aliases = (
        (r"\.cross_attn\.", ".encoder_attn."),
        (r"\.cross_attn_layer_norm\.", ".encoder_attn_layer_norm."),
        (r"\.up\.", ".fc1."),
        (r"\.down\.", ".fc2."),
    )

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.musicgen.MusicgenDecoderConfig",
        model_class="gptqmodel.models.ports.musicgen.MusicgenForCausalLM",
    )
    require_load_tokenizer = False
    calibration_inputs = "tensor_kwargs"
    lm_head = "lm_heads"
    pre_lm_head_norm_module = "model.decoder.layer_norm"
    block_modules = {
        "self_attn_layer_norm": ("self_attn_layer_norm:!:norm",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm": ("cross_attn_layer_norm:!:nosrc",),
        "cross_attn": ("q:0", "k:0", "v:0", "out:1"),
        "final_layernorm": ("final_layernorm:!:norm",),
        "up": ("up",), "down": ("down",),
    }
    module_tree = ["model", "decoder", "layers", "#", block_modules]

    def awq_fold_declarations(self, layer):
        return []


class MusicgenMelodyQModel(MusicgenQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.musicgen.MusicgenMelodyDecoderConfig",
        model_class="gptqmodel.models.ports.musicgen.MusicgenMelodyForCausalLM",
    )
    module_tree = ["model", "decoder", "layers", "#",
                   {k: v for k, v in MusicgenQModel.block_modules.items() if not k.startswith("cross_attn")}]


def composite_checkpoint_key(name):
    from ..ports.musicgen.composite import checkpoint_key

    return checkpoint_key(name)


def _composite_loader(family):
    prefix = "gptqmodel.models.ports.musicgen."
    return LocalModelLoader(
        config_class=prefix + "composite." + family + "Config",
        model_class=prefix + "composite." + family + "ForConditionalGeneration",
        processor_class=prefix + "processing.MusicgenProcessor",
        checkpoint_key_for_load=composite_checkpoint_key,
    )


class MusicgenCompositeQModel(MusicgenQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = _composite_loader("Musicgen")
    checkpoint_key_for_load = staticmethod(composite_checkpoint_key)
    checkpoint_key_for_lazy_load = composite_checkpoint_key
    require_load_tokenizer = True
    require_load_processor = True
    lm_head = "decoder.lm_heads"
    pre_lm_head_norm_module = "decoder.model.decoder.layer_norm"
    calibration_device_modules = ("text_encoder", "enc_to_dec_proj", "decoder.model.decoder.token_embedding")
    module_tree = ["decoder", *MusicgenQModel.module_tree]

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "text_encoder", "enc_to_dec_proj", "audio_encoder"]

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)


class MusicgenMelodyCompositeQModel(MusicgenCompositeQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = _composite_loader("MusicgenMelody")
    calibration_device_modules = (*MusicgenCompositeQModel.calibration_device_modules, "audio_enc_to_dec_proj")
    module_tree = ["decoder", *MusicgenMelodyQModel.module_tree]

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "audio_enc_to_dec_proj"]
