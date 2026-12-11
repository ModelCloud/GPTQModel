# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class MusicgenQModel(BaseQModel):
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
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.musicgen.MusicgenMelodyDecoderConfig",
        model_class="gptqmodel.models.ports.musicgen.MusicgenMelodyForCausalLM",
    )
    module_tree = ["model", "decoder", "layers", "#",
                   {k: v for k, v in MusicgenQModel.block_modules.items() if not k.startswith("cross_attn")}]
