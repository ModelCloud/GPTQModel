# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class MusicgenQModel(BaseQModel):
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
        "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "out_proj:1"),
        "encoder_attn_layer_norm": ("encoder_attn_layer_norm:!:nosrc",),
        "encoder_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "out_proj:1"),
        "final_layer_norm": ("final_layer_norm:!:norm",),
        "fc1": ("fc1",), "fc2": ("fc2",),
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
                   {k: v for k, v in MusicgenQModel.block_modules.items() if not k.startswith("encoder_attn")}]
