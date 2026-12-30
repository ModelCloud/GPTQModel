# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released Jet-Nemotron tensor spellings and their canonical runtime paths."""

from ..runtime import WeightRenaming


def release_names(config):
    names = {
        "model.token_embedding.weight": "model.embed_tokens.weight",
    }
    attn_proj = {
        "q": "q_proj",
        "k": "k_proj",
        "v": "v_proj",
        "out": "o_proj",
    }
    jet_proj = {
        "q": "q_proj",
        "k": "k_proj",
        "v": "v_proj",
        "gate": "g_proj",
        "a": "a_proj",
        "b": "b_proj",
        "out": "o_proj",
    }
    mlp_proj = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
    for index, layer_type in enumerate(config.layer_types):
        layer = f"model.layers.{index}."
        names[layer + "post_attn_layernorm.weight"] = layer + "post_attention_layernorm.weight"
        for projection, source in mlp_proj.items():
            names[layer + f"mlp.{projection}.weight"] = layer + f"mlp.{source}.weight"
        if layer_type == "linear_attention":
            for projection, source in jet_proj.items():
                names[layer + f"self_attn.{projection}.weight"] = layer + f"self_attn.{source}.weight"
            names[layer + "self_attn.norm.weight"] = layer + "self_attn.o_norm.weight"
            names[layer + "self_attn.dynamic_conv1d.kernel_generator.input.weight"] = (
                layer + "self_attn.dynamic_conv1d.kernel_generator.w1.weight"
            )
            names[layer + "self_attn.dynamic_conv1d.kernel_generator.output.weight"] = (
                layer + "self_attn.dynamic_conv1d.kernel_generator.w2.weight"
            )
            names[layer + "self_attn.dynamic_conv1d.kernel_generator.output.bias"] = (
                layer + "self_attn.dynamic_conv1d.kernel_generator.w2.bias"
            )
        else:
            for projection, source in attn_proj.items():
                for suffix in (".weight", ".bias"):
                    if projection == "out" and suffix == ".bias":
                        continue
                    names[layer + f"self_attn.{projection}{suffix}"] = layer + f"self_attn.{source}{suffix}"
    return names


def weight_mapping(config):
    return [
        WeightRenaming("^" + source.replace(".", r"\.") + "$", runtime)
        for runtime, source in release_names(config).items()
    ]
