# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Names of the separate attention and MLP halves in NVIDIA's checkpoint."""
from transformers.core_model_loading import WeightRenaming


def release_names(config):
    names = {"model.embed_tokens.weight": "backbone.embeddings.weight"}
    for i in range(config.num_hidden_layers):
        block = f"model.layers.{i}."
        attention = f"backbone.layers.{2 * i}."
        mlp = f"backbone.layers.{2 * i + 1}."
        names[block + "lambda_1"] = attention + "attn_alpha"
        names[block + "lambda_2"] = mlp + "mlp_alpha"
        for role in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
            source = "g_proj" if role == "gate_proj" else role
            for attr in ("weight", "bias"):
                names[block + f"self_attn.{role}.{attr}"] = attention + f"mixer.{source}.{attr}"
        for role in ("s_gate", "sqk"):
            names[block + "self_attn." + role] = attention + "mixer." + role
        for role in ("gate_proj", "up_proj", "down_proj"):
            for attr in ("weight", "bias"):
                names[block + f"mlp.{role}.{attr}"] = mlp + f"mixer.{role}.{attr}"
        for role in ("suv_gate", "suv_up"):
            names[block + "mlp." + role] = mlp + "mixer." + role
    return names


def weight_mapping(config):
    mapping = [WeightRenaming("^" + source.replace(".", r"\."), runtime)
            for runtime, source in release_names(config).items()]
    # Transformers-saved checkpoints can retain the publisher's outer prefix
    # while already combining each attention/MLP pair into a decoder layer.
    mapping.extend([
        WeightRenaming(r"^backbone\.layers\.", "model.layers."),
        WeightRenaming(r"\.self_attn\.g_proj\.", ".self_attn.gate_proj."),
    ])
    return mapping
