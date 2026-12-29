# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map released SpeechT5 ASR tensor owners onto the native module tree."""


def checkpoint_key(name):
    if name == "text_decoder_postnet.lm_head.weight":
        return "lm_head.weight"
    if not name.startswith("speecht5."):
        return name
    name = "model." + name.removeprefix("speecht5.")
    name = name.replace(".wrapped_encoder.", ".").replace(".wrapped_decoder.", ".").replace(".prenet.", ".")
    name = name.replace(".embed_positions.pe_k.", ".relative_position_embedding.")
    name = name.replace(".feature_encoder.conv_layers.", ".feature_encoder.layers.")
    if name.startswith("model.encoder.layers."):
        name = name.replace(".layer_norm.", ".post_attention_layernorm.")
    name = name.replace(".layer_norm.", ".layernorm.")
    name = name.replace(".attention.", ".self_attn.").replace(".encoder_attn.", ".cross_attn.")
    name = name.replace(".self_attn_layer_norm.", ".post_attention_layernorm.")
    name = name.replace(".encoder_attn_layer_norm.", ".cross_attn_layer_norm.")
    name = name.replace(".final_layer_norm.", ".final_layernorm.")
    name = name.replace(".feed_forward.intermediate_dense.", ".mlp.up.").replace(".feed_forward.output_dense.", ".mlp.down.")
    name = name.replace(".pos_conv_embed.", ".position_embedding.")
    name = name.replace(".conv.weight_g", ".conv.parametrizations.weight.original0")
    name = name.replace(".conv.weight_v", ".conv.parametrizations.weight.original1")
    name = name.replace(".masked_spec_embed", ".mask_embedding.weight")
    aliases = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "out_proj": "out", "embed_tokens": "token_embedding"}
    return ".".join(aliases.get(part, part) for part in name.split("."))
