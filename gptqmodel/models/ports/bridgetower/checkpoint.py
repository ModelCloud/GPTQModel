# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(key):
    key = key.removeprefix("bridgetower.")
    if key.startswith("vision_model.visual."):
        return (
            key.replace(".visual.", ".")
            .replace(".transformer.resblocks.", ".layers.")
            .replace(".ln_pre.", ".input_layernorm.")
            .replace(".ln_post.", ".final_layernorm.")
            .replace(".ln_1.", ".input_layernorm.")
            .replace(".ln_2.", ".post_attn_layernorm.")
            .replace(".attn.in_proj_", ".self_attn.fused_qkv.")
            .replace(".attn.out_proj.", ".self_attn.out.")
            .replace(".mlp.c_fc.", ".mlp.up.")
            .replace(".mlp.c_proj.", ".mlp.down.")
        )
    if key.startswith("itm_score.fc."):
        return key.replace(".fc.", ".")
    return key.replace(".LayerNorm.", ".") if "_link_tower." in key else translate_encoder(key)


def translate_encoder(key):
    return (
        key.replace(".word_embeddings.", ".token_embedding.")
        .replace(".crossattention.", ".cross_attn.")
        .replace(".self.query.", ".self.q.")
        .replace(".self.key.", ".self.k.")
        .replace(".self.value.", ".self.v.")
        .replace(".intermediate.dense.", ".intermediate.up.")
        .replace(".attention.output.dense.", ".attention.output.out.")
        .replace(".cross_attn.output.dense.", ".cross_attn.output.out.")
        .replace(".output.dense.", ".output.down.")
    )
