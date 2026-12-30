# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    for old, new in (
        ("vision_encoder.patch_embed.", "embeddings."),
        ("vision_encoder.pos_embed", "embeddings.position_embeddings"),
        ("vision_encoder.layers.", "encoder.layers."),
        ("vision_encoder.neck.", "neck."),
        (".attn.qkv.", ".self_attn.fused_qkv."),
        (".attn.proj.", ".self_attn.out."),
        (".attn.", ".self_attn."),
        (".mlp.lin1.", ".mlp.up."),
        (".mlp.lin2.", ".mlp.down."),
        (".q_proj.", ".q."),
        (".k_proj.", ".k."),
        (".v_proj.", ".v."),
        (".out_proj.", ".out."),
    ):
        name = name.replace(old, new)
    if name.startswith("encoder.layers."):
        name = name.replace(".layer_norm1.", ".input_layernorm.").replace(".layer_norm2.", ".post_attn_layernorm.")
    return name
