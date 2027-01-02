# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    return (name.replace("embeddings.tok_embeddings.", "embeddings.token_embedding.")
            .replace(".attn.Wqkv.", ".self_attn.fused_qkv.")
            .replace(".attn.Wo.", ".self_attn.out.")
            .replace(".mlp.Wi.", ".mlp.fused_gate_up.")
            .replace(".mlp.Wo.", ".mlp.down."))
