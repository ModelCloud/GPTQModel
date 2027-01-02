# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    return (name.replace("embeddings.word_embeddings.", "embeddings.token_embedding.")
            .replace(".attention.self.query", ".self_attn.q")
            .replace(".attention.self.key", ".self_attn.k")
            .replace(".attention.self.value", ".self_attn.v")
            .replace(".attention.output.dense.", ".self_attn.out.")
            .replace(".attention.output.LayerNorm.", ".attn_norm.")
            .replace(".intermediate.dense.", ".intermediate.up.")
            .replace(".output.dense.", ".output.down."))
