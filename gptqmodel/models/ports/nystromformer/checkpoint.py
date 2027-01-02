# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    name = name.replace(".attention.", ".attn.")
    return (name.replace("embeddings.word_embeddings.", "embeddings.token_embedding.")
            .replace(".attn.self.query.", ".attn.self.q.")
            .replace(".attn.self.key.", ".attn.self.k.")
            .replace(".attn.self.value.", ".attn.self.v.")
            .replace(".attn.output.dense.", ".attn.output.out.")
            .replace(".intermediate.dense.", ".intermediate.up.")
            .replace(".output.dense.", ".output.down."))
