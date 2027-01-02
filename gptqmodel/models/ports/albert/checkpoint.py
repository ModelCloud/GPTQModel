# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    return (name.replace("embeddings.word_embeddings.", "embeddings.token_embedding.")
            .replace("encoder.albert_layer_groups.", "encoder.groups.")
            .replace(".albert_layers.", ".layers.")
            .replace(".attention.query.", ".attention.self.q.")
            .replace(".attention.key.", ".attention.self.k.")
            .replace(".attention.value.", ".attention.self.v.")
            .replace(".attention.dense.", ".attention.output.out.")
            .replace(".attention.LayerNorm.", ".attention.output.LayerNorm.")
            .replace(".ffn.", ".intermediate.up.")
            .replace(".ffn_output.", ".output.down.")
            .replace(".full_layer_layer_norm.", ".output.LayerNorm."))
