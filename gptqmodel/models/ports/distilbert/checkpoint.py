# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    return (name.replace("embeddings.word_embeddings.", "embeddings.token_embedding.")
            .replace(".attention.q_lin.", ".attention.self.q.")
            .replace(".attention.k_lin.", ".attention.self.k.")
            .replace(".attention.v_lin.", ".attention.self.v.")
            .replace(".attention.out_lin.", ".attention.output.out.")
            .replace(".sa_layer_norm.", ".attention.output.LayerNorm.")
            .replace(".ffn.lin1.", ".intermediate.up.")
            .replace(".ffn.lin2.", ".output.down.")
            .replace(".output_layer_norm.", ".output.LayerNorm."))
