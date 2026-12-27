# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the released flat mBART config for the pre-norm stacks."""

from ..speech_to_text.configuration import FairseqStackConfig


class MBartStackConfig(FairseqStackConfig):
    model_type = "mbart_stack"

    @classmethod
    def from_mbart(cls, config, *, decoder=False):
        return cls(
            hidden_size=config.hidden_size, vocab_size=config.vocab,
            intermediate_size=config.decoder_ffn_dim if decoder else config.encoder_ffn_dim,
            num_hidden_layers=config.decoder_layers if decoder else config.encoder_layers,
            num_attention_heads=config.decoder_attention_heads if decoder else config.encoder_attention_heads,
            layerdrop=config.decoder_layerdrop if decoder else config.encoder_layerdrop,
            max_position_embeddings=config.max_position_embeddings, scale_embedding=config.scale_embedding,
            activation_function=config.activation_function, dropout=config.dropout,
            activation_dropout=config.activation_dropout, attention_dropout=config.attention_dropout,
            init_std=config.init_std, pad_token_id=config.pad_token_id, use_cache=config.use_cache,
            is_causal=decoder, attn_implementation=config._attn_implementation,
        )
