# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bind the released WavLM gate tensors and the shared relative bias table."""

from ..wav2vec2.checkpoint import checkpoint_key as acoustic_checkpoint_key
from ..wav2vec2.checkpoint import encoder_checkpoint_key as acoustic_encoder_checkpoint_key


def checkpoint_key(name):
    if name in {"wavlm.encoder.layers.0.attention.rel_attn_embed.weight",
                "wavlm.encoder.position_embedding.relative_attention_bias.weight"}:
        return "wavlm.encoder.position_embedding.relative_attn_bias.weight"
    name = name.replace(".attention.gru_rel_pos_linear.", ".attention.relative_position_gate.projection.")
    if name.endswith(".attention.gru_rel_pos_const"):
        name = name.removesuffix("gru_rel_pos_const") + "relative_position_gate.scale"
    return acoustic_checkpoint_key(name)


def encoder_checkpoint_key(name):
    return acoustic_encoder_checkpoint_key(name, prefix="wavlm", normalize=checkpoint_key)
