# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert.checkpoint import checkpoint_key as encoder_key


def checkpoint_key(name):
    return (encoder_key(name)
            .replace("encoder.relative_attention_bias.", "encoder.relative_attn_bias.")
            .replace(".attention.attn.o.", ".attention.output.out.")
            .replace(".attention.attn.", ".attention.self.")
            .replace(".attention.LayerNorm.", ".attention.output.LayerNorm."))
