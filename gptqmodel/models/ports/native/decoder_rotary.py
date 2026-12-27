# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Single-pattern rotary embedding used by decoder ports."""

from ..rotary import BatchedRotaryForward, RotaryEmbedding, default_rotary_frequencies


class DecoderRotaryEmbedding(RotaryEmbedding):
    pass


__all__ = ["BatchedRotaryForward", "DecoderRotaryEmbedding", "default_rotary_frequencies"]
