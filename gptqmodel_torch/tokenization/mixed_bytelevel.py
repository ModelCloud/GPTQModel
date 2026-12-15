# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decode ByteLevel model pieces mixed with runtime-added literal tokens.

A Python-fallback ByteLevel tokenizer reverses model pieces through the byte
alphabet as one contiguous byte stream, while runtime-added tokens are literal
spellings. Passing a literal through the byte alphabet raises ``KeyError`` on
characters outside it (such as a space), or silently turns a spelling whose
characters all map to bytes (``new-é-token``) into replacement text.

This helper owns that rule for the Python fallbacks: membership in
``added_tokens`` decides whether a piece is literal even when every character
has a byte mapping, the pending byte stream is flushed before each literal and
at the end, and literals are emitted verbatim.
"""

from __future__ import annotations

from collections.abc import Container, Iterable, Mapping


def decode_mixed_bytelevel_tokens(
    tokens: Iterable[str],
    *,
    byte_decoder: Mapping[str, int],
    added_tokens: Container[str] = (),
    errors: str = "replace",
) -> str:
    """Decode ByteLevel pieces and runtime-added literals into text."""

    parts: list[str] = []
    pending = bytearray()
    for token in tokens:
        if token in added_tokens:
            if pending:
                parts.append(pending.decode("utf-8", errors))
                pending.clear()
            parts.append(token)
        else:
            pending.extend(byte_decoder[char] for char in token)
    if pending:
        parts.append(pending.decode("utf-8", errors))
    return "".join(parts)


__all__ = ["decode_mixed_bytelevel_tokens"]
