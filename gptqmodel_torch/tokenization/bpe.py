# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Byte-level BPE helpers shared by the ported tokenizers.

``bytes_to_unicode`` and ``get_pairs`` are the reversible byte/unicode table
and adjacent-symbol pairing that every GPT-2-derived tokenizer needs. They
live here so a port imports them instead of copying the pair of functions.
"""

from functools import lru_cache


@lru_cache
def bytes_to_unicode():
    """Map every byte to a printable unicode character for BPE merges.

    Whitespace and control characters are remapped so the merge step never
    sees them. The mapping is reversible: ``byte_decoder`` is its inverse.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def get_pairs(word):
    """Return the set of adjacent symbol pairs in ``word``.

    ``word`` is a tuple of symbols, each a variable-length string.
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs
