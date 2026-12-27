# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the Engram checkpoint's SeedSequence/PCG64 multiplier convention."""

_MASK32 = (1 << 32) - 1
_MASK64 = (1 << 64) - 1
_MASK128 = (1 << 128) - 1


def _seed_words(seed):
    """Expand a nonnegative integer into the four PCG state/stream uint64 words."""
    entropy = []
    while seed:
        entropy.append(seed & _MASK32)
        seed >>= 32
    constant = 0x43B0D7E5

    def mix_hash(value):
        nonlocal constant
        value ^= constant
        constant = constant * 0x931E8875 & _MASK32
        value = value * constant & _MASK32
        return value ^ (value >> 16)

    def mix(a, b):
        value = (0xCA01F9DD * a - 0x4973F715 * b) & _MASK32
        return value ^ (value >> 16)

    pool = [mix_hash(entropy[i] if i < len(entropy) else 0) for i in range(4)]
    for i in range(4):
        for j in range(4):
            if i != j:
                pool[j] = mix(pool[j], mix_hash(pool[i]))
    for value in entropy[4:]:
        for j in range(4):
            pool[j] = mix(pool[j], mix_hash(value))

    words = []
    constant = 0x8B51F9DD
    for i in range(8):
        value = pool[i % 4] ^ constant
        constant = constant * 0x58F38DED & _MASK32
        value = value * constant & _MASK32
        words.append(value ^ (value >> 16))
    return [words[i] | words[i + 1] << 32 for i in range(0, 8, 2)]


def hash_multipliers(layer, bound, count):
    """Generate the same odd int64 factors as default_rng(seed).integers(bound) * 2 + 1."""
    a, b, c, d = _seed_words(10007 * layer)
    multiplier = 0x2360ED051FC65DA44385DF649FCCF645
    increment = ((c << 64 | d) * 2 + 1) & _MASK128
    state = (((increment + (a << 64 | b)) * multiplier) + increment) & _MASK128
    if bound == 1:
        return [1] * count
    bits = 32 if bound <= 1 << 32 else 64
    mask = (1 << bits) - 1
    threshold = (1 << bits) % bound
    spare = None
    factors = []
    while len(factors) < count:
        if spare is None:
            state = (state * multiplier + increment) & _MASK128
            word, rotation = ((state >> 64) ^ state) & _MASK64, state >> 122
            word = ((word >> rotation) | (word << ((-rotation) & 63))) & _MASK64
            if bits == 32:
                spare, word = word >> 32, word & mask
        else:
            word, spare = spare, None
        product = word * bound
        if (product & mask) >= threshold:
            factors.append((product >> bits) * 2 + 1)
    return factors
