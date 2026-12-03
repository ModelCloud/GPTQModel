# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unseeded XXH3-128 for GPT-QModel cache manifests.

Algorithm and default secret: https://github.com/Cyan4973/xxHash/blob/dev/doc/xxhash_spec.md
"""

import logging
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from struct import Struct


_MASK = (1 << 64) - 1
_P1 = 0x9E3779B185EBCA87
_P2 = 0xC2B2AE3D27D4EB4F
_P3 = 0x165667B19E3779F9
_P4 = 0x85EBCA77C2B2AE63
_INITIAL = (0xC2B2AE3D, _P1, _P2, _P3, _P4, 0x85EBCA77, 0x27D4EB2F165667C5, 0x9E3779B1)
_SECRET = bytes.fromhex(
    "b8fe6c3923a44bbe7c01812cf721ad1cded46de9839097db7240a4a4b7b3671f"
    "cb79e64eccc0e578825ad07dccff7221b8084674f743248ee03590e6813a264c"
    "3c2852bb91c300cb88d0658b1b532ea371644897a20df94e3819ef46a9deacd8"
    "a8fa763fe39c343ff9dcbbc7c70b4f1d8a51e04bcdb45931c89f7ec9d9787364"
    "eac5ac8334d3ebc3c581a0fffa1363eb170ddd51b7f0da49d316552629d4689e"
    "2b16be587d47a1fc8ff8b8d17ad031ce45cb3a8f95160428afd7fbcabb4b407e"
)
_PAIR = Struct("<QQ")
_STRIPE = Struct("<8Q")
_READ_SIZE = 1 << 20  # A multiple of the 1024-byte XXH3 block.


def _avalanche(x):
    x &= _MASK
    x = ((x ^ (x >> 37)) * 0x165667919E3779F9) & _MASK
    return x ^ (x >> 32)


def _avalanche64(x):
    x = ((x ^ (x >> 33)) * _P2) & _MASK
    x = ((x ^ (x >> 29)) * _P3) & _MASK
    return x ^ (x >> 32)


def _fold(a, b):
    product = a * b
    return (product & _MASK) ^ (product >> 64)


def _key(offset, width=8):
    left = int.from_bytes(_SECRET[offset:offset + width], "little")
    right = int.from_bytes(_SECRET[offset + width:offset + 2 * width], "little")
    return left ^ right


def _short(data):
    size = len(data)
    if size == 0:
        return _avalanche64(_key(64)), _avalanche64(_key(80))
    if size < 4:
        word = bytes((data[-1], size, data[0], data[size // 2]))
        swapped = int.from_bytes(word, "big")
        rotated = ((swapped << 13) | (swapped >> 19)) & 0xffffffff
        return _avalanche64(int.from_bytes(word, "little") ^ _key(0, 4)), _avalanche64(rotated ^ _key(8, 4))
    if size <= 8:
        word = int.from_bytes(data[:4] + data[-4:], "little") ^ _key(16)
        product = word * (_P1 + 4 * size)
        high = ((product >> 64) + 2 * product) & _MASK
        low = (product & _MASK) ^ (high >> 3)
        low = ((low ^ (low >> 35)) * 0x9FB21C651E98DF25) & _MASK
        return low ^ (low >> 28), _avalanche(high)

    first = int.from_bytes(data[:8], "little")
    last = int.from_bytes(data[-8:], "little")
    product = (first ^ last ^ _key(32)) * _P1
    keyed = last ^ _key(48)
    high = ((product >> 64) + keyed + (keyed & 0xffffffff) * (0x85EBCA77 - 1)) & _MASK
    low = ((product + ((size - 1) << 54)) & _MASK) ^ int.from_bytes(high.to_bytes(8, "little"), "big")
    product = low * _P2
    return _avalanche(product), _avalanche((product >> 64) + high * _P2)


def _medium(data):
    size = len(data)
    low, high = size * _P1, 0

    def mix(left, right, key_offset):
        nonlocal low, high
        a, b = _PAIR.unpack_from(data, left)
        c, d = _PAIR.unpack_from(data, right)
        ka, kb = _PAIR.unpack_from(_SECRET, key_offset)
        kc, kd = _PAIR.unpack_from(_SECRET, key_offset + 16)
        low = ((low + _fold(a ^ ka, b ^ kb)) ^ (c + d)) & _MASK
        high = ((high + _fold(c ^ kc, d ^ kd)) ^ (a + b)) & _MASK

    if size <= 128:
        for i in reversed(range((size + 31) // 32)):
            mix(16 * i, size - 16 * (i + 1), 32 * i)
    else:
        for pos in range(0, 128, 32):
            mix(pos, pos + 16, pos)
        low, high = _avalanche(low), _avalanche(high)
        for pos in range(128, size - 31, 32):
            mix(pos, pos + 16, pos - 125)
        mix(size - 16, size - 32, 103)
    return _avalanche(low + high), -_avalanche(low * _P1 + high * _P4 + size * _P2) & _MASK


def _stripe(lanes, data, pos, key_offset):
    words = _STRIPE.unpack_from(data, pos)
    keys = _STRIPE.unpack_from(_SECRET, key_offset)
    for i, (word, key) in enumerate(zip(words, keys)):
        keyed = word ^ key
        lanes[i] = (lanes[i] + words[i ^ 1] + (keyed >> 32) * (keyed & 0xffffffff)) & _MASK


@lru_cache(maxsize=1)
def _native_blocks():
    try:
        from torch.utils.cpp_extension import load

        return load(
            name="gptqmodel_xxh3_blocks",
            sources=[str(Path(__file__).with_name("_xxh3_blocks.cpp"))],
            extra_cflags=["/O2" if os.name == "nt" else "-O3"],
            with_cuda=False,
        ).blocks
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning("Using Python XXH3-128 block hashing: %s", exc)
        return None


def _blocks(lanes, data, count):
    # Tiny payloads do not warrant starting a compiler.
    if count >= 64:
        native = _native_blocks()
        if native is not None:
            lanes[:] = native(lanes, data, count, _SECRET)
            return
    keys = _STRIPE.unpack_from(_SECRET, 128)
    for block in range(count):
        for stripe in range(16):
            _stripe(lanes, data, block * 1024 + stripe * 64, stripe * 8)
        for i, value in enumerate(lanes):
            lanes[i] = ((value ^ (value >> 47) ^ keys[i]) * 0x9E3779B1) & _MASK


def _merge(lanes, key_offset, start):
    keys = _STRIPE.unpack_from(_SECRET, key_offset)
    for i in range(0, 8, 2):
        start += _fold(lanes[i] ^ keys[i], lanes[i + 1] ^ keys[i + 1])
    return _avalanche(start)


def _finish(lanes, data, size, last_stripe):
    if size <= 16:
        low, high = _short(data)
    elif size <= 240:
        low, high = _medium(data)
    else:
        # XXH3 reserves the final stripe even when the last block is full.
        blocks = (len(data) - 1) // 1024
        _blocks(lanes, data, blocks)
        tail = blocks * 1024
        for pos in range(tail, len(data) - 64, 64):
            _stripe(lanes, data, pos, (pos - tail) // 8)
        _stripe(lanes, last_stripe, 0, 121)
        low = _merge(lanes, 11, size * _P1)
        high = _merge(lanes, 117, ~(size * _P2))
    return f"{high:016x}{low:016x}"


def xxh3_128_hexdigest(payload: bytes) -> str:
    return _finish(list(_INITIAL), payload, len(payload), payload[-64:])


def xxh3_128_file(path: Path) -> str:
    lanes = list(_INITIAL)
    consumed = 0
    previous_tail = b""
    with path.open("rb") as source:
        chunk = source.read(_READ_SIZE)
        while len(chunk) == _READ_SIZE:
            following = source.read(_READ_SIZE)
            if not following:
                break
            _blocks(lanes, chunk, len(chunk) // 1024)
            consumed += len(chunk)
            previous_tail = chunk[-64:]
            chunk = following
    # The final stripe may straddle two reads.
    last_stripe = (previous_tail + chunk[-64:])[-64:]
    return _finish(lanes, chunk, consumed + len(chunk), last_stripe)
