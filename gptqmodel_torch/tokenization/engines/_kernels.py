# Adapted for GPT-QModel from Tokenicer 0.0.30.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared Python source for the JIT-compiled normalization and segmentation kernels."""

from __future__ import annotations

import heapq
import struct
from array import array
from functools import lru_cache
from math import isfinite

import cython


if cython.compiled:
    from cython.cimports.cpython.array import array as c_array
    from cython.cimports.cpython.long import PyLong_AsSsize_t, PyLong_CheckExact
    from cython.cimports.cpython.unicode import PyUnicode_AsUTF8AndSize
    from cython.cimports.libc.math import INFINITY
    from cython.cimports.libc.string import memchr, memcmp
else:
    c_array = array

from .sentencepiece_model_pb2 import (
    BYTE,
    CONTROL,
    NORMAL,
    UNKNOWN,
    UNUSED,
    USER_DEFINED,
    ModelProto,
    NormalizerSpec,
    TrainerSpec,
)


_MAX_RANK = 1 << 32
_SPACE = b"\xe2\x96\x81"
_SPACE_STR = "\u2581"
_UNK_PENALTY = 10.0


@cython.cfunc
@cython.inline
@cython.returns(cython.float)
@cython.locals(value=cython.double)
def _float32(value):
    # SentencePiece rounds each Viterbi update before resolving a tie.
    if cython.compiled:
        return cython.cast(cython.float, value)
    return struct.unpack("=f", struct.pack("=f", value))[0]


@cython.cfunc
@cython.inline
@cython.returns(cython.int)
@cython.locals(data=bytes, pos=cython.Py_ssize_t, end=cython.Py_ssize_t,
               first=cython.uchar, second=cython.uchar)
def _utf8_width(data, pos, end):
    """Width of a scalar, or zero for malformed or truncated UTF-8."""
    first = data[pos]
    if first < 0x80:
        return 1
    if first < 0xC2 or first > 0xF4 or end - pos < 2:
        return 0
    second = data[pos + 1]
    if not 0x80 <= second <= 0xBF:
        return 0
    if first < 0xE0:
        return 2
    if end - pos < 3 or not 0x80 <= data[pos + 2] <= 0xBF:
        return 0
    if first < 0xF0:
        if (first == 0xE0 and second < 0xA0) or (first == 0xED and second >= 0xA0):
            return 0
        return 3
    if end - pos < 4 or not 0x80 <= data[pos + 3] <= 0xBF:
        return 0
    if (first == 0xF0 and second < 0x90) or (first == 0xF4 and second >= 0x90):
        return 0
    return 4


def _utf8_decode_replace(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    out = []
    index = 0
    size = len(data)
    while index < size:
        length = _utf8_width(data, index, size)
        if length:
            out.append(data[index:index + length].decode("utf-8"))
            index += length
        else:
            out.append("\ufffd")
            index += 1
    return "".join(out)


def _unit_offset(unit: int) -> int:
    return (unit >> 10) << ((unit & (1 << 9)) >> 6)


def _unit_label(unit: int) -> int:
    return unit & ((1 << 31) | 0xFF)


def _unit_has_leaf(unit: int) -> bool:
    return ((unit >> 8) & 1) == 1


def _unit_value(unit: int) -> int:
    return unit & ((1 << 31) - 1)


class _Darts:
    """Read-only Darts-clone double-array trie (the charsmap index)."""

    def __init__(self, blob: bytes):
        self.units = array("I", struct.unpack(f"<{len(blob) // 4}I", blob))

    @cython.locals(start=cython.Py_ssize_t, end=cython.Py_ssize_t, index=cython.Py_ssize_t,
                   data=bytes, byte=cython.uchar, node_pos=cython.ulonglong, unit=cython.uint)
    def common_prefix_search(self, data: bytes, start: int, end: int):
        units = self.units
        unit = units[0]
        node_pos = _unit_offset(unit)
        index = start
        while index < end:
            byte = data[index]
            node_pos ^= byte
            unit = units[node_pos]
            if _unit_label(unit) != byte:
                return
            node_pos ^= _unit_offset(unit)
            if _unit_has_leaf(unit):
                yield _unit_value(units[node_pos]), index + 1 - start
            index += 1


@cython.cfunc
@cython.locals(data=bytes, normalized=bytes, raw=cython.p_const_uchar, mapping=cython.p_const_uchar,
               source=cython.p_const_uchar, units=cython.uint[::1], root=cython.uint,
               node=cython.uint, unit=cython.uint, byte=cython.uchar, value=cython.uint,
               pos=cython.Py_ssize_t, probe=cython.Py_ssize_t, end=cython.Py_ssize_t,
               matched=cython.Py_ssize_t, length=cython.Py_ssize_t, i=cython.Py_ssize_t,
               used=cython.Py_ssize_t, out=bytearray, previous_space=cython.bint)
def _normalize_charsmap(data, units, root, normalized):
    """Normalize prefix-style SentencePiece models with escaped and collapsed spaces."""
    raw = data
    mapping = normalized
    end = len(data)
    pos = 0
    out = bytearray(end + 3)
    out[:3] = _SPACE
    used = 3
    previous_space = True
    while pos < end:
        node = root
        probe = matched = pos
        while probe < end:
            byte = raw[probe]
            node ^= byte
            unit = units[node]
            if (unit & cython.cast(cython.uint, 0x800000ff)) != byte:
                break
            node ^= (unit >> 10) << ((unit & 0x200) >> 6)
            probe += 1
            if unit & 0x100:
                matched = probe
                value = units[node] & 0x7fffffff
        if matched > pos and value < len(normalized):
            source = mapping + value
            length = 0
            while length < len(normalized) - value and source[length]:
                length += 1
            if length == len(normalized) - value:
                length -= 1  # Match the model reader's slice up to find(NUL).
            pos = matched
        else:
            byte = raw[pos]
            length = 1 if byte < 0x80 else (2 if byte < 0xe0 else (3 if byte < 0xf0 else 4))
            length = min(length, end - pos)
            source = raw + pos
            pos += length
        i = 0
        if previous_space:
            while i < length and source[i] == 32:
                i += 1
        if i == length:
            continue
        previous_space = source[length - 1] == 32
        while i < length:
            if len(out) - used < 3:
                out.extend(bytes(max(16, len(out) // 2)))
            byte = source[i]
            if byte == 32:
                out[used] = 0xe2
                out[used + 1] = 0x96
                out[used + 2] = 0x81
                used += 3
            else:
                out[used] = byte
                used += 1
            i += 1
    while used >= 3 and out[used - 3] == 0xe2 and out[used - 2] == 0x96 and out[used - 1] == 0x81:
        used -= 3
    del out[used:]
    return bytes(out)


class _Normalizer:
    def __init__(self, spec: NormalizerSpec, trainer: TrainerSpec, user_defined: list[bytes] | None = None):
        self.spec = spec
        self.treat_whitespace_as_suffix = trainer.treat_whitespace_as_suffix
        self.simple_whitespace = not spec.precompiled_charsmap and not user_defined and not spec.remove_extra_whitespaces
        self.user_defined_by_first: dict[int, list[bytes]] = {}
        for piece in sorted(user_defined or (), key=len, reverse=True):
            self.user_defined_by_first.setdefault(piece[0], []).append(piece)
        self.trie = None
        self.normalized = b""
        self.units = array("I")
        if spec.precompiled_charsmap:
            blob = spec.precompiled_charsmap
            size = struct.unpack("<I", blob[:4])[0]
            self.trie = _Darts(blob[4:4 + size])
            self.normalized = blob[4 + size:]
            self.units = self.trie.units
        self.root = _unit_offset(self.units[0]) if self.units else 0
        self.plain_prefix = bool(self.units and not user_defined and spec.escape_whitespaces
                                 and spec.add_dummy_prefix and spec.remove_extra_whitespaces
                                 and not self.treat_whitespace_as_suffix)

    def _prefix(self, data: bytes, pos: int) -> tuple[bytes, int]:
        end = len(data)
        # User-defined symbols bypass the charsmap, exactly as the C++
        # PrefixMatcher does before NormalizePrefix falls back to the trie.
        for candidate in self.user_defined_by_first.get(data[pos], ()):
            if data.startswith(candidate, pos):
                return candidate, len(candidate)
        best_length = 0
        best_value = 0
        if self.trie is not None:
            for value, length in self.trie.common_prefix_search(data, pos, end):
                if best_length == 0 or length > best_length:
                    best_length = length
                    best_value = value
        if best_length == 0 or best_length > end - pos or best_value >= len(self.normalized):
            length = _utf8_width(data, pos, end)
            if not length:
                return b"\xef\xbf\xbd", 1
            return data[pos:pos + length], length
        nul = self.normalized.find(b"\x00", best_value)
        return self.normalized[best_value:nul], best_length

    @cython.locals(data=bytes, units=cython.uint[::1], root=cython.uint, node=cython.uint,
                   unit=cython.uint, byte=cython.uchar, pos=cython.Py_ssize_t,
                   run=cython.Py_ssize_t, end=cython.Py_ssize_t, probe=cython.Py_ssize_t,
                   value=cython.uint, consumed=cython.Py_ssize_t, match_end=cython.Py_ssize_t,
                   normalized=bytes, replacement=bytes, space=bytes, remove_extra=cython.bint,
                   is_prev_space=cython.bint, protected_symbol=cython.bint, has_symbols=cython.bint,
                   has_trie=cython.bint, out=bytearray)
    def normalize(self, text: str) -> bytes:
        data = text.encode("utf-8")
        if not data:
            return b""
        spec = self.spec
        if self.simple_whitespace:
            space = _SPACE if spec.escape_whitespaces else b" "
            if spec.escape_whitespaces:
                data = data.replace(b" ", space)
            if spec.add_dummy_prefix:
                return data + space if self.treat_whitespace_as_suffix else space + data
            return data
        units = self.units
        root = self.root
        if cython.compiled and self.plain_prefix:
            return _normalize_charsmap(data, units, root, self.normalized)
        remove_extra = spec.remove_extra_whitespaces
        pos = 0
        end = len(data)
        if remove_extra:
            while pos < end:
                replacement, consumed = self._prefix(data, pos)
                if replacement != b" ":
                    break
                pos += consumed
        if pos == end:
            return b""
        out = bytearray()
        space = _SPACE if spec.escape_whitespaces else b" "
        if not self.treat_whitespace_as_suffix and spec.add_dummy_prefix:
            out += space
        is_prev_space = remove_extra
        # Copy unchanged UTF-8 spans together. A trie path alone does not
        # require normalization: only a leaf matching this input does.
        has_trie = len(units) > 0
        normalized = self.normalized
        symbols = self.user_defined_by_first
        has_symbols = bool(symbols)
        run = pos
        while pos < end:
            byte = data[pos]
            protected_symbol = has_symbols and byte in symbols
            match_end = pos
            if has_trie and not protected_symbol:
                node = root
                probe = pos
                while probe < end:
                    node ^= data[probe]
                    unit = units[node]
                    if (unit & 0x800000ff) != data[probe]:
                        break
                    node ^= (unit >> 10) << ((unit & 0x200) >> 6)
                    probe += 1
                    if unit & 0x100:
                        value = units[node] & 0x7fffffff
                        match_end = probe
            if not protected_symbol and match_end == pos and byte != 0x20:
                # data comes from str.encode(), so this is a complete scalar.
                pos += 1 if byte < 0x80 else (2 if byte < 0xe0 else (3 if byte < 0xf0 else 4))
                continue
            if pos > run:
                out += data[run:pos]
                is_prev_space = False
            if not protected_symbol and match_end == pos:
                if not is_prev_space:
                    out += space
                is_prev_space = remove_extra
                pos += 1
                run = pos
                continue
            if protected_symbol or value >= len(normalized):
                replacement, consumed = self._prefix(data, pos)
            else:
                consumed = match_end - pos
                replacement = normalized[value:normalized.find(b"\x00", value)]
            if is_prev_space:
                while replacement.startswith(b" "):
                    replacement = replacement[1:]
            out += replacement.replace(b" ", space)
            if replacement:
                is_prev_space = replacement.endswith(b" ")
            pos += consumed
            run = pos
            if not remove_extra:
                is_prev_space = False
        if run < end:
            out += data[run:end]
        if remove_extra:
            while out.endswith(space):
                del out[-len(space):]
        if self.treat_whitespace_as_suffix and spec.add_dummy_prefix:
            out += space
        return bytes(out)


class _Vocab:
    def __init__(self, proto: ModelProto):
        self.proto = proto
        self.pieces = proto.pieces
        self.piece_to_id: dict[str, int] = {}
        self.piece_bytes_to_id: dict[bytes, int] = {}
        self.scores: list[float] = []
        self.types: list[int] = []
        self.unk_id = -1
        byte_fallback = proto.trainer_spec.byte_fallback
        for index, piece in enumerate(self.pieces):
            self.scores.append(piece.score)
            self.types.append(piece.type)
            self.piece_to_id[piece.piece] = index
            # The C++ loader treats a NUL piece as UNUSED when byte fallback is
            # on; it must not shadow the <0x00> byte piece during segmentation.
            if not (piece.piece == "\x00" and byte_fallback):
                self.piece_bytes_to_id[piece.piece.encode()] = index
            if piece.type == UNKNOWN:
                self.unk_id = index
        if self.unk_id < 0:
            self.unk_id = proto.trainer_spec.unk_id
        self.byte_pieces = [f"<0x{value:02X}>" for value in range(256)]
        self.byte_ids = [self.piece_to_id.get(piece, -1) for piece in self.byte_pieces]
        if byte_fallback and any(i < 0 or self.types[i] != BYTE for i in self.byte_ids):
            raise RuntimeError("incomplete SentencePiece byte fallback vocabulary")
        self.min_score = min((piece.score for piece in self.pieces if piece.type == NORMAL), default=0.0)
        self.decoded = [piece.piece.replace(_SPACE_STR, " ") for piece in self.pieces]

        self.strip_bos = proto.normalizer_spec.add_dummy_prefix or proto.normalizer_spec.remove_extra_whitespaces
        self.unk_surface = proto.trainer_spec.unk_surface
        self.byte_fallback = byte_fallback
        self.byte_values = {i: value for value, i in enumerate(self.byte_ids) if i >= 0}

    @cython.locals(result=list, output=list, byte_ids=list, previous_unknown=cython.bint)
    def encode_ids(self, result):
        unk_id = self.unk_id
        output = []
        byte_ids = self.byte_ids
        byte_fallback = self.byte_fallback
        previous_unknown = False
        for piece, piece_id in result:
            if piece_id != unk_id:
                output.append(piece_id)
            elif byte_fallback:
                for byte in piece:
                    output.append(byte_ids[byte])
            elif not previous_unknown:
                output.append(unk_id)
            previous_unknown = piece_id == unk_id
        return output

    @cython.locals(index=cython.Py_ssize_t, end=cython.Py_ssize_t, size=cython.Py_ssize_t,
                   slot=cython.Py_ssize_t, vocab_size=cython.Py_ssize_t, out=list,
                   ids=list, types=list, decoded=list, is_bos_ws=cython.bint)
    def decode_ids(self, ids, surfaces, denormalizer):
        out = []
        index = 0
        size = len(ids)
        is_bos_ws = True
        types = self.types
        vocab_size = len(types)
        decoded = self.decoded
        pieces = self.pieces
        strip_bos = self.strip_bos
        while index < size:
            piece_id = ids[index]
            if cython.compiled and not is_bos_ws and PyLong_CheckExact(piece_id):
                # The common case only reads an ordinary piece's cached text.
                # Keep the generic path for non-integer inputs and special pieces.
                try:
                    slot = PyLong_AsSsize_t(piece_id)
                except OverflowError:
                    raise RuntimeError(f"Invalid id: {piece_id}") from None
                if 0 <= slot < vocab_size and types[slot] == NORMAL:
                    out.append(decoded[slot])
                    index += 1
                    continue
            if piece_id < 0 or piece_id >= vocab_size:
                raise RuntimeError(f"Invalid id: {piece_id}")
            piece_type = types[piece_id]
            if piece_type == NORMAL and not is_bos_ws:
                out.append(decoded[piece_id])
                index += 1
                continue
            if piece_type == BYTE:
                end = index
                byte_buffer = bytearray()
                while end < size and 0 <= ids[end] < len(types) and types[ids[end]] == BYTE:
                    value = self.byte_values.get(ids[end])
                    if value is None:
                        value = int(pieces[ids[end]].piece[3:5], 16)
                    byte_buffer.append(value)
                    end += 1
                out.append(_utf8_decode_replace(bytes(byte_buffer)))
                is_bos_ws = False
                index = end
                continue
            if piece_type == CONTROL:
                index += 1
                continue
            if piece_type == UNKNOWN:
                if surfaces is not None and surfaces[index] != pieces[piece_id].piece:
                    out.append(surfaces[index])
                elif piece_id == self.unk_id:
                    out.append(self.unk_surface)
                else:
                    out.append(pieces[piece_id].piece)
                is_bos_ws = False
                index += 1
                continue
            surface = decoded[piece_id]
            if is_bos_ws and strip_bos and pieces[piece_id].piece.startswith(_SPACE_STR):
                surface = surface[1:]
            out.append(surface)
            is_bos_ws = False
            index += 1
        text = "".join(out)
        if denormalizer is not None:
            text = denormalizer.normalize(text).decode("utf-8", "replace")
        return text


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
@cython.returns(cython.uint)
@cython.locals(key=cython.p_const_uchar, length=cython.Py_ssize_t, i=cython.Py_ssize_t,
               value=cython.uint)
def _span_hash(key, length):
    value = 2166136261
    for i in range(length):
        value = (value ^ key[i]) * 16777619
    return value


@cython.cclass
class _BPEIndex:
    """Open-addressed vocabulary index. Probe directly with a span of input bytes."""

    slots = cython.declare(cython.int[::1])
    offsets = cython.declare(cython.longlong[::1])
    scores = cython.declare(cython.double[::1])
    keys = cython.declare(bytes)
    storage = cython.declare(cython.p_const_uchar)
    mask = cython.declare(cython.Py_ssize_t)

    @cython.locals(raw=cython.p_const_uchar, slot=cython.Py_ssize_t)
    def __cinit__(self, pieces, count, scores=None):
        capacity = 1
        while capacity < 2 * len(pieces):
            capacity *= 2
        self.mask = capacity - 1
        self.slots = array("i", [-1]) * capacity
        # IDs can have gaps, and duplicate surfaces resolve through the
        # loader's canonical byte-to-ID mapping.
        by_id = [b""] * count
        for key, piece_id in pieces.items():
            by_id[piece_id] = key
            raw = key
            slot = _span_hash(raw, len(key)) & self.mask
            while self.slots[slot] >= 0:
                slot = (slot + 1) & self.mask
            self.slots[slot] = piece_id
        ends = array("q", [0])
        for key in by_id:
            ends.append(ends[-1] + len(key))
        self.offsets = ends
        self.keys = b"".join(by_id)
        self.storage = self.keys
        if scores is not None:
            self.scores = array("d", scores)

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.returns(cython.int)
    @cython.locals(key=cython.p_const_uchar, length=cython.Py_ssize_t,
                   slot=cython.Py_ssize_t, piece_id=cython.int, start=cython.Py_ssize_t,
                   storage=cython.p_const_uchar)
    def lookup(self, key, length):
        slot = _span_hash(key, length) & self.mask
        storage = self.storage
        while True:
            piece_id = self.slots[slot]
            if piece_id < 0:
                return -1
            start = self.offsets[piece_id]
            if self.offsets[piece_id + 1] - start == length and memcmp(storage + start, key, length) == 0:
                return piece_id
            slot = (slot + 1) & self.mask

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.returns(cython.double)
    @cython.locals(raw=cython.p_const_uchar, start=cython.int, end=cython.int, piece_id=cython.int)
    def priority(self, raw, start, end):
        piece_id = self.lookup(raw + start, end - start)
        return self.scores[piece_id] if piece_id >= 0 else INFINITY


@cython.cfunc
@cython.inline
@cython.returns(cython.Py_ssize_t)
@cython.locals(data=bytes, start=cython.Py_ssize_t, size=cython.Py_ssize_t,
               raw=cython.p_const_uchar, hit=cython.p_const_uchar)
def _find_metaspace(data, start):
    if not cython.compiled:
        return data.find(_SPACE, start)
    size = len(data)
    raw = data
    while size - start >= 3:
        hit = cython.cast(cython.p_const_uchar, memchr(raw + start, 0xe2, size - start - 2))
        if hit == cython.NULL:
            break
        if hit[1] == 0x96 and hit[2] == 0x81:
            return hit - raw
        start = hit - raw + 1
    return -1


class _BPEEncoder:
    def __init__(self, vocab: _Vocab):
        self.vocab = vocab
        self.piece_to_id = vocab.piece_bytes_to_id
        self.unk_id = vocab.unk_id
        if cython.compiled:
            scores = (-score if i != vocab.unk_id and vocab.types[i] in (NORMAL, USER_DEFINED, UNUSED)
                      else float("inf") for i, score in enumerate(vocab.scores))
            self._index = _BPEIndex(self.piece_to_id, len(vocab.types), scores)
        else:
            self.merge_priorities = {
                piece: -vocab.scores[i] for piece, i in self.piece_to_id.items()
                if i != vocab.unk_id and vocab.types[i] in (NORMAL, USER_DEFINED, UNUSED)
            }
        self.types = vocab.types
        self.user_defined = sorted(
            (piece.piece.encode() for piece in vocab.pieces if piece.type == USER_DEFINED),
            key=len,
            reverse=True,
        )
        self._user_defined_by_first: dict[int, list[bytes]] = {}
        for piece in self.user_defined:
            self._user_defined_by_first.setdefault(piece[0], []).append(piece)
        # A merge cannot cross a metaspace when no vocabulary entry spans
        # that boundary. UNUSED resegmentation can depend on merge history.
        self._segment_chunk = None
        crosses_space = any(
            _SPACE_STR in piece.piece.lstrip(_SPACE_STR)
            for piece in vocab.pieces if piece.type in (NORMAL, USER_DEFINED)
        )
        self._has_unused = UNUSED in vocab.types
        self._short_merge = not self.user_defined and not self._has_unused and all(
            isfinite(score) for score in vocab.scores
        )
        if not crosses_space and not self._has_unused:
            self._segment_chunk = lru_cache(maxsize=8192)(self._segment_output)

    @cython.locals(data=bytes, pos=cython.Py_ssize_t, end=cython.Py_ssize_t,
                   length=cython.Py_ssize_t, symbols=list, frozen=list)
    def _split(self, data: bytes) -> tuple[list[bytes], list[bool]]:
        symbols = []
        frozen = []
        pos = 0
        end = len(data)
        while pos < end:
            match = None
            is_frozen = False
            for candidate in self._user_defined_by_first.get(data[pos], ()):
                if data.startswith(candidate, pos):
                    match = candidate
                    is_frozen = True
                    break
            if match is None:
                length = _utf8_width(data, pos, end) or 1
                match = data[pos:pos + length]
            symbols.append(match)
            frozen.append(is_frozen)
            pos += len(match)
        return symbols, frozen

    def _segment_output(self, data, ids_only):
        if cython.compiled and ids_only and len(data) <= 512 and self._short_merge:
            return self._segment_short(data, ids_only=True)
        result = self._segment(data)
        return self.vocab.encode_ids(result) if ids_only else result

    def encode_ids(self, data):
        if self.vocab.byte_fallback and self._segment_chunk is not None:
            # Fallback byte IDs compose across the same safe word boundaries.
            return self.encode(data, ids_only=True)
        return self.vocab.encode_ids(self.encode(data))

    @cython.locals(data=bytes, start=cython.Py_ssize_t, pos=cython.Py_ssize_t, output=list, chunk=bytes, size=cython.Py_ssize_t)
    def encode(self, data: bytes, ids_only=False) -> list:
        cached = self._segment_chunk
        if cached is None:
            return self._segment(data)
        output = []
        size = len(data)
        start = 0
        pos = _find_metaspace(data, 0)
        while pos >= 0:
            if pos > start:
                chunk = data[start:pos]
                output.extend(cached(chunk, ids_only) if len(chunk) <= 128 else self._segment_output(chunk, ids_only))
            start = pos
            # Llama can merge consecutive metaspace characters into one piece.
            pos += 3
            while pos + 2 < size and data[pos] == 0xe2 and data[pos + 1] == 0x96 and data[pos + 2] == 0x81:
                pos += 3
            pos = _find_metaspace(data, pos)
        chunk = data[start:]
        if chunk:
            output.extend(cached(chunk, ids_only) if len(chunk) <= 128 else self._segment_output(chunk, ids_only))
        return output

    @cython.locals(data=bytes,
                   i=cython.int, pos=cython.int, count=cython.int, best=cython.int,
                   neighbor=cython.int, size=cython.int, lowest=cython.double,
                   missing=cython.double, index=_BPEIndex, raw=cython.p_const_uchar,
                   piece_id=cython.int, unk_id=cython.int, ids_only=cython.bint, byte_ids=list)
    def _segment_short(self, data, ids_only=False):
        offsets = cython.declare(cython.int[513])
        priority = cython.declare(cython.double[512])
        # The caller bounds the byte length. Store scalar boundaries on the
        # stack and update only the two priorities adjacent to a merge.
        if not cython.compiled or len(data) > 512:
            return self._segment(data)
        size = len(data)
        pos = count = 0
        while pos < size:
            offsets[count] = pos
            pos += _utf8_width(data, pos, size) or 1
            count += 1
        offsets[count] = size
        index = self._index
        raw = data
        unk_id = self.unk_id
        missing = INFINITY
        for i in range(count - 1):
            priority[i] = index.priority(raw, offsets[i], offsets[i + 2])
        while count > 1:
            lowest = missing
            best = -1
            for i in range(count - 1):
                if priority[i] < lowest:
                    best = i
                    lowest = priority[i]
            if best < 0:
                break
            for i in range(best + 1, count):
                offsets[i] = offsets[i + 1]
            for i in range(best + 1, count - 2):
                priority[i] = priority[i + 1]
            count -= 1
            for neighbor in range(max(0, best - 1), min(count - 1, best + 1)):
                priority[neighbor] = index.priority(raw, offsets[neighbor], offsets[neighbor + 2])
        output = []
        byte_ids = self.vocab.byte_ids
        for i in range(count):
            piece_id = index.lookup(raw + offsets[i], offsets[i + 1] - offsets[i])
            if ids_only:
                if piece_id >= 0 and piece_id != unk_id:
                    output.append(piece_id)
                else:
                    for pos in range(offsets[i], offsets[i + 1]):
                        output.append(byte_ids[raw[pos]])
            else:
                output.append((data[offsets[i]:offsets[i + 1]], piece_id if piece_id >= 0 else unk_id))
        return output

    def _segment(self, data: bytes) -> list[tuple[bytes, int]]:
        if not data:
            return []
        if cython.compiled and len(data) <= 512 and self._short_merge:
            return self._segment_short(data)
        symbols, frozen = self._split(data)
        count = len(symbols)
        prev = list(range(-1, count - 1))
        nxt = list(range(1, count + 1))
        nxt[-1] = -1
        alive = [True] * count
        piece_to_id = self.piece_to_id
        if not cython.compiled:
            priorities = self.merge_priorities
        types = self.types
        unk_id = self.unk_id
        heap: list[tuple[float, int, int, int]] = []
        rev_merge: dict[bytes, tuple[bytes, bytes]] = {}

        @cython.locals(index=_BPEIndex, merged=bytes, token_id=cython.int)
        def add(left: int, right: int) -> None:
            if left < 0 or right < 0 or not alive[left] or not alive[right] or frozen[left] or frozen[right]:
                return
            merged = symbols[left] + symbols[right]
            if cython.compiled:
                index = self._index
                token_id = index.lookup(merged, len(merged))
                if token_id < 0 or token_id == unk_id or types[token_id] not in (NORMAL, USER_DEFINED, UNUSED):
                    return
                priority = index.scores[token_id]
            else:
                priority = priorities.get(merged)
            if priority is not None:
                heapq.heappush(heap, (priority, left, right, len(merged)))

        for index in range(count - 1):
            add(index, index + 1)

        while heap:
            _, left, right, size = heapq.heappop(heap)
            if not alive[left] or not alive[right] or frozen[left] or frozen[right]:
                continue
            if len(symbols[left]) + len(symbols[right]) != size or nxt[left] != right:
                continue
            merged = symbols[left] + symbols[right]
            if self._has_unused and types[piece_to_id[merged]] == UNUSED:
                rev_merge[merged] = (symbols[left], symbols[right])
            symbols[left] = merged
            alive[right] = False
            nxt[left] = nxt[right]
            if nxt[left] >= 0:
                prev[nxt[left]] = left
            add(prev[left], left)
            add(left, nxt[left])

        output: list[tuple[bytes, int]] = []

        if not rev_merge:
            index = 0
            while index >= 0:
                piece = symbols[index]
                piece_id = piece_to_id.get(piece, unk_id)
                output.append((piece, unk_id if self._has_unused and types[piece_id] == UNUSED else piece_id))
                index = nxt[index]
            return output

        def resegment(piece: bytes, depth: int = 0) -> None:
            piece_id = piece_to_id.get(piece)
            if depth > 100 or piece_id is None or piece_id == unk_id:
                output.append((piece, unk_id))
                return
            if types[piece_id] != UNUSED:
                output.append((piece, piece_id))
                return
            parts = rev_merge.get(piece)
            if parts is None:
                output.append((piece, unk_id))
                return
            resegment(parts[0], depth + 1)
            resegment(parts[1], depth + 1)

        index = 0
        while index >= 0:
            if alive[index]:
                resegment(symbols[index])
            index = nxt[index]
        return output


@cython.cclass
class _UnigramTrie:
    """Acquire the read-only model buffers once for every encode call to share."""

    scores = cython.declare(cython.float[::1])
    first = cython.declare(cython.int[::1])
    labels = cython.declare(bytes)
    terminals = cython.declare(cython.int[::1])
    roots = cython.declare(cython.int[::1])
    jumps = cython.declare(cython.int[::1])
    jump_base = cython.declare(cython.int[::1])

    def __cinit__(self, scores, first, labels, terminals, roots):
        self.scores = array("f", scores)
        self.first = first
        self.labels = bytes(labels)
        self.terminals = terminals
        self.roots = roots
        bases = array("i", [-1]) * len(terminals)
        jumps = array("i", [-1])
        for node in range(1, len(terminals)):
            if first[node + 1] - first[node] >= 12:
                bases[node] = len(jumps)
                jumps.extend(array("i", [-1]) * 256)
                for child in range(first[node], first[node + 1]):
                    jumps[bases[node] + labels[child]] = child
        self.jump_base = bases
        self.jumps = jumps


class _UnigramEncoder:
    def __init__(self, vocab: _Vocab):
        self.vocab = vocab
        self.unk_id = vocab.unk_id
        self.unk_score = _float32(vocab.min_score - _UNK_PENALTY)
        self.trie: dict[int, dict] = {}
        for index, piece in enumerate(vocab.pieces):
            if piece.type not in (NORMAL, USER_DEFINED, UNUSED):
                continue
            node = self.trie
            for byte in piece.piece.encode():
                node = node.setdefault(byte, {})
            node[None] = index
        self.scores = [
            _float32(0.1 * (len(piece.piece.encode()) - 1)) if piece.type == USER_DEFINED else piece.score
            for piece in vocab.pieces
        ]
        self.types = vocab.types

        if cython.compiled:
            # Breadth-first layout makes every node's children contiguous.
            # Viterbi can then traverse integer arrays without Python dicts.
            nodes = [self.trie]
            labels = bytearray([0])
            first = array("i")
            terminals = array("i")
            for node in nodes:
                first.append(len(nodes))
                piece_id = node.get(None, -1)
                terminals.append(piece_id if piece_id >= 0 and self.types[piece_id] != UNUSED else -1)
                for label in sorted(key for key in node if key is not None):
                    labels.append(label)
                    nodes.append(node[label])
            first.append(len(nodes))
            root_ids = {label: index for index, label in enumerate(labels[1:first[1]], 1)}
            roots = array("i", (root_ids.get(k, -1) for k in range(256)))
            self._index = _UnigramTrie(self.scores, first, labels, terminals, roots)
            self.trie = None

    def encode_ids(self, data):
        if self.vocab.byte_fallback:
            return self.vocab.encode_ids(self.encode(data))
        return self.encode(data, ids_only=True)

    @cython.locals(data=bytes, starts_at=cython.Py_ssize_t, key_pos=cython.Py_ssize_t,
                   char_length=cython.Py_ssize_t, size=cython.Py_ssize_t, candidate=cython.float,
                   score_here=cython.float, frontier=cython.Py_ssize_t,
                   jumps=cython.p_int, jump_base=cython.p_int, base=cython.int,
                   index=_UnigramTrie, first=cython.p_int, terminals=cython.p_int, roots=cython.p_int,
                   labels=bytes, target=cython.uchar, lo=cython.int,
                   stop=cython.int, node_id=cython.int, piece_id=cython.int,
                   scores=cython.p_float, best_start=cython.p_longlong, best_id=cython.p_int,
                   best_score=cython.p_float, pos=cython.Py_ssize_t, length=cython.Py_ssize_t,
                   score_owner=c_array, start_owner=c_array, id_owner=c_array, unk_score=cython.float,
                   end=cython.Py_ssize_t, start=cython.Py_ssize_t, ends_at=cython.Py_ssize_t,
                   has_single_node=cython.bint, ids_only=cython.bint, unk_id=cython.int, previous_unk=cython.bint)
    def encode(self, data: bytes, ids_only=False) -> list:
        score_stack = cython.declare(cython.float[257])
        start_stack = cython.declare(cython.longlong[257])
        id_stack = cython.declare(cython.int[257])
        if not data:
            return []
        size = len(data)
        if cython.compiled:
            if size <= 256:
                best_score = score_stack
                best_start = start_stack
                best_id = id_stack
                for pos in range(size + 1):
                    best_start[pos] = -1
                best_score[0] = 0
            else:
                score_owner = array("f", [0]) * (size + 1)
                start_owner = array("q", [-1]) * (size + 1)
                id_owner = array("i", [-1]) * (size + 1)
                best_score = score_owner.data.as_floats
                best_start = start_owner.data.as_longlongs
                best_id = id_owner.data.as_ints
            index = self._index
            scores = cython.address(index.scores[0])
            jumps = cython.address(index.jumps[0])
            jump_base = cython.address(index.jump_base[0])
            first = cython.address(index.first[0])
            labels = index.labels
            terminals = cython.address(index.terminals[0])
            roots = cython.address(index.roots[0])
        else:
            best_score = [0.0] * (size + 1)
            best_start = [-1] * (size + 1)
            best_id = [-1] * (size + 1)
            scores = self.scores
        trie = self.trie
        types = self.types
        starts_at = 0
        frontier = 0
        unk_score = self.unk_score
        unk_id = self.unk_id
        while starts_at < size:
            score_here = best_score[starts_at]
            if abs(score_here) > 100000.0:
                for pos in range(starts_at, frontier + 1):
                    if best_start[pos] >= 0:
                        best_score[pos] = _float32(best_score[pos] - score_here)
                score_here = 0.0
            char_length = _utf8_width(data, starts_at, size) or 1
            node = trie
            key_pos = starts_at
            has_single_node = False
            while key_pos < size:
                if cython.compiled:
                    target = data[key_pos]
                    if key_pos == starts_at:
                        node_id = roots[target]
                        if node_id < 0:
                            break
                    else:
                        base = jump_base[node_id]
                        if base >= 0:
                            node_id = jumps[base + target]
                            if node_id < 0:
                                break
                        else:
                            lo = first[node_id]
                            stop = first[node_id + 1]
                            while lo < stop and labels[lo] < target:
                                lo += 1
                            if lo == stop or labels[lo] != target:
                                break
                            node_id = lo
                    piece_id = terminals[node_id]
                else:
                    node = node.get(data[key_pos])
                    if node is None:
                        break
                    piece_id = node.get(None, -1)
                key_pos += 1
                if piece_id >= 0:
                    if not cython.compiled and types[piece_id] == UNUSED:
                        continue
                    length = key_pos - starts_at
                    frontier = max(frontier, key_pos)
                    candidate = _float32(scores[piece_id] + score_here)
                    if best_start[key_pos] == -1 or candidate > best_score[key_pos]:
                        best_score[key_pos] = candidate
                        best_start[key_pos] = starts_at
                        best_id[key_pos] = piece_id
                    if length == char_length:
                        has_single_node = True
            if not has_single_node:
                end = starts_at + char_length
                frontier = max(frontier, end)
                candidate = _float32(unk_score + score_here)
                if best_start[end] == -1 or candidate > best_score[end]:
                    best_score[end] = candidate
                    best_start[end] = starts_at
                    best_id[end] = unk_id
            starts_at += char_length
        output = []
        ends_at = size
        if ids_only:
            unk_id = self.unk_id
            previous_unk = False
            while ends_at > 0:
                piece_id = best_id[ends_at]
                if piece_id != unk_id or not previous_unk:
                    output.append(piece_id)
                previous_unk = piece_id == unk_id
                ends_at = best_start[ends_at]
            output.reverse()
            return output
        while ends_at > 0:
            start = best_start[ends_at]
            output.append((data[start:ends_at], best_id[ends_at]))
            ends_at = start
        output.reverse()
        return output


@cython.cclass
class _BytePairs:
    index = cython.declare(_BPEIndex)
    ranks = cython.declare(cython.uint[::1])

    singles = cython.declare(cython.int[256])
    triples = cython.declare(cython.int[::1])
    rows = cython.declare(cython.int[::1])

    @cython.locals(prefix=cython.int, row=cython.int, i=cython.int)
    def __cinit__(self, ranks):
        if max(ranks.values()) < len(ranks):
            self.index = _BPEIndex(ranks, len(ranks))
        self.ranks = array("I", [0xffffffff]) * 65536
        if self.index is not None:
            # Allocate a third-byte row only for prefixes present in the vocabulary.
            self.rows = array("i", [-1]) * 65536
            triples = array("i")
            empty_row = array("i", [-1]) * 256
            for i in range(256):
                self.singles[i] = ranks.get(bytes((i,)), -1)
        for token, rank in ranks.items():
            if len(token) == 2:
                self.ranks[token[0] * 256 + token[1]] = rank
            elif len(token) == 3 and self.index is not None:
                prefix = token[0] * 256 + token[1]
                row = self.rows[prefix]
                if row < 0:
                    row = len(triples)
                    self.rows[prefix] = row
                    triples.extend(empty_row)
                triples[row + token[2]] = rank
        if self.index is not None:
            self.triples = triples

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.returns(cython.int)
    @cython.locals(raw=cython.p_const_uchar, size=cython.Py_ssize_t, row=cython.int)
    def lookup(self, raw, size):
        if size == 1:
            return self.singles[raw[0]]
        if size == 2:
            return cython.cast(cython.int, self.ranks[raw[0] * 256 + raw[1]])
        if size == 3:
            row = self.rows[raw[0] * 256 + raw[1]]
            return self.triples[row + raw[2]] if row >= 0 else -1
        return self.index.lookup(raw, size)

    def __call__(self, piece, ranks):
        return byte_pair_encode(piece, ranks, pairs=self)


def bind_byte_pair_encoder(ranks):
    # A two-byte lookup table is worthwhile for full byte-level vocabularies.
    if cython.compiled and len(ranks) >= 65536 and min(ranks.values()) >= 0 and max(ranks.values()) < 0xffffffff:
        return _BytePairs(ranks)
    return byte_pair_encode


@cython.locals(piece=bytes, ranks=dict, size=cython.int, count=cython.int,
               offsets=cython.int[257], priorities=cython.longlong[257],
               i=cython.int, best=cython.int, neighbor=cython.int,
               priority=cython.longlong, lowest=cython.longlong, missing=cython.longlong, pairs=_BytePairs, raw=cython.p_const_uchar, start=cython.int, rank=cython.int)
def _byte_pair_merge_small(piece: bytes, ranks: dict[bytes, int], pairs=None) -> list[int]:
    """Merge pieces up to 256 bytes using compact boundary and rank arrays."""
    if not piece:
        return []
    if len(piece) > 256:
        return _byte_pair_merge_large(piece, ranks)
    size = len(piece)
    missing = _MAX_RANK
    if not cython.compiled:
        offsets = [0] * (size + 1)
        priorities = [missing] * size
    for i in range(size + 1):
        offsets[i] = i
    if cython.compiled and pairs is not None:
        raw = piece
        for i in range(size - 1):
            priorities[i] = pairs.ranks[raw[i] * 256 + raw[i + 1]]
        missing = 0xffffffff
    else:
        for i in range(size - 1):
            priorities[i] = ranks.get(piece[i:i + 2], missing)
    priorities[size - 1] = missing

    count = size
    while count > 1:
        lowest = missing
        best = -1
        for i in range(count - 1):
            priority = priorities[i]
            if priority < lowest:
                lowest = priority
                best = i
        if best < 0:
            break
        # Only the pairs immediately beside the removed boundary change.
        for neighbor in range(max(0, best - 1), best + 1):
            if cython.compiled and pairs is not None and pairs.index is not None and neighbor + 3 <= count:
                start = offsets[neighbor]
                rank = pairs.lookup(raw + start, offsets[neighbor + 3] - start)
                priorities[neighbor] = rank if rank >= 0 else missing
            elif neighbor + 3 <= count:
                priorities[neighbor] = ranks.get(piece[offsets[neighbor]:offsets[neighbor + 3]], missing)
            else:
                priorities[neighbor] = missing
        for i in range(best + 1, count - 1):
            priorities[i] = priorities[i + 1]
        for i in range(best + 1, count):
            offsets[i] = offsets[i + 1]
        count -= 1
    if cython.compiled and pairs is not None and pairs.index is not None:
        output = []
        for i in range(count):
            rank = pairs.lookup(raw + offsets[i], offsets[i + 1] - offsets[i])
            if rank < 0:
                raise KeyError(piece[offsets[i]:offsets[i + 1]])
            output.append(rank)
        return output
    return [ranks[piece[offsets[i]:offsets[i + 1]]] for i in range(count)]


# The loader binds this to the Python implementation in the compiled module.
_python_byte_pair_merge_small = _byte_pair_merge_small


def _byte_pair_merge_large(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    """Heap-based merge for long runs (e.g. whitespace or truncated UTF-8)."""

    size = len(piece)
    starts = list(range(size))
    ends = list(range(1, size + 1))
    prev = list(range(-1, size - 1))
    nxt = list(range(1, size + 1))
    nxt[-1] = -1
    alive = [True] * size
    heap: list[tuple[int, int, int, int]] = []

    def add(left: int, right: int) -> None:
        if left < 0 or right < 0 or not alive[left] or not alive[right] or nxt[left] != right:
            return
        rank = ranks.get(piece[starts[left]:ends[right]])
        if rank is not None:
            heapq.heappush(heap, (rank, left, right, ends[right]))

    for index in range(size - 1):
        add(index, index + 1)

    while heap:
        rank, left, right, end = heapq.heappop(heap)
        if not alive[left] or not alive[right] or nxt[left] != right or ends[right] != end:
            continue
        merged = piece[starts[left]:end]
        if ranks.get(merged) != rank:
            continue
        ends[left] = end
        alive[right] = False
        nxt[left] = nxt[right]
        if nxt[left] >= 0:
            prev[nxt[left]] = left
        add(prev[left], left)
        add(left, nxt[left])

    output = []
    index = 0
    while index >= 0:
        if alive[index]:
            output.append(ranks[piece[starts[index]:ends[index]]])
        index = nxt[index]
    return output


def byte_pair_encode(piece: bytes, ranks: dict[bytes, int], *, pairs=None) -> list[int]:
    if not piece:
        return []
    if len(piece) == 1:
        return [ranks[piece]]
    if piece in ranks:
        return [ranks[piece]]
    if len(piece) < 100 or (pairs is not None and len(piece) <= 256):
        try:
            return _byte_pair_merge_small(piece, ranks, pairs)
        except OverflowError:
            # Python callers can supply ranks wider than native tiktoken's u32.
            return _python_byte_pair_merge_small(piece, ranks)
    return _byte_pair_merge_large(piece, ranks)


@cython.locals(cache=dict, output=list, ranks=dict, match=str, pairs=_BytePairs,
               raw=cython.p_const_uchar, size=cython.Py_ssize_t, token_id=cython.int)
def append_matches(matches, output, cache, ranks, merge, lock, limit):
    size = 0
    pairs = merge if cython.compiled and isinstance(merge, _BytePairs) else None
    for match in matches:
        if match:
            ids = cache.get(match)
            if ids is None:
                if cython.compiled and pairs is not None and pairs.index is not None:
                    raw = cython.cast(cython.p_const_uchar, PyUnicode_AsUTF8AndSize(match, cython.address(size)))
                    token_id = pairs.lookup(raw, size)
                    if token_id >= 0:
                        ids = (token_id,)
                    else:
                        ids = tuple(_byte_pair_merge_small(match.encode("utf-8"), ranks, pairs))
                else:
                    piece = match.encode("utf-8")
                    rank = ranks.get(piece)
                    ids = (rank,) if rank is not None else tuple(merge(piece, ranks))
                if cython.compiled:
                    with cython.critical_section(cache):
                        if len(cache) >= limit:
                            cache.clear()
                        cache[match] = ids
                else:
                    with lock:
                        if len(cache) >= limit:
                            cache.clear()
                        cache[match] = ids
            output.extend(ids)


@cython.locals(decoder=dict)
def decode_token_bytes(tokens, decoder):
    if cython.compiled:
        return b"".join([decoder[token] for token in tokens])
    return b"".join(map(decoder.__getitem__, tokens))
