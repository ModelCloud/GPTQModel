# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read and write the inference fields of SentencePiece's proto2 ModelProto.

Field numbers and defaults follow google/sentencepiece's sentencepiece_model.proto.
Training metadata and future fields are retained when editing a loaded model.
"""

import struct


def _varint(value):
    value &= (1 << 64) - 1  # Negative int32 fields use ten-byte varints.
    result = bytearray()
    while value >= 128:
        result.append(128 | (value & 127))
        value >>= 7
    result.append(value)
    return result


def _read_varint(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        if pos >= len(data):
            raise ValueError("truncated SentencePiece varint")
        byte = data[pos]
        pos += 1
        if shift == 63 and byte > 1:
            break
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("invalid SentencePiece varint")


def _read_key(data, pos):
    key, pos = _read_varint(data, pos)
    if not 0 < key >> 3 < (1 << 29):
        raise ValueError("invalid SentencePiece field number")
    return key, pos


def _payload(data, pos, key, depth=0):
    wire = key & 7
    if wire == 0:
        return _read_varint(data, pos)
    if wire == 2:
        size, pos = _read_varint(data, pos)
    elif wire in (1, 5):
        size = 8 if wire == 1 else 4
    elif wire == 3 and depth < 64:  # Preserve unknown proto2 groups.
        while True:
            child, pos = _read_key(data, pos)
            if child & 7 == 4:
                if child >> 3 != key >> 3:
                    raise ValueError("mismatched SentencePiece end group")
                break
            _, pos = _payload(data, pos, child, depth + 1)
        return None, pos
    else:
        raise ValueError("invalid SentencePiece wire type or group nesting")
    end = pos + size
    if end > len(data):
        raise ValueError("truncated SentencePiece field")
    return data[pos:end], end


class _Message:
    # Schema entries use the field numbers from sentencepiece_model.proto.
    _fields = {}
    _enums = {}

    def __init_subclass__(cls):
        cls._by_key = {}
        for number, (name, kind) in cls._fields.items():
            if kind in (int, bool):
                wire = 0
            elif kind is float:
                wire = 5
            else:
                wire = 2
            cls._by_key[(number << 3) | wire] = (name, kind)

    @classmethod
    def FromString(cls, data):
        instance = cls()
        instance._merge(data)
        return instance

    def ParseFromString(self, data):
        parsed = type(self).FromString(data)
        self.__dict__ = parsed.__dict__
        return len(data)

    def _merge(self, data):
        pos = 0
        while pos < len(data):
            start = pos
            key, pos = _read_key(data, pos)
            raw, pos = _payload(data, pos, key)
            field = self._by_key.get(key)
            if field is None or (field[0] in self._enums and raw not in self._enums[field[0]]):
                self.__dict__.setdefault("_unknown", []).append(data[start:pos])
                continue

            name, kind = field
            if kind is _Pieces:
                self.pieces.append(SentencePiece.FromString(raw))
            elif issubclass(kind, _Message):
                getattr(self, name)._merge(raw)
                self.__dict__.setdefault("_present", set()).add(name)
            elif kind is str:
                setattr(self, name, raw.decode("utf-8"))
            elif kind is float:
                setattr(self, name, struct.unpack("<f", raw)[0])
            elif kind is int:
                # Proto2 int32 fields take the low 32 bits of the varint.
                setattr(self, name, ((raw + (1 << 31)) % (1 << 32)) - (1 << 31))
            else:
                setattr(self, name, kind(raw))

    def SerializeToString(self):
        result = bytearray()
        for key, (name, kind) in self._by_key.items():
            if name not in self.__dict__:
                continue
            value = getattr(self, name)
            if kind is _Pieces:
                for piece in value:
                    _append_bytes(result, key, piece.SerializeToString())
            elif issubclass(kind, _Message):
                payload = value.SerializeToString()
                if payload or name in self.__dict__.get("_present", ()):
                    _append_bytes(result, key, payload)
            elif kind in (str, bytes):
                _append_bytes(result, key, value.encode("utf-8") if kind is str else value)
            else:
                result.extend(_varint(key))
                result.extend(struct.pack("<f", value) if kind is float else _varint(value))
        for raw in self.__dict__.get("_unknown", ()):
            result.extend(raw)
        return bytes(result)


def _append_bytes(result, key, value):
    result.extend(_varint(key))
    result.extend(_varint(len(value)))
    result.extend(value)


class SentencePiece(_Message):
    NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = range(1, 7)
    piece, score, type = "", 0.0, NORMAL
    _enums = {"type": range(1, 7)}
    _fields = {1: ("piece", str), 2: ("score", float), 3: ("type", int)}


class _Pieces(list):
    def add(self, **kwargs):
        piece = SentencePiece()
        for name, value in kwargs.items():
            if name not in ("piece", "score", "type"):
                raise ValueError(f"unknown SentencePiece field {name}")
            setattr(piece, name, value)
        self.append(piece)
        return piece


class TrainerSpec(_Message):
    UNIGRAM, BPE, WORD, CHAR = range(1, 5)
    model_type = UNIGRAM
    treat_whitespace_as_suffix = byte_fallback = False
    unk_id, bos_id, eos_id, pad_id = 0, 1, 2, -1
    unk_surface = " ⁇ "
    unk_piece, bos_piece, eos_piece, pad_piece = "<unk>", "<s>", "</s>", "<pad>"
    _enums = {"model_type": range(1, 5)}
    _fields = {
        3: ("model_type", int), 24: ("treat_whitespace_as_suffix", bool),
        35: ("byte_fallback", bool), 40: ("unk_id", int), 41: ("bos_id", int),
        42: ("eos_id", int), 43: ("pad_id", int), 44: ("unk_surface", str),
        45: ("unk_piece", str), 46: ("bos_piece", str), 47: ("eos_piece", str), 48: ("pad_piece", str),
    }


class NormalizerSpec(_Message):
    name = normalization_rule_tsv = ""
    precompiled_charsmap = b""
    add_dummy_prefix = remove_extra_whitespaces = escape_whitespaces = True
    _fields = {
        1: ("name", str), 2: ("precompiled_charsmap", bytes), 3: ("add_dummy_prefix", bool),
        4: ("remove_extra_whitespaces", bool), 5: ("escape_whitespaces", bool),
        6: ("normalization_rule_tsv", str),
    }


class ModelProto(_Message):
    _fields = {
        1: ("pieces", _Pieces), 2: ("trainer_spec", TrainerSpec),
        3: ("normalizer_spec", NormalizerSpec), 5: ("denormalizer_spec", NormalizerSpec),
    }

    def __init__(self):
        self.pieces = _Pieces()
        self.trainer_spec = TrainerSpec()
        self.normalizer_spec = NormalizerSpec()
        self.denormalizer_spec = NormalizerSpec()


NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = range(1, 7)
