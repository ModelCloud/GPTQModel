# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read GGUF metadata and tensor descriptors without loading model tensors."""

import os
import stat
import struct
from pathlib import Path


GGUF_MAGIC = b"GGUF"
_SUPPORTED_VERSIONS = {2, 3}
_SCALAR_FORMATS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_STRING_TYPE = 8
_ARRAY_TYPE = 9
_MAX_COUNT = 100_000
_MAX_ARRAY_ITEMS = 4_000_000
_MAX_STRING_BYTES = 64 * 1024 * 1024


class GGUFMetadataError(ValueError):
    pass


def _read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise GGUFMetadataError("GGUF metadata is truncated")
    return data


def _read_struct(handle, fmt, endian):
    size = struct.calcsize(fmt)
    return struct.unpack(endian + fmt, _read_exact(handle, size))[0]


def _read_string(handle, endian):
    size = _read_struct(handle, "Q", endian)
    if size > _MAX_STRING_BYTES:
        raise GGUFMetadataError("GGUF string exceeds the metadata limit")
    try:
        return _read_exact(handle, size).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GGUFMetadataError("GGUF string is not valid UTF-8") from exc


def _skip_value(handle, value_type, endian):
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is not None:
        handle.seek(struct.calcsize(fmt), os.SEEK_CUR)
        return
    if value_type == _STRING_TYPE:
        size = _read_struct(handle, "Q", endian)
        if size > _MAX_STRING_BYTES:
            raise GGUFMetadataError("GGUF string exceeds the metadata limit")
        handle.seek(size, os.SEEK_CUR)
        return
    if value_type != _ARRAY_TYPE:
        raise GGUFMetadataError(f"Unsupported GGUF metadata type {value_type}")

    item_type = _read_struct(handle, "I", endian)
    count = _read_struct(handle, "Q", endian)
    if count > _MAX_ARRAY_ITEMS:
        raise GGUFMetadataError("GGUF metadata array exceeds the item limit")
    item_format = _SCALAR_FORMATS.get(item_type)
    if item_format is not None:
        handle.seek(struct.calcsize(item_format) * count, os.SEEK_CUR)
        return
    if item_type == _STRING_TYPE:
        for _ in range(count):
            size = _read_struct(handle, "Q", endian)
            if size > _MAX_STRING_BYTES:
                raise GGUFMetadataError("GGUF string exceeds the metadata limit")
            handle.seek(size, os.SEEK_CUR)
        return
    raise GGUFMetadataError(f"Unsupported GGUF array item type {item_type}")


def _skip_array_items(handle, item_type, count, endian):
    item_format = _SCALAR_FORMATS.get(item_type)
    if item_format is not None:
        handle.seek(struct.calcsize(item_format) * count, os.SEEK_CUR)
        return
    if item_type == _STRING_TYPE:
        for _ in range(count):
            size = _read_struct(handle, "Q", endian)
            if size > _MAX_STRING_BYTES:
                raise GGUFMetadataError("GGUF string exceeds the metadata limit")
            handle.seek(size, os.SEEK_CUR)
        return
    raise GGUFMetadataError(f"Unsupported GGUF array item type {item_type}")


def _read_value(handle, value_type, endian, *, count_only=False):
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is not None:
        return _read_struct(handle, fmt, endian)
    if value_type == _STRING_TYPE:
        return _read_string(handle, endian)
    if value_type != _ARRAY_TYPE:
        raise GGUFMetadataError(f"Unsupported GGUF metadata type {value_type}")

    item_type = _read_struct(handle, "I", endian)
    count = _read_struct(handle, "Q", endian)
    if count > _MAX_ARRAY_ITEMS:
        raise GGUFMetadataError("GGUF metadata array exceeds the item limit")
    if count_only:
        _skip_array_items(handle, item_type, count, endian)
        return count
    return [_read_value(handle, item_type, endian) for _ in range(count)]


def read_gguf_metadata(path, *, wanted_fields=(), counted_arrays=()):
    """Return selected metadata fields and the tensor descriptor inventory.

    Array-valued fields listed in ``counted_arrays`` are returned as their element
    count instead of being materialized.
    """
    path = Path(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise GGUFMetadataError("Expected a regular GGUF file")

    wanted_fields = frozenset(wanted_fields)
    counted_arrays = frozenset(counted_arrays)
    fields = {}
    tensors = {}
    with path.open("rb") as handle:
        if _read_exact(handle, 4) != GGUF_MAGIC:
            raise GGUFMetadataError("GGUF magic is invalid")
        version_le = _read_struct(handle, "I", "<")
        if version_le & 0xFFFF == 0:
            endian = ">"
            version = struct.unpack(">I", struct.pack("<I", version_le))[0]
        else:
            endian = "<"
            version = version_le
        if version not in _SUPPORTED_VERSIONS:
            raise GGUFMetadataError(f"Unsupported GGUF version {version}")

        tensor_count = _read_struct(handle, "Q", endian)
        field_count = _read_struct(handle, "Q", endian)
        if tensor_count > _MAX_COUNT or field_count > _MAX_COUNT:
            raise GGUFMetadataError("GGUF metadata count exceeds the limit")

        for _ in range(field_count):
            key = _read_string(handle, endian)
            value_type = _read_struct(handle, "I", endian)
            if key in wanted_fields:
                fields[key] = _read_value(handle, value_type, endian, count_only=key in counted_arrays)
            else:
                _skip_value(handle, value_type, endian)

        for _ in range(tensor_count):
            name = _read_string(handle, endian)
            rank = _read_struct(handle, "I", endian)
            if not 1 <= rank <= 4:
                raise GGUFMetadataError("GGUF tensor rank is invalid")
            dimensions = tuple(_read_struct(handle, "Q", endian) for _ in range(rank))
            _read_struct(handle, "I", endian)
            _read_struct(handle, "Q", endian)
            tensors[name] = dimensions

    return fields, tensors


__all__ = ["GGUFMetadataError", "read_gguf_metadata"]
