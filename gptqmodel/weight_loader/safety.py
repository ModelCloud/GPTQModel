# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint file safety: what ``WeightLoader`` agrees to read.

Only two formats are accepted, and only when every byte is accounted for:

safetensors
    * ``8-byte little-endian header length | JSON header | data``.
    * The header is one JSON object (no duplicate keys; only trailing space
      padding). ``__metadata__`` is optional and must map str -> str. Every
      other entry is a tensor with exactly ``dtype`` / ``shape`` /
      ``data_offsets``, a known dtype, a non-negative integer shape and a byte
      span equal to ``numel * itemsize``.
    * The tensors tile the data region exactly: sorted by offset they start at
      0, each begins where the previous ends (no gaps, no overlaps) and the
      last one ends at end-of-file (no trailing bytes).

GGUF
    * Parsed with GPT-QModel's GGUF reader. Tensors must start at the data
      section, start on ``general.alignment`` boundaries, never overlap, and be
      separated only by the alignment padding needed to reach the next tensor;
      every padding byte (after the header, between tensors, at end-of-file)
      must be zero. Any other unused byte is rejected.

Everything else is rejected, most importantly pickle-based ``.bin`` / ``.pt``
/ ``.pth`` / ``.ckpt`` files: unpickling can execute arbitrary code.
"""

from __future__ import annotations

import json
import os
import struct
import threading
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple


__all__ = [
    "SafetensorsHeader",
    "UnsafeCheckpointError",
    "ensure_safe_checkpoint",
    "parse_safetensors",
    "validate_gguf",
    "validate_safetensors",
]

# safetensors refuses headers above 100 MB; so do we.
_MAX_HEADER_BYTES = 100 * 1024 * 1024
_ZERO_CHECK_CHUNK = 1 << 20

# dtype -> bits per element (safetensors dtype names).
_SAFETENSORS_BITS = {
    "BOOL": 8, "U8": 8, "I8": 8,
    "F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8,
    "F8_E5M2FNUZ": 8, "F8_E4M3FNUZ": 8,
    "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6,
    "I16": 16, "U16": 16, "F16": 16, "BF16": 16,
    "I32": 32, "U32": 32, "F32": 32,
    "I64": 64, "U64": 64, "F64": 64,
    "C64": 64,
}
_TENSOR_KEYS = frozenset({"dtype", "shape", "data_offsets"})
_PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")

_validated: Dict[Tuple[str, int, int], str] = {}
_headers: Dict[Tuple[str, int, int], "SafetensorsHeader"] = {}
_validated_lock = threading.Lock()


class UnsafeCheckpointError(ValueError):
    """A checkpoint file that ``WeightLoader`` refuses to read."""


def _fingerprint(path: str) -> Tuple[str, int, int]:
    stat = os.stat(path)
    return os.path.realpath(path), stat.st_size, stat.st_mtime_ns


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise UnsafeCheckpointError(f"duplicate header key {key!r}")
        result[key] = value
    return result


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class SafetensorsHeader:
    """A validated safetensors header: absolute byte range of every tensor."""

    path: str
    data_start: int
    # name -> (safetensors dtype, shape, absolute begin, absolute end)
    tensors: Dict[str, Tuple[str, Tuple[int, ...], int, int]]
    metadata: Optional[Dict[str, str]]


def parse_safetensors(path: str) -> SafetensorsHeader:
    """Validate ``path`` (see module docs) and return its tensor layout; cached per file version."""

    key = _fingerprint(path)
    with _validated_lock:
        cached = _headers.get(key)
    if cached is not None:
        return cached
    header = _parse_safetensors(path)
    with _validated_lock:
        _headers[key] = header
        _validated[key] = "validate_safetensors"
    return header


def validate_safetensors(path: str) -> None:
    """Raise :class:`UnsafeCheckpointError` unless ``path`` is a strictly valid safetensors file."""

    parse_safetensors(path)


def _parse_safetensors(path: str) -> SafetensorsHeader:
    size = os.path.getsize(path)
    if size < 8:
        raise UnsafeCheckpointError(f"{path}: too small to be a safetensors file ({size} bytes).")
    with open(path, "rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        if header_len > _MAX_HEADER_BYTES or 8 + header_len > size:
            raise UnsafeCheckpointError(f"{path}: invalid safetensors header length {header_len}.")
        raw = handle.read(header_len)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise UnsafeCheckpointError(f"{path}: safetensors header is not UTF-8.") from None
    stripped = text.rstrip(" ")
    if not stripped.startswith("{") or not stripped.endswith("}"):
        raise UnsafeCheckpointError(f"{path}: safetensors header is not a single JSON object.")
    try:
        header = json.loads(stripped, object_pairs_hook=_no_duplicate_keys)
    except UnsafeCheckpointError as exc:
        raise UnsafeCheckpointError(f"{path}: {exc}") from None
    except ValueError as exc:
        raise UnsafeCheckpointError(f"{path}: safetensors header is not valid JSON: {exc}") from None

    metadata = header.pop("__metadata__", None)
    if metadata is not None:
        if not isinstance(metadata, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
        ):
            raise UnsafeCheckpointError(f"{path}: __metadata__ must map strings to strings.")

    spans = []
    layout: Dict[str, Tuple[str, Tuple[int, ...], int, int]] = {}
    for name, entry in header.items():
        if not isinstance(entry, dict) or set(entry) != _TENSOR_KEYS:
            raise UnsafeCheckpointError(f"{path}: header entry {name!r} is not a tensor descriptor.")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        bits = _SAFETENSORS_BITS.get(dtype)
        if bits is None:
            raise UnsafeCheckpointError(f"{path}: tensor {name!r} has unknown dtype {dtype!r}.")
        if not isinstance(shape, list) or not all(_is_int(d) and d >= 0 for d in shape):
            raise UnsafeCheckpointError(f"{path}: tensor {name!r} has an invalid shape {shape!r}.")
        if (
            not isinstance(offsets, list) or len(offsets) != 2
            or not all(_is_int(o) for o in offsets) or not 0 <= offsets[0] <= offsets[1]
        ):
            raise UnsafeCheckpointError(f"{path}: tensor {name!r} has invalid data_offsets {offsets!r}.")
        numel = 1
        for dim in shape:
            numel *= dim
        if (numel * bits) % 8 or offsets[1] - offsets[0] != numel * bits // 8:
            raise UnsafeCheckpointError(
                f"{path}: tensor {name!r} spans {offsets[1] - offsets[0]} bytes, "
                f"but {dtype}{shape} needs {numel * bits / 8:g}."
            )
        spans.append((offsets[0], offsets[1], name))
        layout[name] = (dtype, tuple(shape), 8 + header_len + offsets[0], 8 + header_len + offsets[1])

    data_size = size - 8 - header_len
    cursor = 0
    for begin, end, name in sorted(spans):
        if begin != cursor:
            kind = "overlaps the previous tensor" if begin < cursor else f"leaves {begin - cursor} unused bytes before it"
            raise UnsafeCheckpointError(f"{path}: tensor {name!r} {kind}.")
        cursor = end
    if cursor != data_size:
        if cursor > data_size:
            raise UnsafeCheckpointError(f"{path}: tensors extend {cursor - data_size} bytes past end-of-file.")
        raise UnsafeCheckpointError(f"{path}: {data_size - cursor} unused bytes after the last tensor.")
    return SafetensorsHeader(path, 8 + header_len, layout, metadata)


def _require_zero(handle, start: int, end: int, path: str, where: str) -> None:
    handle.seek(start)
    remaining = end - start
    while remaining > 0:
        chunk = handle.read(min(remaining, _ZERO_CHECK_CHUNK))
        if not chunk:
            raise UnsafeCheckpointError(f"{path}: truncated {where}.")
        if chunk.strip(b"\0"):
            raise UnsafeCheckpointError(f"{path}: non-zero bytes in {where} [{start}, {end}).")
        remaining -= len(chunk)


def validate_gguf(path: str) -> None:
    """Raise :class:`UnsafeCheckpointError` unless every byte of a GGUF file is accounted for."""

    from ..utils.internal_gguf import GGUFReader

    try:
        reader = GGUFReader(path)
    except (ValueError, struct.error, IndexError, KeyError) as exc:
        raise UnsafeCheckpointError(f"{path}: invalid GGUF file: {exc}") from None
    size = os.path.getsize(path)
    alignment = int(reader.alignment)
    data_start = int(reader.data_offset)
    header_end = int(getattr(reader, "header_end", data_start))
    tensors = sorted(
        ((int(t.data_offset), int(t.data_offset) + int(t.n_bytes), t.name) for t in reader.tensors)
    )
    del reader

    with open(path, "rb") as handle:
        _require_zero(handle, header_end, data_start, path, "header alignment padding")
        cursor = data_start
        if tensors and tensors[0][0] != data_start:
            raise UnsafeCheckpointError(
                f"{path}: {tensors[0][0] - data_start} unused bytes before the first tensor {tensors[0][2]!r}."
            )
        for begin, end, name in tensors:
            if begin % alignment:
                raise UnsafeCheckpointError(f"{path}: tensor {name!r} is not {alignment}-byte aligned.")
            if begin < cursor:
                raise UnsafeCheckpointError(f"{path}: tensor {name!r} overlaps the previous tensor.")
            gap = begin - cursor
            if gap >= alignment or (cursor + gap) % alignment:
                raise UnsafeCheckpointError(f"{path}: {gap} unused bytes before tensor {name!r}.")
            _require_zero(handle, cursor, begin, path, f"padding before {name!r}")
            if end > size:
                raise UnsafeCheckpointError(f"{path}: tensor {name!r} extends past end-of-file.")
            cursor = end
        trailing = size - cursor
        if trailing >= alignment:
            raise UnsafeCheckpointError(f"{path}: {trailing} unused bytes after the last tensor.")
        _require_zero(handle, cursor, size, path, "trailing padding")


def ensure_safe_checkpoint(paths: Iterable[str]) -> None:
    """Validate every file once (cached by path, size and mtime); raise on the first unsafe one."""

    for path in paths:
        path = os.fspath(path)
        lowered = path.lower()
        if lowered.endswith(_PICKLE_SUFFIXES):
            raise UnsafeCheckpointError(
                f"{path}: pickle-based checkpoints are not loaded (unpickling can execute code). "
                "Convert the checkpoint to safetensors."
            )
        if lowered.endswith(".safetensors"):
            validator = validate_safetensors
        elif lowered.endswith(".gguf"):
            validator = validate_gguf
        else:
            raise UnsafeCheckpointError(f"{path}: unsupported checkpoint format; only .safetensors and .gguf load.")
        key = _fingerprint(path)
        with _validated_lock:
            if _validated.get(key) == validator.__name__:
                continue
        validator(path)
        with _validated_lock:
            _validated[key] = validator.__name__
