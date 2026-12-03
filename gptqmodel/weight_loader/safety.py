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

import os
import struct
import threading
from typing import Dict, Iterable, Tuple

from datashoal.tensor_layout import TensorLayout as SafetensorsHeader
from datashoal.tensor_layout import UnsafeCheckpointError
from datashoal.tensor_layout import wire_layout as parse_safetensors


__all__ = [
    "SafetensorsHeader",
    "UnsafeCheckpointError",
    "ensure_safe_checkpoint",
    "parse_safetensors",
    "validate_gguf",
    "validate_safetensors",
]

_ZERO_CHECK_CHUNK = 1 << 20
_PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")

_validated: Dict[Tuple[str, int, int], str] = {}
_validated_lock = threading.Lock()


def _fingerprint(path: str) -> Tuple[str, int, int]:
    stat = os.stat(path)
    return os.path.realpath(path), stat.st_size, stat.st_mtime_ns


def validate_safetensors(path: str) -> None:
    """Raise :class:`UnsafeCheckpointError` unless ``path`` is a strictly valid safetensors file."""

    parse_safetensors(path)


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
