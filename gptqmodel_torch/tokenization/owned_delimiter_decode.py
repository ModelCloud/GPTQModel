# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transformers adapter for Tokenicer's delimiter decode state."""

from tokenicer.runtime import _build_decode_table as _build_released_decode_table
from tokenicer.runtime import (
    _OwnedDelimiterDecode,
    _supports_compact_decode,
)
from tokenicer.runtime import owned_delimiter_decode as _tokenicer_owned_delimiter_decode


def owned_delimiter_decode(backend, model_type):
    return _tokenicer_owned_delimiter_decode(
        backend,
        model_type,
        supports_compact=_supports_compact_decode,
        build_table=_build_released_decode_table,
    )


__all__ = [
    "_OwnedDelimiterDecode",
    "_build_released_decode_table",
    "_supports_compact_decode",
    "owned_delimiter_decode",
]
