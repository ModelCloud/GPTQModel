# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Byte-limit syntax shared by checkpoint writers."""

from typing import Optional, Union

import pcre


_MAX_SHARD_SIZE_RE = pcre.compile(
    r"\s*(\d+)\s*([KMGTP]?i?B?)\s*",
    flags=pcre.Flag.CASELESS,
)



def parse_max_shard_size(value: Optional[Union[int, str]]) -> Optional[int]:
    """Resolve a ``max_shard_size`` argument to bytes.

    Module level so every export path -- including formats that publish their
    own packed state -- honours the same shard limit. Units follow Hugging
    Face's convention: ``KB``/``MB``/``GB`` are decimal and
    ``KiB``/``MiB``/``GiB`` are binary. A bare ``K``/``M``/``G`` keeps the
    historical binary meaning so existing callers do not change size.
    """

    if value is None:
        return None
    if isinstance(value, int):
        return value
    match = _MAX_SHARD_SIZE_RE.fullmatch(value)
    if not match:
        raise ValueError(f"Invalid max_shard_size value: {value}")
    base = int(match.group(1))
    suffix = match.group(2).upper()
    if suffix.startswith("I"):
        raise ValueError(f"Invalid max_shard_size value: {value}")
    exponent = {"K": 1, "M": 2, "G": 3, "T": 4, "P": 5}.get(suffix[:1], 0)
    if exponent == 0:
        return base
    binary = suffix.endswith("IB") or not suffix.endswith("B")
    multiplier = (1024 if binary else 1000) ** exponent
    return base * multiplier
