# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free tiktoken BPE engine, owned by Tokenicer."""

from tokenicer.engines.tiktoken import (
    Encoding,
    byte_pair_encode,
    load_tiktoken_bpe,
    read_file,
)


__all__ = ["Encoding", "byte_pair_encode", "load_tiktoken_bpe", "read_file"]
