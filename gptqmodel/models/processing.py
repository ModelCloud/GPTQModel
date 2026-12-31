# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared processor persistence helpers."""

from __future__ import annotations


def save_tokenizer(tokenizer, dst, **kwargs):
    """Save ``tokenizer`` using its supported serialization API.

    Stock Transformers 5.26 tokenizers expose ``save_pretrained``, while
    GPT-QModel's Tokenicer tokenizers expose ``save``. Prefer the framework
    method when present and fall back to the owned method.
    """
    save_pretrained = getattr(tokenizer, "save_pretrained", None)
    if callable(save_pretrained):
        return save_pretrained(dst, **kwargs)

    save = getattr(tokenizer, "save", None)
    if callable(save):
        return save(dst, **kwargs)

    raise TypeError(f"{type(tokenizer).__name__} does not implement save_pretrained or save")
