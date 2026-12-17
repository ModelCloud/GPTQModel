# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vendored Gemma tokenizer backed by the shared leaf implementation."""

from gptqmodel_torch.tokenization.equivalence import register_transformers_equivalent
from gptqmodel_torch.tokenization.legacy_gemma import GemmaTokenizer as _GemmaTokenizer


class GemmaTokenizer(_GemmaTokenizer):
    """Gemma tokenizer; the leaf owns the implementation."""

    __init__ = _GemmaTokenizer.__init__


register_transformers_equivalent(GemmaTokenizer, "GemmaTokenizer")

__all__ = ["GemmaTokenizer"]
