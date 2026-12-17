# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vendored Llama tokenizer backed by the shared leaf implementation."""

from gptqmodel_torch.tokenization.equivalence import register_transformers_equivalent
from gptqmodel_torch.tokenization.legacy_llama import LlamaTokenizer as _LlamaTokenizer


class LlamaTokenizer(_LlamaTokenizer):
    """Llama tokenizer; the leaf owns the implementation."""

    __init__ = _LlamaTokenizer.__init__


LlamaTokenizerFast = LlamaTokenizer
register_transformers_equivalent(LlamaTokenizer, "LlamaTokenizer")

__all__ = ["LlamaTokenizer", "LlamaTokenizerFast"]
