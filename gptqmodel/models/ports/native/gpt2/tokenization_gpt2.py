# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vendored GPT-2 tokenizer backed by the shared leaf implementation."""

from gptqmodel_torch.tokenization.equivalence import register_transformers_equivalent
from gptqmodel_torch.tokenization.legacy_gpt2 import GPT2Tokenizer as _GPT2Tokenizer


class GPT2Tokenizer(_GPT2Tokenizer):
    """GPT-2 tokenizer; the leaf owns the implementation."""

    __init__ = _GPT2Tokenizer.__init__


register_transformers_equivalent(GPT2Tokenizer, "GPT2Tokenizer")

__all__ = ["GPT2Tokenizer"]
