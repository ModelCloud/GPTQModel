# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vendored RoBERTa tokenizer backed by the shared leaf implementation."""

from gptqmodel_torch.tokenization.equivalence import register_transformers_equivalent
from gptqmodel_torch.tokenization.legacy_roberta import (
    VOCAB_FILES_NAMES,
    RobertaTokenizer,
    RobertaTokenizerFast,
)

register_transformers_equivalent(RobertaTokenizer, "RobertaTokenizer")

__all__ = ["RobertaTokenizer", "RobertaTokenizerFast"]
