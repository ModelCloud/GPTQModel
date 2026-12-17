# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MobileBERT tokenizer alias for the package-owned BERT tokenizer."""

from .legacy_bert import BertTokenizer


MobileBertTokenizer = BertTokenizer
MobileBertTokenizerFast = BertTokenizer

__all__ = ["MobileBertTokenizer", "MobileBertTokenizerFast"]
