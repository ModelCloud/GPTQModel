# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MVP tokenizer alias for the package-owned RoBERTa tokenizer."""

from gptqmodel.models.ports.native.roberta.tokenization_roberta import (
    RobertaTokenizer,
)


MvpTokenizer = RobertaTokenizer
MvpTokenizerFast = RobertaTokenizer

__all__ = ["MvpTokenizer", "MvpTokenizerFast"]
