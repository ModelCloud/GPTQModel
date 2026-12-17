# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2020 The HuggingFace Team. All rights reserved.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LXMERT tokenizer: the package BERT tokenizer under the LXMERT class name."""

from .legacy_bert import BertTokenizer


class LxmertTokenizer(BertTokenizer):
    """LXMERT uses the BERT WordPiece tokenizer unchanged."""


__all__ = ["LxmertTokenizer"]
