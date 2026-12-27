# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2024 The HuggingFace Inc. team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FNet tokenizer backed by the package-owned tokenizers backend."""

from .legacy_albert import AlbertTokenizer


class FNetTokenizer(AlbertTokenizer):
    """Construct an FNet tokenizer."""

    model_input_names = ["input_ids", "token_type_ids"]


# FNetTokenizerFast is an alias for FNetTokenizer (since AlbertTokenizer is
# already a fast tokenizer).
FNetTokenizerFast = FNetTokenizer


__all__ = ["FNetTokenizer", "FNetTokenizerFast"]
