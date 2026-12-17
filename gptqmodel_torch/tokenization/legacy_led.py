# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2020 The HuggingFace Team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LED tokenizer backed by the package RoBERTa tokenizer."""

from gptqmodel.models.ports.native.roberta.tokenization_roberta import (
    RobertaTokenizer,
)


class LEDTokenizer(RobertaTokenizer):
    """Construct a LED tokenizer."""


# LED's tokenizer is the RoBERTa tokenizer.
LEDTokenizerFast = LEDTokenizer


__all__ = ["LEDTokenizer", "LEDTokenizerFast"]
