# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2018 The HuggingFace Inc. team, The Hugging Face Team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DPR question-encoder tokenizer backed by the package tokenizers backend."""

from .legacy_bert import BertTokenizer


VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.txt",
    "tokenizer_file": "tokenizer.json",
}


class DPRQuestionEncoderTokenizer(BertTokenizer):
    """Construct a DPR question-encoder tokenizer."""

    vocab_files_names = VOCAB_FILES_NAMES

    def __init__(self, *args, do_lower_case=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.do_lower_case = do_lower_case


__all__ = ["DPRQuestionEncoderTokenizer"]
