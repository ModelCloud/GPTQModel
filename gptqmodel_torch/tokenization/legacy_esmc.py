# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2026 BioHub and The HuggingFace Inc. team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ESMC protein tokenizer backed by the package tokenizers backend."""

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.processors import TemplateProcessing

from ._framework import TokenizersBackend


VOCAB_FILES_NAMES = {"tokenizer_file": "tokenizer.json"}

# Canonical amino acid vocabulary used by all ESMC checkpoints.
# Indices must be kept stable — they are hard-coded into model weights.
SEQUENCE_VOCAB = [
    "<cls>",  # 0
    "<pad>",  # 1
    "<eos>",  # 2
    "<unk>",  # 3
    "L",  # 4
    "A",  # 5
    "G",  # 6
    "V",  # 7
    "S",  # 8
    "E",  # 9
    "R",  # 10
    "T",  # 11
    "I",  # 12
    "D",  # 13
    "P",  # 14
    "K",  # 15
    "Q",  # 16
    "N",  # 17
    "F",  # 18
    "Y",  # 19
    "M",  # 20
    "H",  # 21
    "W",  # 22
    "C",  # 23
    "X",  # 24
    "B",  # 25
    "U",  # 26
    "Z",  # 27
    "O",  # 28
    ".",  # 29
    "-",  # 30
    "|",  # 31
    "<mask>",  # 32
]


class EsmcTokenizer(TokenizersBackend):
    """Construct an ESMC tokenizer."""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]
    model = BPE

    def __init__(
        self,
        unk_token="<unk>",
        cls_token="<cls>",
        pad_token="<pad>",
        mask_token="<mask>",
        eos_token="<eos>",
        bos_token=None,
        chain_break_token="|",
        extra_special_tokens=None,
        **kwargs,
    ):
        token_to_id = {tok: ind for ind, tok in enumerate(SEQUENCE_VOCAB)}
        # Must precede the super call: ``TokenizersBackend`` requires an
        # existing ``_tokenizer`` or a serialized tokenizer/vocab.
        self._tokenizer = Tokenizer(
            BPE(token_to_id, merges=[], unk_token=str(unk_token))
        )

        super().__init__(
            unk_token=unk_token,
            bos_token=cls_token if bos_token is None else bos_token,
            cls_token=cls_token,
            pad_token=pad_token,
            mask_token=mask_token,
            eos_token=eos_token,
            chain_break_token=chain_break_token,
            extra_special_tokens=extra_special_tokens,
            **kwargs,
        )

        self._tokenizer.post_processor = TemplateProcessing(
            single=f"{self.cls_token} $A {self.eos_token}",
            special_tokens=[
                (self.cls_token, token_to_id[self.cls_token]),
                (self.eos_token, token_to_id[self.eos_token]),
            ],
        )


__all__ = ["EsmcTokenizer", "SEQUENCE_VOCAB"]
