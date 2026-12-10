# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""WordPiece and separator layout of the released ProphetNet vocabulary."""

import unicodedata
from pathlib import Path

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from transformers.tokenization_python import PythonBackend

from .legacy_bpe import copy_assets


class ProphetNetTokenizer(PythonBackend):
    vocab_files_names = {"vocab_file": "prophetnet.tokenizer"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file,
        do_lower_case=True,
        unk_token="[UNK]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        mask_token="[MASK]",
        x_sep_token="[X_SEP]",
        tokenize_chinese_chars=True,
        strip_accents=None,
        do_basic_tokenize=True,
        **kwargs,
    ):
        self.files = {"prophetnet.tokenizer": vocab_file}
        self.words = Path(vocab_file).read_text(encoding="utf-8").splitlines()
        self.vocab = {word: i for i, word in enumerate(self.words)}
        self.wordpiece = Tokenizer(
            models.WordPiece(self.vocab, unk_token=str(unk_token))
        )
        self.basic = do_basic_tokenize
        if self.basic:
            self.wordpiece.normalizer = normalizers.BertNormalizer(
                lowercase=do_lower_case,
                strip_accents=strip_accents,
                handle_chinese_chars=tokenize_chinese_chars,
            )
            self.wordpiece.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        else:
            self.wordpiece.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        kwargs.setdefault("clean_up_tokenization_spaces", True)
        kwargs.setdefault("model_specific_special_tokens", {"x_sep_token": x_sep_token})
        super().__init__(
            unk_token=unk_token,
            sep_token=sep_token,
            pad_token=pad_token,
            mask_token=mask_token,
            do_lower_case=do_lower_case,
            strip_accents=strip_accents,
            do_basic_tokenize=do_basic_tokenize,
            tokenize_chinese_chars=tokenize_chinese_chars,
            **kwargs,
        )

    @property
    def vocab_size(self):
        return len(self.words)

    def get_vocab(self):
        return self.vocab | self.added_tokens_encoder

    def _tokenize(self, text, **kwargs):
        if self.basic:
            text = "".join(
                c
                for c in text
                if c in "\t\n\r" or not unicodedata.category(c).startswith("C")
            )
        return self.wordpiece.encode(text, add_special_tokens=False).tokens

    def _convert_token_to_id(self, token):
        return self.vocab.get(token, self.vocab[self.unk_token])

    def _convert_id_to_token(self, index):
        return self.words[index] if 0 <= index < len(self.words) else self.unk_token

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        ids = [*token_ids_0, self.sep_token_id]
        if token_ids_1 is not None:
            ids.extend([*token_ids_1, self.sep_token_id])
        return ids

    def get_special_tokens_mask(
        self, token_ids_0, token_ids_1=None, already_has_special_tokens=False
    ):
        if already_has_special_tokens:
            return super().get_special_tokens_mask(
                token_ids_0, already_has_special_tokens=True
            )
        mask = [0] * len(token_ids_0) + [1]
        return mask if token_ids_1 is None else mask + [0] * len(token_ids_1) + [1]

    def convert_tokens_to_string(self, tokens):
        return " ".join(tokens).replace(" ##", "").strip()

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return copy_assets(self.files, save_directory, filename_prefix)
