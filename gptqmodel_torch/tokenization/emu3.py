# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer for BAAI's original Emu3 discrete-token checkpoints.

Release assets and vocabulary layout: https://huggingface.co/BAAI/Emu3-Gen
"""

import base64
import unicodedata
from pathlib import Path

from transformers.tokenization_python import PythonBackend


_TEXT_PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


class Emu3Tokenizer(PythonBackend):
    vocab_files_names = {"vocab_file": "emu3.tiktoken", "vision_file": "emu3_vision_tokens.txt"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file, vision_file, errors="replace", **kwargs):
        from .engines import Encoding, load_tiktoken_bpe

        self.errors = errors
        self.ranks = load_tiktoken_bpe(vocab_file)
        self.visual_tokens = Path(vision_file).read_text(encoding="utf-8").splitlines()
        special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        special.extend(f"<|extra_{index}|>" for index in range(205))
        special.extend(self.visual_tokens)
        offset = 151643
        self.special = {token: offset + index for index, token in enumerate(special)}
        if len(self.special) != len(special) or not all(self.visual_tokens):
            raise ValueError("Emu3 visual tokens must be distinct non-empty strings")
        if any(rank < 0 or rank >= offset for rank in self.ranks.values()):
            raise ValueError("Emu3 text vocabulary contains an invalid or reserved rank")
        self.encoding = Encoding("Emu3", pat_str=_TEXT_PATTERN, mergeable_ranks=self.ranks, special_tokens=self.special)
        self.by_id = {rank: token for token, rank in self.ranks.items()}
        self.by_id.update({rank: token for token, rank in self.special.items()})
        super().__init__(errors=errors, **kwargs)

    @property
    def vocab_size(self):
        return self.encoding.n_vocab

    def get_vocab(self):
        return self.ranks | self.special

    def tokenize(self, text, allowed_special="all", disallowed_special=(), **kwargs):
        ids = self.encoding.encode(unicodedata.normalize("NFC", text), allowed_special=allowed_special,
                                   disallowed_special=disallowed_special)
        return [self.by_id[i] for i in ids]

    def _tokenize(self, text, **kwargs):
        return self.tokenize(text, **kwargs)

    def _add_tokens(self, new_tokens, special_tokens=False):
        for token in new_tokens:
            if str(token) not in self.special:
                raise ValueError(f"Token {token!s} is outside the Emu3 vocabulary")
        return 0

    def _convert_token_to_id(self, token):
        return self.special[token] if isinstance(token, str) else self.ranks[token]

    def _convert_id_to_token(self, index):
        return self.by_id[index]

    def convert_tokens_to_string(self, tokens):
        return b"".join(t if isinstance(t, bytes) else t.encode() for t in tokens).decode(errors=self.errors)

    def _decode(self, token_ids, skip_special_tokens=False, errors=None, **kwargs):
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        if skip_special_tokens:
            ids = [index for index in ids if index < self.encoding.eot_token]
        return self.encoding.decode(ids, errors=errors or self.errors)

    def save_vocabulary(self, save_directory, filename_prefix=None, **kwargs):
        prefix = f"{filename_prefix}-" if filename_prefix else ""
        text, vision = (Path(save_directory) / (prefix + name) for name in self.vocab_files_names.values())
        with text.open("wb") as stream:
            for token, index in self.ranks.items():
                stream.write(base64.b64encode(token) + b" " + str(index).encode() + b"\n")
        vision.write_text("\n".join(self.visual_tokens) + "\n", encoding="utf-8")
        return str(text), str(vision)
