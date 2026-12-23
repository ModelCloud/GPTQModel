# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned tokenizer for the Phi-3-small cl100k vocabulary."""

import base64
from pathlib import Path

from gptqmodel_torch.tokenization.engines.tiktoken import Encoding, load_tiktoken_bpe

from ..runtime import AddedToken, PreTrainedTokenizer


_CL100K_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+|"
    r" ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
)

_DUMMY_TOKENS = {
    f"<|dummy_id_{11 + offset}|>": 100276 + offset
    for offset in range(1, 100352 - 100276)
}

_SPECIAL_TOKENS = {
    "<|endoftext|>": 100257,
    "<|fim_prefix|>": 100258,
    "<|fim_middle|>": 100259,
    "<|fim_suffix|>": 100260,
    "<|system|>": 100261,
    "<|user|>": 100262,
    "<|assistant|>": 100263,
    "<|dummy_id_0|>": 100264,
    "<|dummy_id_1|>": 100265,
    "<|end|>": 100266,
    "<|dummy_id_2|>": 100256,
    "<|dummy_id_3|>": 100267,
    "<|dummy_id_4|>": 100268,
    "<|dummy_id_5|>": 100269,
    "<|dummy_id_6|>": 100270,
    "<|dummy_id_7|>": 100271,
    "<|dummy_id_8|>": 100272,
    "<|dummy_id_9|>": 100273,
    "<|dummy_id_10|>": 100274,
    "<|dummy_id_11|>": 100275,
    "<|endofprompt|>": 100276,
    **_DUMMY_TOKENS,
}

_ADDITIONAL_DUMMY = (
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|endofprompt|>",
)


class Phi3SmallTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "cl100k_base.tiktoken"}
    model_input_names = ["input_ids", "attention_mask"]
    padding_side = "left"

    def __init__(self, vocab_file=None, errors="replace", **kwargs):
        if vocab_file is None:
            raise ValueError("Phi3SmallTokenizer requires cl100k_base.tiktoken")
        self.errors = errors
        self.special = dict(_SPECIAL_TOKENS)
        self.ranks = load_tiktoken_bpe(vocab_file)
        self.encoding = Encoding(
            "phi3small",
            pat_str=_CL100K_PATTERN,
            mergeable_ranks=self.ranks,
            special_tokens=self.special,
        )
        self.by_id = {rank: token for token, rank in self.ranks.items()}
        self.by_id.update({rank: token for token, rank in self.special.items()})
        self.eod_id = self.encoding.eot_token
        super().__init__(errors=errors, **kwargs)

    @property
    def vocab_size(self):
        return self.encoding.n_vocab

    @property
    def eos_token_id(self):
        return self.eod_id

    @property
    def dummy_token_indices(self):
        values = [
            index
            for token, index in self.special.items()
            if "dummy_id" in token or token in _ADDITIONAL_DUMMY
        ]
        return sorted(values)

    def get_vocab(self):
        return {**self.ranks, **self.special}

    def tokenize(self, text, allowed_special="all", disallowed_special=(), **kwargs):
        ids = self.encoding.encode(
            text,
            allowed_special=allowed_special,
            disallowed_special=disallowed_special,
        )
        return [self.by_id[index] for index in ids]

    def _tokenize(self, text, **kwargs):
        return self.tokenize(text, **kwargs)

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, (str, bytes)):
            if tokens in self.special:
                return self.special[tokens]
            return self.ranks.get(tokens)
        return [self.convert_tokens_to_ids(token) for token in tokens]

    def _convert_token_to_id(self, token):
        if token in self.special:
            return self.special[token]
        if token in self.ranks:
            return self.ranks[token]
        raise ValueError(f"Unknown Phi-3-small token: {token!r}")

    def _convert_id_to_token(self, index):
        if index in self.by_id:
            return self.by_id[index]
        raise ValueError(f"Unknown Phi-3-small token id: {index}")

    def convert_tokens_to_string(self, tokens):
        pieces = []
        buffer = bytearray()
        for token in tokens:
            if isinstance(token, str):
                if buffer:
                    pieces.append(buffer.decode("utf-8", errors=self.errors))
                    buffer.clear()
                pieces.append(token)
            elif isinstance(token, (bytes, bytearray)):
                buffer.extend(token)
            else:
                raise TypeError("Phi-3-small tokens must be bytes or strings")
        if buffer:
            pieces.append(buffer.decode("utf-8", errors=self.errors))
        return "".join(pieces)

    def _decode(self, token_ids, skip_special_tokens=False, errors=None, **kwargs):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if skip_special_tokens:
            token_ids = [index for index in token_ids if index < self.eod_id]
        return self.encoding.decode(token_ids, errors=errors or self.errors)

    def _add_tokens(self, new_tokens, special_tokens=False):
        if not special_tokens and new_tokens:
            raise ValueError("Only Phi-3-small special tokens may be added")
        for token in new_tokens:
            surface = token.content if isinstance(token, AddedToken) else str(token)
            if surface not in self.special:
                raise ValueError(f"Unsupported Phi-3-small special token: {surface!r}")
        return 0

    def save_vocabulary(self, save_directory, filename_prefix=None, **kwargs):
        prefix = f"{filename_prefix}-" if filename_prefix else ""
        path = Path(save_directory) / f"{prefix}cl100k_base.tiktoken"
        with path.open("wb") as stream:
            for token, rank in self.ranks.items():
                stream.write(base64.b64encode(token) + b" " + str(rank).encode() + b"\n")
        return (str(path),)
