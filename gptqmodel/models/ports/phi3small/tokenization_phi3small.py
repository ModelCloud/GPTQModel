# SPDX-FileCopyrightText: Microsoft Corporation
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: MIT
"""Phi-3-small tokenizer over the package cl100k BPE engine."""

import base64
from pathlib import Path

from gptqmodel_torch.tokenization import Encoding

from ..runtime import AddedToken, PythonBackend
from .configuration_phi3small import SPECIAL_TOKEN_IDS, SUPPRESSED_TOKEN_IDS


_PAT_STR = (
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"""
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)

_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{{ '<|' + message['role'] + '|>' + '\\n' + message['content'] + '<|end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|assistant|>\\n' }}"
    "{% else %}"
    "{{ eos_token }}"
    "{% endif %}"
)

_MAX_BPE_RANK = 100255
_MAX_SPECIAL_ID = 100351


def _read_cl100k_ranks(vocab_file):
    if vocab_file is None:
        raise ValueError("Phi3Small tokenizer requires cl100k_base.tiktoken")
    path = Path(vocab_file)
    if not path.is_file():
        raise ValueError(f"Phi3Small tokenizer vocabulary file does not exist: {path}")
    ranks = {}
    seen_ranks = set()
    for line in path.read_bytes().splitlines():
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Invalid Phi3Small vocabulary line: {line!r}")
        try:
            token = base64.b64decode(parts[0], validate=True)
            rank = int(parts[1])
        except Exception as error:
            raise ValueError(f"Invalid Phi3Small vocabulary line: {line!r}") from error
        if not 0 <= rank <= _MAX_BPE_RANK:
            raise ValueError(f"Phi3Small BPE rank out of cl100k range: {rank}")
        if token in ranks:
            raise ValueError(f"Duplicate Phi3Small BPE token: {token!r}")
        if rank in seen_ranks:
            raise ValueError(f"Duplicate Phi3Small BPE rank: {rank}")
        ranks[token] = rank
        seen_ranks.add(rank)
    if not all(bytes([value]) in ranks for value in range(256)):
        raise ValueError("Phi3Small cl100k vocabulary is missing a single-byte rank")
    if any(token_id > _MAX_SPECIAL_ID for token_id in SPECIAL_TOKEN_IDS.values()):
        raise ValueError("Phi3Small special token ID exceeds the released vocabulary")
    return ranks


class Phi3SmallTokenizer(PythonBackend):
    vocab_files_names = {"vocab_file": "cl100k_base.tiktoken"}
    model_input_names = ["input_ids", "attention_mask"]
    padding_side = "left"

    def __init__(
        self,
        vocab_file,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token=None,
        errors="replace",
        chat_template=None,
        **kwargs,
    ):
        self.vocab_file = vocab_file
        self.errors = errors or "replace"
        self.mergeable_ranks = _read_cl100k_ranks(vocab_file)
        self.special_tokens = dict(SPECIAL_TOKEN_IDS)
        if set(self.mergeable_ranks.values()) & set(self.special_tokens.values()):
            raise ValueError("Phi3Small BPE ranks overlap special token IDs")
        self.tokenizer = Encoding(
            "cl100k_base",
            pat_str=_PAT_STR,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.decoder = {rank: token for token, rank in self.mergeable_ranks.items()}
        self._special_id_to_token = {token_id: token for token, token_id in self.special_tokens.items()}
        self.dummy_token_ids = tuple(SUPPRESSED_TOKEN_IDS)
        self.suppressed_token_ids = self.dummy_token_ids
        self.dummy_tokens = tuple(self.special_tokens[token] for token in self.special_tokens if "dummy" in token)
        if chat_template is None:
            chat_template = _CHAT_TEMPLATE

        model_specific = {
            "fim_prefix_token": "<|fim_prefix|>",
            "fim_middle_token": "<|fim_middle|>",
            "fim_suffix_token": "<|fim_suffix|>",
            "system_token": "<|system|>",
            "user_token": "<|user|>",
            "assistant_token": "<|assistant|>",
            "end_token": "<|end|>",
            "endofprompt_token": "<|endofprompt|>",
        }
        model_specific.update(
            {f"dummy_id_{index}_token": f"<|dummy_id_{index}|>" for index in range(87)}
        )
        provided_model_specific = kwargs.pop("model_specific_special_tokens", None)
        if provided_model_specific is not None:
            if not isinstance(provided_model_specific, dict):
                raise ValueError("Phi3Small model_specific_special_tokens must be a mapping")
            for name, token in provided_model_specific.items():
                if token not in self.special_tokens:
                    raise ValueError(
                        f"Phi3Small model_specific_special_tokens contains unknown token {token!r}"
                    )
                model_specific.setdefault(name, token)
        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            unk_token=unk_token,
            chat_template=chat_template,
            model_specific_special_tokens=model_specific,
            **kwargs,
        )

    @property
    def vocab_size(self):
        return self.tokenizer.n_vocab

    @property
    def dummy_token_indices(self):
        return list(self.dummy_token_ids)

    @property
    def suppressed_token_indices(self):
        return list(self.suppressed_token_ids)

    def get_vocab(self):
        return {
            **self.mergeable_ranks,
            **self.special_tokens,
            **self.added_tokens_encoder,
        }

    def _add_tokens(self, new_tokens, special_tokens=False):
        if new_tokens is None:
            return 0
        for token in new_tokens:
            content = token.content if isinstance(token, AddedToken) else str(token)
            if content not in self.special_tokens:
                raise ValueError(f"Phi3Small does not support adding vocabulary token {content!r}")
        return super()._add_tokens(new_tokens, special_tokens=special_tokens)

    def tokenize(self, text, allowed_special="all", disallowed_special=(), **kwargs):
        if not isinstance(text, str):
            raise ValueError("Phi3Small tokenizer input must be a string")
        ids = self.tokenizer.encode(
            text,
            allowed_special=allowed_special,
            disallowed_special=disallowed_special,
        )
        return [self._convert_id_to_token(token_id) for token_id in ids]

    def _tokenize(self, text, **kwargs):
        return self.tokenize(text, **kwargs)

    def _convert_token_to_id(self, token):
        if isinstance(token, AddedToken):
            token = token.content
        if isinstance(token, str):
            if token in self.special_tokens:
                return self.special_tokens[token]
            token = token.encode("utf-8")
        if isinstance(token, bytes):
            if token in self.mergeable_ranks:
                return self.mergeable_ranks[token]
            raise ValueError(f"Unknown Phi3Small token {token!r}")
        raise ValueError(f"Unknown Phi3Small token {token!r}")

    def _convert_id_to_token(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError(f"Unknown Phi3Small token ID {index!r}")
        if index in self._special_id_to_token:
            return self._special_id_to_token[index]
        if index in self.decoder:
            return self.decoder[index]
        raise ValueError(f"Unknown Phi3Small token ID {index}")

    def convert_tokens_to_string(self, tokens, errors=None):
        payload = bytearray()
        for token in tokens:
            if isinstance(token, bytes):
                payload.extend(token)
            elif isinstance(token, str):
                payload.extend(token.encode("utf-8"))
            else:
                raise ValueError(f"Invalid Phi3Small token {token!r}")
        return bytes(payload).decode("utf-8", errors=errors or self.errors)

    def _decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        tokens = self.convert_ids_to_tokens(token_ids, skip_special_tokens=skip_special_tokens)
        if isinstance(tokens, (str, bytes)):
            tokens = [tokens]
        errors = kwargs.get("errors", self.errors)
        return self.convert_tokens_to_string(tokens, errors=errors)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        directory = Path(save_directory)
        if not directory.is_dir():
            raise ValueError(f"Vocabulary path ({directory}) should be a directory")
        filename = self.vocab_files_names["vocab_file"]
        if filename_prefix:
            filename = f"{filename_prefix}-{filename}"
        destination = directory / filename
        lines = []
        for token, rank in sorted(self.mergeable_ranks.items(), key=lambda item: item[1]):
            lines.append(base64.b64encode(token) + b" " + str(rank).encode("ascii") + b"\n")
        destination.write_bytes(b"".join(lines))
        return (str(destination),)


__all__ = ["Phi3SmallTokenizer"]
