# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free tiktoken BPE engine for tokenizer ports.

This is a small port of the encoding/decoding paths of openai/tiktoken (MIT).
It keeps the same merge order, special-token rules, and regex pre-tokenization
as the Rust implementation, using pypcre (PCRE2) for pre-tokenization.  The
result is a drop-in ``Encoding`` class and ``load_tiktoken_bpe`` reader for
Qwen, Kimi, and ChatGLM vocabularies.
"""

from __future__ import annotations

import base64
import hashlib
import os
from functools import lru_cache
from threading import Lock
from typing import AbstractSet, Collection, NamedTuple, Sequence
from urllib.request import urlopen

import pcre

from ._batch import map_batch
from ._jit import kernels
from .config import EngineConfig


def byte_pair_encode(piece: bytes, ranks: dict[bytes, int], *, engine_config: EngineConfig = EngineConfig()) -> list[int]:
    return kernels(engine_config).byte_pair_encode(piece, ranks)


_CACHE_LIMIT = 1 << 18
_CLASS_INTERSECTION = pcre.compile(r"\[(.*?)&&\[\^(.*?)\]\]", pcre.DOTALL)


def read_file(path: str) -> bytes:
    path = os.fspath(path)
    if "://" not in path:
        with open(path, "rb") as file:
            return file.read()
    if path.startswith(("http://", "https://")):
        with urlopen(path, timeout=30) as response:
            return response.read()
    raise ValueError(f"unsupported tiktoken BPE path: {path!r}")


def load_tiktoken_bpe(tiktoken_bpe_file: str, expected_hash: str | None = None) -> dict[bytes, int]:
    """Read a ``base64 token`` + ``rank`` vocabulary, verifying the optional SHA-256."""

    contents = read_file(tiktoken_bpe_file)
    if expected_hash is not None and hashlib.sha256(contents).hexdigest() != expected_hash:
        raise ValueError(
            f"Hash mismatch for data downloaded from {tiktoken_bpe_file} (expected {expected_hash})."
        )
    ranks: dict[bytes, int] = {}
    for line in contents.splitlines():
        if not line:
            continue
        try:
            token, rank = line.split()
            ranks[base64.b64decode(token, validate=True)] = int(rank)
        except Exception as error:
            raise ValueError(f"Error parsing line {line!r} in {tiktoken_bpe_file}") from error
    return ranks


def _translate_rust_class_intersection(pattern: str) -> str:
    """Rewrite Rust-regex ``[A&&[^B]]`` classes for PCRE2.

    PCRE2 (as bundled by PyPcre) does not implement Rust's character-class
    intersection.  ``[A&&[^B]]`` is exactly "one character from A that is not
    in B", which PCRE2 expresses as ``(?:(?!B)[A])``.
    """

    output = []
    index = 0
    while index < len(pattern):
        if pattern[index] == "\\":
            output.append(pattern[index:index + 2])
            index += 2
            continue
        if pattern[index] != "[":
            output.append(pattern[index])
            index += 1
            continue
        depth = 1
        end = index + 1
        while end < len(pattern) and depth:
            if pattern[end] == "\\":
                end += 2
                continue
            if pattern[end] == "[":
                depth += 1
            elif pattern[end] == "]":
                depth -= 1
            end += 1
        character_class = pattern[index:end]
        match = _CLASS_INTERSECTION.fullmatch(character_class)
        if match:
            output.append(f"(?:(?!(?:[{match.group(2)}]))[{match.group(1)}])")
            index = end
            continue
        output.append(character_class)
        index = end
    return "".join(output)


class _LiteralMatch(NamedTuple):
    token: str
    position: int

    def start(self):
        return self.position

    def end(self):
        return self.position + len(self.token)

    def group(self):
        return self.token


class _LargeSpecialVocabulary:
    """Find the earliest, longest literal without compiling a vocabulary-sized pattern."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.lengths = sorted({len(token) for token in tokens}, reverse=True)
        prefix = os.path.commonprefix(list(tokens))
        # A shared prefix skips ordinary text in one PCRE call (e.g. Emu3's "<|").
        starts = {token[0] for token in tokens}
        self.pattern = pcre.compile(pcre.escape(prefix) if prefix else "|".join(pcre.escape(c) for c in starts))

    def search(self, text, pos=0):
        match = self.pattern.search(text, pos)
        while match is not None:
            start = match.start()
            for length in self.lengths:
                if start + length <= len(text):
                    token = text[start:start + length]
                    if token in self.tokens:
                        return _LiteralMatch(token, start)
            match = self.pattern.search(text, start + 1)
        return None


@lru_cache(maxsize=128)
def _special_regex(special_tokens: frozenset[str]):
    if not special_tokens:
        return None
    # Longest first so overlapping specials resolve deterministically.
    parts = [pcre.escape(token) for token in sorted(special_tokens, key=len, reverse=True)]
    try:
        return pcre.compile("|".join(parts))
    except pcre.PcreErrorPatternTooLarge:
        return _LargeSpecialVocabulary(special_tokens)


class Encoding:
    """A dependency-free drop-in for ``tiktoken.Encoding``."""

    def __init__(
        self,
        name: str,
        *,
        pat_str: str,
        mergeable_ranks: dict[bytes, int],
        special_tokens: dict[str, int],
        explicit_n_vocab: int | None = None,
        engine_config: EngineConfig = EngineConfig(),
    ):
        mergeable_ranks = dict(mergeable_ranks)
        special_tokens = dict(special_tokens)
        self._engine_config = engine_config
        backend = kernels(engine_config)
        self._merge = backend.bind_byte_pair_encoder(mergeable_ranks)
        self._append_matches = backend.append_matches
        self._decode_bytes = backend.decode_token_bytes
        self._cache_lock = Lock()
        self.name = name
        self._pat_str = pat_str
        self._mergeable_ranks = mergeable_ranks
        self._special_tokens = special_tokens
        self.max_token_value = max(
            max(mergeable_ranks.values()), max(special_tokens.values(), default=0)
        )
        if explicit_n_vocab:
            assert len(mergeable_ranks) + len(special_tokens) == explicit_n_vocab
            assert self.max_token_value == explicit_n_vocab - 1
        # Kimi's vocabulary uses Rust-style class intersection
        # (``[\p{Lu}&&[^\p{Han}]]``), which is rewritten for PCRE2.
        self._pat = pcre.compile(_translate_rust_class_intersection(pat_str))
        # PyPcre 0.6.6 has a quadratic finditer() path on non-ASCII subjects
        # (fixed in ModelCloud/PyPcre#139).  The tiktoken patterns have no
        # capture groups, so findall() returns the same full-match strings on
        # the fast C path.
        self._findall_full_matches = self._pat.groups == 0
        self._special_token_values = set(special_tokens.values())
        if "" in special_tokens:
            raise ValueError("special token strings must be non-empty")
        self._all_special_tokens = frozenset(special_tokens)
        self._special_regex = _special_regex(self._all_special_tokens)
        prefix = os.path.commonprefix(list(special_tokens))
        self._special_ascii_prefix = prefix if prefix.isascii() else ""
        self._decoder = {value: key for key, value in mergeable_ranks.items()}
        if len(self._decoder) != len(mergeable_ranks):
            raise ValueError(
                "Encoder and decoder must be of equal length; duplicate token indices in encoder?"
            )
        for key, value in reversed(special_tokens.items()):
            self._decoder.setdefault(value, key.encode())
        self._bpe_cache: dict[str, tuple[int, ...]] = {}

    def __repr__(self) -> str:
        return f"<Encoding {self.name!r}>"

    @property
    def n_vocab(self) -> int:
        return self.max_token_value + 1

    @property
    def special_tokens_set(self) -> set[str]:
        return set(self._special_tokens)

    @property
    def eot_token(self) -> int:
        return self._special_tokens["<|endoftext|>"]

    def _encode_ordinary_range(self, text: str, start: int, end: int, output: list[int]) -> None:
        if start >= end:
            return
        if self._findall_full_matches:
            matches = self._pat.findall(text[start:end])
        else:
            matches = (match.group() for match in self._pat.finditer(text[start:end]))
        self._append_matches(matches, output, self._bpe_cache, self._mergeable_ranks,
                             self._merge, self._cache_lock, _CACHE_LIMIT)

    def encode_ordinary(self, text: str) -> list[int]:
        try:
            output: list[int] = []
            self._encode_ordinary_range(text, 0, len(text), output)
            return output
        except UnicodeEncodeError:
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            output = []
            self._encode_ordinary_range(text, 0, len(text), output)
            return output

    def encode_ordinary_batch(self, text: list[str], *, num_threads: int = -1) -> list[list[int]]:
        return map_batch(self.encode_ordinary, text, num_threads, auto_parallel=False)

    def encode_batch(self, text: list[str], *, num_threads: int = -1,
                     allowed_special=frozenset(), disallowed_special="all") -> list[list[int]]:
        def encode_one(item):
            return self.encode(item, allowed_special=allowed_special, disallowed_special=disallowed_special)

        return map_batch(encode_one, text, num_threads, auto_parallel=False)

    def decode_batch(self, batch: Sequence[Sequence[int]], *, errors: str = "replace",
                     num_threads: int = -1) -> list[str]:
        return map_batch(lambda ids: self.decode(ids, errors), batch, num_threads, auto_parallel=True)

    def _raise_disallowed(self, token: str):
        raise ValueError(
            f"Encountered text corresponding to disallowed special token {token!r}.\n"
            "If you want this text to be encoded as a special token, pass it to `allowed_special`, e.g. "
            f"`allowed_special={{{token!r}, ...}}`.\n"
            "If you want this text to be encoded as normal text, disable the check for this token by passing "
            f"`disallowed_special=(enc.special_tokens_set - {{{token!r}}})`.\n"
            "To disable this check for all special tokens, pass `disallowed_special=()`.\n"
        )

    def encode(
        self,
        text: str,
        *,
        allowed_special: str | AbstractSet[str] = frozenset(),
        disallowed_special: str | Collection[str] = "all",
    ) -> list[int]:
        # Surrogate repair cannot introduce an ASCII special-token prefix.
        if disallowed_special == "all" and self._special_ascii_prefix and self._special_ascii_prefix not in text:
            if allowed_special == "all" or isinstance(allowed_special, (set, frozenset)):
                return self.encode_ordinary(text)
        if allowed_special == "all":
            allowed_special = self._all_special_tokens
        if disallowed_special == "all":
            disallowed_special = () if allowed_special is self._all_special_tokens else self._all_special_tokens - allowed_special
        if disallowed_special:
            if not isinstance(disallowed_special, frozenset):
                disallowed_special = frozenset(disallowed_special)
            if disallowed_special:
                pattern = _special_regex(disallowed_special)
                if pattern is not None:
                    try:
                        match = pattern.search(text)
                    except UnicodeEncodeError:
                        text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
                        match = pattern.search(text)
                    if match is not None:
                        self._raise_disallowed(match.group())

        try:
            return self._encode(text, allowed_special)
        except UnicodeEncodeError:
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            return self._encode(text, allowed_special)

    def _encode(self, text: str, allowed_special) -> list[int]:
        output: list[int] = []
        if self._special_regex is None or not allowed_special:
            self._encode_ordinary_range(text, 0, len(text), output)
            return output
        start = 0
        start_find = 0
        size = len(text)
        while True:
            match = self._special_regex.search(text, start_find)
            while match is not None and match.group() not in allowed_special:
                start_find = match.start() + 1
                match = self._special_regex.search(text, start_find)
            end = size if match is None else match.start()
            self._encode_ordinary_range(text, start, end, output)
            if match is None:
                break
            output.append(self._special_tokens[match.group()])
            start = match.end()
            start_find = start
        return output

    def encode_single_token(self, text_or_bytes: str | bytes) -> int:
        if isinstance(text_or_bytes, str):
            text_or_bytes = text_or_bytes.encode("utf-8")
        token = self._mergeable_ranks.get(text_or_bytes)
        if token is not None:
            return token
        try:
            special = text_or_bytes.decode("utf-8")
        except UnicodeDecodeError:
            special = None
        if special is not None and special in self._special_tokens:
            return self._special_tokens[special]
        raise KeyError(text_or_bytes)

    def encode_single_piece(self, text_or_bytes: str | bytes) -> list[int]:
        if isinstance(text_or_bytes, str):
            text_or_bytes = text_or_bytes.encode("utf-8")
        token = self._mergeable_ranks.get(text_or_bytes)
        if token is not None:
            return [token]
        return self._merge(text_or_bytes, self._mergeable_ranks)

    def decode_bytes(self, tokens: Sequence[int]) -> bytes:
        return self._decode_bytes(tokens, self._decoder)

    def decode(self, tokens: Sequence[int], errors: str = "replace") -> str:
        return self.decode_bytes(tokens).decode("utf-8", errors=errors)

    def decode_single_token_bytes(self, token: int) -> bytes:
        return self._decoder[token]

    def decode_tokens_bytes(self, tokens: Sequence[int]) -> list[bytes]:
        return [self.decode_single_token_bytes(token) for token in tokens]

    def token_byte_values(self) -> list[bytes]:
        return sorted(self._mergeable_ranks)

    def is_special_token(self, token: int) -> bool:
        return token in self._special_token_values

    def __getstate__(self):
        return {
            "name": self.name,
            "pat_str": self._pat_str,
            "engine_config": self._engine_config,
            "mergeable_ranks": self._mergeable_ranks.copy(),
            "special_tokens": self._special_tokens.copy(),
        }

    def __setstate__(self, state):
        self.__init__(**state)


__all__ = ["Encoding", "byte_pair_encode", "load_tiktoken_bpe", "read_file"]
