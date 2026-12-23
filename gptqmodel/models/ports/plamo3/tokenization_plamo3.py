# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PLaMo 3 suffix-trie unigram tokenizer with byte fallback."""

import json
import math
import os
from shutil import copyfile

import numpy as np
import pcre

from ..runtime import PythonBackend


_INVALID_SCORE = -20000000
_UNKNOWN_SCORE = -10000000
_BOUNDARY_CHAR = "\uee00"
_PIECE_LENGTH = 0
_TOKEN_ID = 1
_SCORE = 2
_PIECE_ID = 3
_PATH_LENGTH = 0
_PATH_TOKEN_ID = 1
_PATH_TOKEN_COUNT = 2


class _SuffixTrie:
    """Suffix-trie table and backward dynamic program for token scoring."""

    def __init__(
        self,
        rows,
        *,
        break_spaces_threshold=None,
        break_repeated_chars_threshold=None,
    ):
        self.tokens = []
        self.byte_tokens = np.zeros(256, dtype=np.int32)
        self.token_to_id = {}
        self.suffix_to_id = {}
        self.transitions = {}
        self.special_pattern = pcre.compile(r"(<\|plamo:[^|\s]{,64}\|>)")
        patterns = []
        if break_repeated_chars_threshold is not None:
            patterns.append(rf"(.)\2{{{break_repeated_chars_threshold - 1},}}")
        if break_spaces_threshold is not None:
            patterns.append(rf" {{{break_spaces_threshold},}}")
        self.break_pattern = pcre.compile(rf"({'|'.join(patterns)})") if patterns else None
        self._build(rows)

    def _build(self, rows):
        suffix_scores = {}
        boundary_id = len(rows)
        for token_id, row in list(enumerate(rows)) + [(boundary_id, [_BOUNDARY_CHAR, 0, "CONTROL"])]:
            token = str(row[0])
            self.tokens.append(token)
            self.token_to_id[token] = token_id
            if len(row) > 2 and row[2] == "BYTE":
                self.byte_tokens[int(token[3:5], 16)] = token_id
                continue
            suffix_scores[token] = float(row[1])
            for start in range(1, len(token)):
                suffix_scores.setdefault(token[start:], math.nan)
        if np.any(self.byte_tokens <= 0):
            raise ValueError("PLaMo3 tokenizer requires all 256 byte tokens")
        self.boundary_id = boundary_id

        suffixes = list(suffix_scores)
        suffixes.append("")
        suffixes.sort(key=lambda value: value[::-1])
        cursor = 0
        for suffix in suffixes:
            self.suffix_to_id[suffix] = cursor
            if suffix:
                self.transitions[(ord(suffix[0]) << 32) | self.suffix_to_id[suffix[1:]]] = cursor
            cursor += 1 + sum(suffix[:length] in suffix_scores for length in range(1, len(suffix) + 1))

        self.table = np.zeros((cursor, 4), dtype=np.int32)
        row = 0
        for suffix in suffixes:
            for length in range(len(suffix), 0, -1):
                piece = suffix[:length]
                if piece not in suffix_scores:
                    continue
                score = suffix_scores[piece]
                self.table[row, _PIECE_LENGTH] = length
                self.table[row, _TOKEN_ID] = self.token_to_id.get(piece, -1)
                self.table[row, _SCORE] = (
                    round(score * 1e4) if math.isfinite(score) else _INVALID_SCORE
                )
                self.table[row, _PIECE_ID] = self.suffix_to_id[piece]
                row += 1
            self.table[row, _PIECE_LENGTH] = 1
            self.table[row, _TOKEN_ID] = -1
            self.table[row, _SCORE] = _UNKNOWN_SCORE
            row += 1
        if row != cursor:
            raise RuntimeError("PLaMo3 suffix table construction mismatch")

    def _preprocess(self, text):
        if self.special_pattern is not None:
            text = self.special_pattern.sub(
                lambda match: _BOUNDARY_CHAR + match.group(0) + _BOUNDARY_CHAR, text
            )
        if self.break_pattern is not None:
            text = self.break_pattern.sub(
                lambda match: _BOUNDARY_CHAR + match.group(0) + _BOUNDARY_CHAR, text
            )
        return text

    def encode_ids(self, text):
        text = self._preprocess(text)
        data = np.frombuffer(text.encode("utf-32"), dtype=np.int32)[1:]
        length = len(data)
        if length == 0:
            return np.zeros(0, dtype=np.int32)
        table = self.table
        rows = len(table)
        scores = np.full(length + 1, 2**60, dtype=np.int64)
        scores[-1] = 0
        path = np.zeros((length + 1, 3), dtype=np.int32)
        suffix_id = 0
        for index in range(length - 1, -1, -1):
            codepoint = int(data[index])
            for row in range(suffix_id, rows):
                suffix_id = self.transitions.get(
                    (codepoint << 32) | int(table[row, _PIECE_ID]), 0
                )
                if suffix_id > 0 or table[row, _SCORE] == _UNKNOWN_SCORE:
                    break
            for row in range(suffix_id, rows):
                score = int(table[row, _SCORE])
                if score > _INVALID_SCORE:
                    piece_length = int(table[row, _PIECE_LENGTH])
                    candidate = int(scores[index + piece_length]) - score
                    if candidate < scores[index]:
                        scores[index] = candidate
                        path[index, _PATH_LENGTH] = piece_length
                        path[index, _PATH_TOKEN_ID] = table[row, _TOKEN_ID]
                        count = int(path[index + piece_length, _PATH_TOKEN_COUNT]) + 1
                        if score == _UNKNOWN_SCORE:
                            count += (
                                (codepoint >= 0x80)
                                + (codepoint >= 0x800)
                                + (codepoint >= 0x10000)
                            )
                        path[index, _PATH_TOKEN_COUNT] = count
                if score == _UNKNOWN_SCORE:
                    break
        token_ids = np.zeros(int(path[0, _PATH_TOKEN_COUNT]), dtype=np.int32)
        position = 0
        written = 0
        while position < length:
            token_id = int(path[position, _PATH_TOKEN_ID])
            if token_id >= 0:
                if token_id != self.boundary_id:
                    token_ids[written] = token_id
                    written += 1
            else:
                codepoint = int(data[position])
                byte_count = (
                    1
                    + (codepoint >= 0x80)
                    + (codepoint >= 0x800)
                    + (codepoint >= 0x10000)
                )
                for index in range(byte_count):
                    lead = (
                        codepoint
                        if byte_count == 1
                        else (0xF00 >> byte_count) & 0xFF
                        if index == 0
                        else 0x80
                    )
                    byte = lead | ((codepoint >> (byte_count - index - 1) * 6) & 0x3F)
                    token_ids[written] = int(self.byte_tokens[byte])
                    written += 1
            position += int(path[position, _PATH_LENGTH])
        return token_ids[:written]

    def encode_tokens(self, text):
        return [self.tokens[int(token_id)] for token_id in self.encode_ids(text)]


class Plamo3Tokenizer(PythonBackend):
    vocab_files_names = {"vocab_file": "tokenizer.jsonl"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file,
        unk_token="<|plamo:unk|>",
        bos_token="<|plamo:bos|>",
        eos_token="<|plamo:eos|>",
        pad_token="<|plamo:pad|>",
        cls_token=None,
        sep_token=None,
        mask_token=None,
        clean_up_tokenization_spaces=False,
        break_around_consecutive_spaces_threshold=None,
        break_around_repeated_chars_threshold=None,
        **kwargs,
    ):
        if "add_bos_token" not in kwargs:
            kwargs["add_bos_token"] = False
        if "add_eos_token" not in kwargs:
            kwargs["add_eos_token"] = False
        self.break_around_consecutive_spaces_threshold = break_around_consecutive_spaces_threshold
        self.break_around_repeated_chars_threshold = break_around_repeated_chars_threshold
        with open(vocab_file, encoding="utf-8") as handle:
            self.data = [json.loads(line) for line in handle]
        self.vocab = {row[0]: index for index, row in enumerate(self.data)}
        self._trie = _SuffixTrie(
            self.data,
            break_spaces_threshold=break_around_consecutive_spaces_threshold,
            break_repeated_chars_threshold=break_around_repeated_chars_threshold,
        )
        self.vocab_file = vocab_file
        self.add_bos_token = kwargs["add_bos_token"]
        self.add_eos_token = kwargs["add_eos_token"]
        super().__init__(
            vocab_file=vocab_file,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            cls_token=cls_token,
            sep_token=sep_token,
            mask_token=mask_token,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            break_around_consecutive_spaces_threshold=break_around_consecutive_spaces_threshold,
            break_around_repeated_chars_threshold=break_around_repeated_chars_threshold,
            **kwargs,
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_trie"] = None
        return state

    def __setstate__(self, state):
        self.__dict__ = state
        self._trie = _SuffixTrie(
            self.data,
            break_spaces_threshold=self.break_around_consecutive_spaces_threshold,
            break_repeated_chars_threshold=self.break_around_repeated_chars_threshold,
        )

    @property
    def vocab_size(self):
        return len(self.data)

    def token_to_score(self, token):
        token_id = self.vocab.get(token)
        return None if token_id is None else self.data[token_id][1]

    def get_vocab(self):
        vocab = self.vocab.copy()
        vocab.update(self.added_tokens_encoder)
        return vocab

    def convert_tokens_to_string(self, tokens):
        pieces = [
            bytes([int(token[3:5], 16)]) if token.startswith("<0x") else token.encode("utf-8")
            for token in tokens
        ]
        return b"".join(pieces).decode("utf-8", errors="replace")

    def _tokenize(self, text, **kwargs):
        return self._trie.encode_tokens(text)

    def _convert_token_to_id(self, token):
        return self.vocab.get(token, 0)

    def _convert_id_to_token(self, index):
        return self.data[index][0]

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        bos = [self.bos_token_id] if self.add_bos_token else []
        eos = [self.eos_token_id] if self.add_eos_token else []
        output = bos + token_ids_0 + eos
        if token_ids_1 is not None:
            output = output + bos + token_ids_1 + eos
        return output

    def get_special_tokens_mask(self, token_ids_0, token_ids_1=None, already_has_special_tokens=False):
        if already_has_special_tokens:
            return super().get_special_tokens_mask(token_ids_0, token_ids_1, already_has_special_tokens=True)
        bos = [1] if self.add_bos_token else []
        eos = [1] if self.add_eos_token else []
        mask = bos + [0] * len(token_ids_0) + eos
        if token_ids_1 is not None:
            mask += bos + [0] * len(token_ids_1) + eos
        return mask

    def create_token_type_ids_from_sequences(self, token_ids_0, token_ids_1=None):
        first = len(token_ids_0) + int(self.add_bos_token) + int(self.add_eos_token)
        if token_ids_1 is None:
            return [0] * first
        second = len(token_ids_1) + int(self.add_bos_token) + int(self.add_eos_token)
        return [0] * first + [1] * second

    def _save_pretrained(self, save_directory, file_names, legacy_format=None, filename_prefix=None):
        saved_files = super()._save_pretrained(
            save_directory,
            file_names=file_names,
            legacy_format=legacy_format,
            filename_prefix=filename_prefix,
        )
        config_file = file_names[0]
        with open(config_file, encoding="utf-8") as handle:
            tokenizer_config = json.load(handle)
        tokenizer_config.update(
            add_bos_token=self.add_bos_token, add_eos_token=self.add_eos_token
        )
        with open(config_file, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(tokenizer_config, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        return saved_files

    def save_vocabulary(self, save_directory, filename_prefix=None):
        if not os.path.isdir(save_directory):
            raise ValueError(f"Vocabulary path ({save_directory}) should be a directory")
        output = os.path.join(
            save_directory,
            (filename_prefix + "-" if filename_prefix else "") + self.vocab_files_names["vocab_file"],
        )
        if os.path.abspath(self.vocab_file) != os.path.abspath(output) and os.path.isfile(self.vocab_file):
            copyfile(self.vocab_file, output)
        elif not os.path.isfile(self.vocab_file):
            with open(output, "w", encoding="utf-8") as handle:
                for row in self.data:
                    print(json.dumps(row, ensure_ascii=False), file=handle)
        return (output,)


__all__ = ["Plamo3Tokenizer"]
