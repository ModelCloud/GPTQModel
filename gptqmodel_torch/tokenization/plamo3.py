# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unigram tokenization for PLaMo 3 JSONL vocabularies."""

import json
import math
from pathlib import Path

import pcre

from ..runtime.tokenization import PythonBackend
from .special_tokens import SentencePieceSpecialTokensMixin


_BYTE_FALLBACK_SCORE = -10_000_000


class _Prefix:
    __slots__ = ("children", "piece")

    def __init__(self):
        self.children = {}
        self.piece = None


def _split_at_matches(text, pattern):
    """Yield the matched runs and the text between them as separate spans."""
    start = 0
    for match in pattern.finditer(text):
        left, right = match.span()
        if left > start:
            yield text[start:left]
        yield text[left:right]
        start = right
    if start < len(text):
        yield text[start:]


class _Unigram:
    def __init__(self, vocabulary, space_threshold, repeat_threshold):
        self.root = _Prefix()
        self.byte_ids = [None] * 256
        self.byte_values = {}
        for token_id, (text, score, *fields) in enumerate(vocabulary):
            if fields and fields[0] == "BYTE":
                if len(text) != 6 or not text.startswith("<0x") or not text.endswith(">"):
                    raise ValueError(f"Invalid PLaMo 3 byte token {text!r}")
                value = int(text[3:5], 16)
                self.byte_ids[value] = token_id
                self.byte_values[text] = bytes([value])
            elif math.isfinite(score):
                prefix = self.root
                for character in text:
                    if character not in prefix.children:
                        prefix.children[character] = _Prefix()
                    prefix = prefix.children[character]
                prefix.piece = (token_id, round(score * 10_000))
        if None in self.byte_ids:
            raise ValueError("PLaMo 3 tokenizer requires all 256 byte tokens")

        self.control_runs = pcre.compile(r"<\|plamo:[^|\s]{0,64}\|>")
        runs = []
        if repeat_threshold is not None:
            runs.append(rf"(.)\1{{{repeat_threshold - 1},}}")
        if space_threshold is not None:
            runs.append(" " + f"{{{space_threshold},}}")
        self.repeated_runs = pcre.compile("|".join(runs)) if runs else None

    def _best_path(self, text):
        """Score suffixes first so each choice includes the best remaining segmentation."""
        length = len(text)
        totals = [0] * (length + 1)
        steps = [None] * length
        for start in range(length - 1, -1, -1):
            totals[start] = totals[start + 1] + _BYTE_FALLBACK_SCORE
            prefix = self.root
            for end in range(start, length):
                prefix = prefix.children.get(text[end])
                if prefix is None:
                    break
                if prefix.piece is None:
                    continue
                token_id, score = prefix.piece
                candidate = score + totals[end + 1]
                # Matches arrive in length order. A tie favors the longer piece.
                if candidate >= totals[start]:
                    totals[start] = candidate
                    steps[start] = (end + 1, token_id)

        start = 0
        while start < length:
            step = steps[start]
            if step is None:
                yield from (self.byte_ids[value] for value in text[start].encode("utf-8"))
                start += 1
            else:
                start, token_id = step
                yield token_id

    def encode(self, text):
        for span in _split_at_matches(text, self.control_runs):
            runs = (span,) if self.repeated_runs is None else _split_at_matches(span, self.repeated_runs)
            for run in runs:
                yield from self._best_path(run)


class Plamo3Tokenizer(SentencePieceSpecialTokensMixin, PythonBackend):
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
        add_bos_token=False,
        add_eos_token=False,
        **kwargs,
    ):
        self.vocab_file = vocab_file
        with open(vocab_file, encoding="utf-8") as handle:
            self.data = [json.loads(line) for line in handle]
        self.vocab = {row[0]: index for index, row in enumerate(self.data)}
        self.break_around_consecutive_spaces_threshold = break_around_consecutive_spaces_threshold
        self.break_around_repeated_chars_threshold = break_around_repeated_chars_threshold
        self.add_bos_token = add_bos_token
        self.add_eos_token = add_eos_token
        self._build_unigram()
        super().__init__(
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

    def _build_unigram(self):
        self._unigram = _Unigram(
            self.data, self.break_around_consecutive_spaces_threshold, self.break_around_repeated_chars_threshold
        )

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key != "_unigram"}

    def __setstate__(self, state):
        vars(self).update(state)
        self._build_unigram()

    @property
    def vocab_size(self):
        return len(self.data)

    def token_to_score(self, token):
        token_id = self.vocab.get(token)
        return None if token_id is None else self.data[token_id][1]

    def get_vocab(self):
        return {**self.vocab, **self.added_tokens_encoder}

    def convert_tokens_to_string(self, tokens):
        pieces = []
        for token in tokens:
            value = self._unigram.byte_values.get(token)
            pieces.append(token.encode("utf-8") if value is None else value)
        return b"".join(pieces).decode("utf-8", errors="replace")

    def _tokenize(self, text, **kwargs):
        return [self.data[token_id][0] for token_id in self._unigram.encode(text)]

    def _convert_token_to_id(self, token):
        return self.vocab.get(token, 0)

    def _convert_id_to_token(self, index):
        return self.data[index][0]

    def _save_pretrained(self, save_directory, file_names, legacy_format=None, filename_prefix=None):
        saved_files = super()._save_pretrained(
            save_directory, file_names, legacy_format=legacy_format, filename_prefix=filename_prefix,
        )
        # The base writer omits these flags. This vocabulary has no postprocessor to store them.
        config_path = Path(file_names[0])
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["add_bos_token"] = self.add_bos_token
        config["add_eos_token"] = self.add_eos_token
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        return saved_files

    def save_vocabulary(self, save_directory, filename_prefix=None):
        directory = Path(save_directory)
        if not directory.is_dir():
            raise ValueError(f"Vocabulary path ({directory}) should be a directory")
        filename = self.vocab_files_names["vocab_file"]
        if filename_prefix:
            filename = f"{filename_prefix}-{filename}"
        destination = directory / filename
        if not destination.is_file() or destination.resolve() != Path(self.vocab_file).resolve():
            with destination.open("w", encoding="utf-8") as handle:
                for row in self.data:
                    print(json.dumps(row, ensure_ascii=False), file=handle)
        return (str(destination),)


__all__ = ["Plamo3Tokenizer"]
