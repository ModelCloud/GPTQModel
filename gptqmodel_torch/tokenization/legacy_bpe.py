# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Word-level BPE for the original CTRL and BlenderBot Small vocabularies."""

import json
import shutil
from functools import lru_cache
from pathlib import Path

import pcre
from transformers.tokenization_python import PythonBackend


_WORDS = pcre.compile(r"\S+\n?")
_BEFORE_PUNCT = str.maketrans(
    {char: " " + char for char in ".,!?()"} | {"'": " ' ", "\n": " __newln__ "}
)


class EndOfWordBPE:
    """Ranked character merges with a distinct right edge for the last character."""

    def __init__(self, merges_file):
        with open(merges_file, encoding="utf-8") as stream:
            rows = (line.split() for line in stream if not line.startswith("#version:"))
            self.ranks = {
                tuple(pair[:2]): rank
                for rank, pair in enumerate(rows)
                if len(pair) >= 2
            }
        self.split = lru_cache(maxsize=16384)(self._split)

    def _split(self, word):
        if not word:
            return ()
        pieces = [*word[:-1], word[-1] + "</w>"]
        while len(pieces) > 1:
            candidates = (
                pair for pair in zip(pieces, pieces[1:]) if pair in self.ranks
            )
            best = min(candidates, key=self.ranks.__getitem__, default=None)
            if best is None:
                break
            merged = []
            i = 0
            while i < len(pieces):
                if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == best:
                    merged.append(best[0] + best[1])
                    i += 2
                else:
                    merged.append(pieces[i])
                    i += 1
            pieces = merged
        pieces[-1] = pieces[-1].removesuffix("</w>")
        return tuple(pieces)


def copy_assets(assets, directory, prefix=None):
    target = Path(directory)
    saved = []
    for name, source in assets.items():
        if source is None:
            continue
        filename = target / (f"{prefix}-{name}" if prefix else name)
        if Path(source).resolve() != filename.resolve():
            shutil.copyfile(source, filename)
        saved.append(str(filename))
    return tuple(saved)


class CTRLTokenizer(PythonBackend):
    vocab_files_names = {"vocab_file": "vocab.json", "merges_file": "merges.txt"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file, merges_file, unk_token="<unk>", **kwargs):
        self.files = {"vocab.json": vocab_file, "merges.txt": merges_file}
        self.encoder = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
        self.decoder = {index: token for token, index in self.encoder.items()}
        self.bpe = EndOfWordBPE(merges_file)
        super().__init__(unk_token=unk_token, **kwargs)

    @property
    def vocab_size(self):
        return len(self.encoder)

    def get_vocab(self):
        return self.encoder | self.added_tokens_encoder

    def _words(self, text):
        return _WORDS.findall(text)

    def _tokenize(self, text, **kwargs):
        result = []
        for word in self._words(text):
            pieces = self.bpe.split(word)
            result.extend(piece + "@@" for piece in pieces[:-1])
            result.append(pieces[-1])
        return result

    def _convert_token_to_id(self, token):
        return self.encoder.get(token, self.encoder[self.unk_token])

    def _convert_id_to_token(self, index):
        return self.decoder.get(index, self.unk_token)

    def convert_tokens_to_string(self, tokens):
        return " ".join(tokens).replace("@@ ", "").strip()

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return copy_assets(self.files, save_directory, filename_prefix)


class BlenderbotSmallTokenizer(CTRLTokenizer):
    def __init__(
        self,
        vocab_file,
        merges_file,
        bos_token="__start__",
        eos_token="__end__",
        pad_token="__null__",
        unk_token="__unk__",
        **kwargs,
    ):
        super().__init__(
            vocab_file,
            merges_file,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            **kwargs,
        )

    def _words(self, text):
        for word in _WORDS.findall(text):
            if word.endswith("'\n"):
                word = word[:-1]
            yield from word.lower().translate(_BEFORE_PUNCT).split()
