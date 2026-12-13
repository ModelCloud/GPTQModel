# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Word-level BPE for the original CTRL and BlenderBot Small vocabularies."""

import json
import shutil
from array import array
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

    def __init__(self, merges_file, *, ranks=None):
        if ranks is None:
            with open(merges_file, encoding="utf-8") as stream:
                rows = (line.split() for line in stream if not line.startswith("#version:"))
                ranks = {
                    tuple(pair[:2]): rank
                    for rank, pair in enumerate(rows)
                    if len(pair) >= 2
                }
        self.ranks = ranks
        self.split = lru_cache(maxsize=16384)(self._split)
        self._native_encoder = None
        self._native_pieces = None
        self._native_checked = False

    def _build_native_encoder(self, encoder_cls):
        known = {chr(byte) for byte in range(128)}
        known.update(f"{chr(byte)}</w>" for byte in range(128))
        rank_by_key = {}
        for (left, right), rank in sorted(self.ranks.items(), key=lambda item: item[1]):
            if not (left.isascii() and right.isascii()):
                continue
            if left not in known or right not in known:
                continue
            if "</w>" in left or ("</w>" in right and not right.endswith("</w>")):
                continue
            merged = left + right
            known.add(merged)
            if merged.endswith("</w>"):
                # ``</w>`` becomes a sentinel byte that ASCII never produces.
                piece = merged[:-4]
                key = piece.encode("ascii") + b"\xff"
            else:
                piece = merged
                key = merged.encode("ascii")
            rank_by_key.setdefault(key, (rank + 1, piece))

        max_rank = max((rank for rank, _ in rank_by_key.values()), default=0)
        for byte in range(128):
            ch = chr(byte)
            # Rank 0 fuses the final character with the word-end sentinel before
            # any learned merge (rank >= 1), matching ``[*word[:-1], word[-1] + "</w>"]``.
            rank_by_key[bytes((byte, 0xFF))] = (0, ch)
            rank_by_key.setdefault(bytes((byte,)), (max_rank + 1 + byte, ch))
        rank_by_key.setdefault(b"\xff", (max_rank + 256, ""))

        blob = bytearray()
        offsets = array("I", [0])
        ranks = array("I")
        token_ids = array("I")
        pieces = []
        for token_id, (key, (rank, piece)) in enumerate(rank_by_key.items()):
            blob += key
            offsets.append(len(blob))
            ranks.append(rank)
            token_ids.append(token_id)
            pieces.append(piece)

        encoder = encoder_cls(r".+", bytes(blob), offsets, ranks, token_ids)
        return encoder, tuple(pieces)

    def _native_kernel(self):
        """The already-loaded native pair-ranked encoder, or ``None``.

        The engine is only used when another tokenizer has already built and
        loaded ``tokenicer._toknicer``. Building it here would add a C compile
        to the first word merge, which costs more than these vocabularies save.
        """

        if not self._native_checked:
            self._native_checked = True
            try:
                from tokenicer.engines import _jit

                backend = getattr(_jit, "_native_backend", None)
                encoder_cls = getattr(backend, "Encoder", None)
                if encoder_cls is not None:
                    self._native_encoder, self._native_pieces = self._build_native_encoder(
                        encoder_cls
                    )
            except Exception:  # pragma: no cover - optional accelerator
                self._native_encoder = None
                self._native_pieces = None
        return self._native_encoder

    def _native_split(self, word):
        encoder = self._native_encoder
        if encoder is None:
            if not self._native_checked:
                encoder = self._native_kernel()
            if encoder is None or not word.isascii():
                return None
        elif not word.isascii():
            return None
        try:
            token_ids = encoder.encode_single_piece(word.encode("ascii") + b"\xff")
        except (KeyError, ValueError):
            return None
        pieces = self._native_pieces
        return tuple(pieces[token_id] for token_id in token_ids)

    def _split(self, word):
        if not word:
            return ()
        native = self._native_split(word)
        if native is not None:
            return native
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


def _load_native_ctrl(vocab_file, merges_file):
    vocab = Path(vocab_file)
    merges = Path(merges_file)
    if vocab.name != "vocab.json" or merges != vocab.with_name("merges.txt"):
        return None
    try:
        from tokenicer import load
    except ImportError:
        return None
    try:
        tokenizer = load(vocab.parent)
    except (OSError, ValueError):
        # Older releases cannot open the legacy asset layout.
        return None
    engine = getattr(tokenizer, "_backend", None)
    if getattr(engine, "_native_decoder", None) is None or getattr(engine, "_native", None) is None:
        return None
    unk = tokenizer.config.get("unk_token")
    if isinstance(unk, dict):
        unk = unk.get("content")
    if unk != "<unk>" or tokenizer.config.get("split_special_tokens"):
        return None
    return tokenizer


class CTRLTokenizer(PythonBackend):
    vocab_files_names = {"vocab_file": "vocab.json", "merges_file": "merges.txt"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file, merges_file, unk_token="<unk>", **kwargs):
        self.files = {"vocab.json": vocab_file, "merges.txt": merges_file}
        self._tokenicer_backend = (
            _load_native_ctrl(vocab_file, merges_file)
            if type(self) is CTRLTokenizer and str(unk_token) == "<unk>"
            else None
        )
        if self._tokenicer_backend is None:
            self._encoder = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
            self._decoder = {index: token for token, index in self._encoder.items()}
            self._legacy_bpe = EndOfWordBPE(merges_file)
        else:
            engine = self._tokenicer_backend._backend
            self._encoder = engine._vocab
            self._decoder = engine._decoder
            self._legacy_bpe = EndOfWordBPE(merges_file, ranks=engine._ranks)
        super().__init__(unk_token=unk_token, **kwargs)

    @property
    def encoder(self):
        # The historical mapping may be edited in place. Once exposed, the
        # provider must consult that live mapping for subsequent operations.
        self._tokenicer_backend = None
        return self._encoder

    @encoder.setter
    def encoder(self, value):
        self._tokenicer_backend = None
        self._encoder = value

    @property
    def decoder(self):
        self._tokenicer_backend = None
        return self._decoder

    @decoder.setter
    def decoder(self, value):
        self._tokenicer_backend = None
        self._decoder = value

    @property
    def bpe(self):
        self._tokenicer_backend = None
        return self._legacy_bpe

    @bpe.setter
    def bpe(self, value):
        self._tokenicer_backend = None
        self._legacy_bpe = value

    @property
    def vocab_size(self):
        return len(self._encoder)

    def get_vocab(self):
        return self._encoder | self.added_tokens_encoder

    def _ordinary_native_backend(self):
        backend = self._tokenicer_backend
        if backend is None or self.unk_token != "<unk>" or self.split_special_tokens:
            return None
        added = self._added_tokens_decoder
        if len(added) != 1:
            return None
        token = added.get(self._encoder["<unk>"])
        if (
            token is not None
            and token.content == "<unk>"
            and token.special
            and not (token.lstrip or token.rstrip or token.single_word)
        ):
            return backend
        return None

    def _encode_plus(self, text, text_pair=None, *args, **kwargs):
        backend = self._ordinary_native_backend()
        if (
            backend is not None
            and isinstance(text, str)
            and (text_pair is None or isinstance(text_pair, str))
            and not args
            and not kwargs.get("sanitize_control_tokens")
            and not kwargs.get("split_special_tokens")
        ):
            # The parent accepts nonempty ID lists as already tokenized inputs,
            # and continues to own padding, truncation, and tensor formatting.
            text = backend.encode(text, special_tokens=False) or text
            if text_pair is not None:
                text_pair = backend.encode(text_pair, special_tokens=False) or text_pair
        return super()._encode_plus(text, text_pair, *args, **kwargs)

    def _decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        backend = self._ordinary_native_backend()
        if backend is None:
            return super()._decode(
                token_ids,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
                **kwargs,
            )
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if skip_special_tokens:
            special_ids = set(self.all_special_ids)
            token_ids = [token_id for token_id in token_ids if token_id not in special_ids]
        text = backend.decode(token_ids)
        clean_up = (
            self.clean_up_tokenization_spaces if clean_up_tokenization_spaces is None else clean_up_tokenization_spaces
        )
        return self.clean_up_tokenization(text) if clean_up else text

    def _words(self, text):
        return _WORDS.findall(text)

    def _tokenize(self, text, **kwargs):
        result = []
        for word in self._words(text):
            pieces = self._legacy_bpe.split(word)
            result.extend(piece + "@@" for piece in pieces[:-1])
            result.append(pieces[-1])
        return result

    def _convert_token_to_id(self, token):
        return self._encoder.get(token, self._encoder[self.unk_token])

    def _convert_id_to_token(self, index):
        return self._decoder.get(index, self.unk_token)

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
