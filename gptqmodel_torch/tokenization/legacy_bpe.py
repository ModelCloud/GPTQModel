# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Word-level BPE for the original CTRL and BlenderBot Small vocabularies."""

import json
import shutil
from pathlib import Path
from threading import Lock

import pcre
from tokenicer.legacy_bpe import EndOfWordBPE, NativeWordBPE, native_bpe_decoder
from transformers.tokenization_python import PythonBackend


_WORDS = pcre.compile(r"\S+\n?")
_BEFORE_PUNCT = str.maketrans(
    {char: " " + char for char in ".,!?()"} | {"'": " ' ", "\n": " __newln__ "}
)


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
            self._legacy_bpe = (
                NativeWordBPE(merges_file, self._encoder)
                if type(self) is BlenderbotSmallTokenizer
                else EndOfWordBPE(merges_file)
            )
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
        if isinstance(self._legacy_bpe, NativeWordBPE):
            # The exposed merge ranks are mutable.
            self._legacy_bpe._native = None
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
        self._joined_decoder = None if type(self) is BlenderbotSmallTokenizer else False
        self._joined_decoder_lock = Lock()
        super().__init__(
            vocab_file,
            merges_file,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            **kwargs,
        )

    def __getstate__(self):
        with self._joined_decoder_lock:
            state = self.__dict__.copy()
        state.pop("_joined_decoder_lock")
        if state["_joined_decoder"] is not False:
            state["_joined_decoder"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._joined_decoder_lock = Lock()

    @CTRLTokenizer.decoder.getter
    def decoder(self):
        with self._joined_decoder_lock:
            self._joined_decoder = False
            return super().decoder

    @decoder.setter
    def decoder(self, value):
        with self._joined_decoder_lock:
            self._joined_decoder = False
            CTRLTokenizer.decoder.fset(self, value)

    def _decode_joined_pieces(self, token_ids, skip_special_tokens):
        decoder = self._joined_decoder
        if (
            decoder is False
            or type(token_ids) not in (list, tuple)
            or len(token_ids) < (32 if decoder is None else 8)
            or any(
                method in self.__dict__
                for method in ("convert_ids_to_tokens", "_convert_id_to_token", "convert_tokens_to_string")
            )
            or any(
                self._decoder.get(token_id) != token.content
                for token_id, token in self._added_tokens_decoder.copy().items()
            )
        ):
            return None
        if decoder is None:
            with self._joined_decoder_lock:
                if self._joined_decoder is None:
                    # Prefix the separator so the complete original decode
                    # can remove continuations before trimming the outer space.
                    self._joined_decoder = native_bpe_decoder(self._decoder, token_prefix=b" ") or False
                decoder = self._joined_decoder
            if decoder is False:
                return None
        if skip_special_tokens:
            special_ids = set(self.all_special_ids)
            token_ids = [token_id for token_id in token_ids if token_id not in special_ids]
        try:
            raw = decoder.decode_str(token_ids)
        except (KeyError, OverflowError, TypeError):
            return None
        return self.convert_tokens_to_string([raw])

    def _decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        text = self._decode_joined_pieces(token_ids, skip_special_tokens)
        if text is None:
            return super()._decode(
                token_ids,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
                **kwargs,
            )
        cleanup = (
            self.clean_up_tokenization_spaces
            if clean_up_tokenization_spaces is None
            else clean_up_tokenization_spaces
        )
        return self.clean_up_tokenization(text) if cleanup else text

    def _words(self, text):
        for word in _WORDS.findall(text):
            if word.endswith("'\n"):
                word = word[:-1]
            yield from word.lower().translate(_BEFORE_PUNCT).split()
