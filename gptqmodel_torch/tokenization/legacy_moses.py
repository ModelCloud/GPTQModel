# Adapted for GPT-QModel from Tokenicer 0.0.30.
# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Moses word tokenization and end-of-word BPE for the released XLM and BioGPT assets."""

import json
import unicodedata
from array import array
from functools import lru_cache
from itertools import chain
from pathlib import Path

from transformers.tokenization_python import PythonBackend

from .legacy_bpe import EndOfWordBPE, copy_assets


@lru_cache(maxsize=64)
def _moses(language):
    try:
        from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer
    except ImportError as error:
        raise ImportError("BioGPT and XLM tokenization require 'sacremoses'.") from error
    return (
        MosesPunctNormalizer(lang=language, pre_replace_unicode_punct=True, post_remove_control_chars=True),
        MosesTokenizer(lang=language),
        MosesDetokenizer(lang=language),
    )


_ROMANIAN = str.maketrans("ȘșŞşȚțŢţĂăÎîÂâ", "SsSsTtTtAaIiAa")


def _native_word_pieces(ranks, vocab):
    try:
        from tokenicer import EngineConfig
        from tokenicer.engines._jit import native
    except ImportError:
        return None
    backend = native(EngineConfig())
    pair_bpe = getattr(backend, "PairBPE", None)
    if pair_bpe is None:
        return None

    # IDs identify BPE spellings independently of the checkpoint vocabulary.
    # This keeps the raw token API and mutable token-to-ID map authoritative.
    symbols = {}
    merges = array("I")
    for left, right in sorted(ranks, key=ranks.__getitem__):
        merges.extend(
            symbols.setdefault(symbol, len(symbols) + 1)
            for symbol in (left, right, left + right)
        )
    suffix = "</w>"
    scalars = {
        char
        for spelling in chain(symbols, vocab)
        if len(char := spelling.removesuffix(suffix)) == 1
        and not 0xD800 <= ord(char) <= 0xDFFF
    }
    characters = array("I")
    for char in sorted(scalars):
        interior = symbols.setdefault(char, len(symbols) + 1)
        final = symbols.setdefault(char + suffix, len(symbols) + 1)
        characters.extend((ord(char), interior, final))

    outputs = array("I", [0, 0])
    spellings = [None]
    for symbol in symbols:
        outputs.extend((len(spellings), len(spellings) + 1))
        spellings.extend((symbol, symbol.removesuffix(suffix)))
    engine = pair_bpe(merges, r"(?s).+", characters, outputs)
    return engine, tuple(spellings)


class _NativeMosesWordBPE(EndOfWordBPE):
    def __init__(self, merges_file, vocab):
        super().__init__(merges_file)
        self._native = _native_word_pieces(self.ranks, vocab)

    def _split(self, word):
        if self._native is not None and word:
            engine, spellings = self._native
            try:
                pieces = engine.encode(word)
            except UnicodeEncodeError:
                pass
            else:
                # Preserve the raw spelling for words with unseen scalars.
                if 0 not in pieces:
                    return tuple(spellings[piece] for piece in pieces)
        return super()._split(word)


class _MosesBPE(PythonBackend):
    vocab_files_names = {"vocab_file": "vocab.json", "merges_file": "merges.txt"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file, merges_file, **kwargs):
        self.files = {"vocab.json": vocab_file, "merges.txt": merges_file}
        self.encoder = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
        self.decoder = {value: word for word, value in self.encoder.items()}
        self._bpe = _NativeMosesWordBPE(merges_file, self.encoder)
        super().__init__(**kwargs)
        self._native_decoder = (
            _native_moses_decoder(self._decoder)
            if type(self) in (BioGptTokenizer, XLMTokenizer)
            else None
        )

    def _pieces(self, words):
        result = []
        for word in words:
            split = self._bpe.split(word)
            if split:
                result.extend(split[:-1])
                result.append(split[-1] + "</w>")
        return result

    @property
    def vocab_size(self):
        return len(self.encoder)

    def get_vocab(self):
        return self.encoder | self.added_tokens_encoder

    def _convert_token_to_id(self, token):
        return self.encoder.get(token, self.encoder[self.unk_token])

    @property
    def decoder(self):
        # Callers may mutate the returned mapping in place.
        self._native_decoder = None
        return self._decoder

    @decoder.setter
    def decoder(self, value):
        self._native_decoder = None
        self._decoder = value

    def _convert_id_to_token(self, index):
        return self._decoder.get(index, self.unk_token)

    def _decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        native = self._native_decoder
        if (
            native is not None
            and type(token_ids) in (list, tuple)
            # Keep the reference lookup for short sequences, where the native
            # setup and added-token checks can cost more than reconstruction.
            and len(token_ids) >= 8
            and "convert_tokens_to_string" not in self.__dict__
            and all(
                self._decoder.get(token_id) == token.content
                for token_id, token in self._added_tokens_decoder.copy().items()
            )
        ):
            selected = token_ids
            if skip_special_tokens:
                special_ids = set(self.all_special_ids)
                selected = [token_id for token_id in token_ids if token_id not in special_ids]
            try:
                raw = native.decode_str(selected)
            except (KeyError, OverflowError, TypeError):
                pass
            else:
                # Apply the original provider’s marker replacement to the
                # complete string, including markers split across token IDs.
                text = self.convert_tokens_to_string([raw])
                cleanup = (
                    self.clean_up_tokenization_spaces
                    if clean_up_tokenization_spaces is None
                    else clean_up_tokenization_spaces
                )
                return self.clean_up_tokenization(text) if cleanup else text
        return super()._decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens).replace("</w>", " ").strip()

    def get_special_tokens_mask(self, token_ids_0, token_ids_1=None, already_has_special_tokens=False):
        if already_has_special_tokens:
            return super().get_special_tokens_mask(token_ids_0, token_ids_1, already_has_special_tokens=True)
        # Mark wrapper positions separately from special-token IDs present in the inputs.
        tagged = self.build_inputs_with_special_tokens(
            [-1] * len(token_ids_0), [-1] * len(token_ids_1) if token_ids_1 is not None else None
        )
        return [int(value != -1) for value in tagged]

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return copy_assets(self.files, save_directory, filename_prefix)


def _native_moses_decoder(decoder):
    try:
        from tokenicer import EngineConfig
        from tokenicer.engines._jit import native
    except ImportError:
        return None
    backend = native(EngineConfig())
    encoder = getattr(backend, "Encoder", None)
    if encoder is None or not decoder:
        return None
    if any(type(token_id) is not int or not 0 <= token_id < 0xFFFFFFFF for token_id in decoder):
        return None
    if max(decoder) >= len(decoder) * 16 + 4096:
        return None

    blob = bytearray()
    offsets = array("I", [0])
    token_ids = array("I")
    try:
        for token_id, token in decoder.items():
            blob.extend(token.encode())
            offsets.append(len(blob))
            token_ids.append(token_id)
    except (UnicodeEncodeError, OverflowError):
        return None
    return encoder(r"(?!)", bytes(blob), offsets, token_ids, token_ids)


class BioGptTokenizer(_MosesBPE):
    def __init__(self, vocab_file, merges_file, unk_token="<unk>", bos_token="<s>", eos_token="</s>",
                 sep_token="</s>", pad_token="<pad>", **kwargs):
        super().__init__(vocab_file, merges_file, unk_token=unk_token, bos_token=bos_token, eos_token=eos_token,
                         sep_token=sep_token, pad_token=pad_token, **kwargs)

    def _tokenize(self, text, bypass_tokenizer=False, **kwargs):
        words = text.split() if bypass_tokenizer else _moses("en")[1].tokenize(text, aggressive_dash_splits=True)
        return self._pieces(words)

    def convert_tokens_to_string(self, tokens):
        words = super().convert_tokens_to_string(tokens).split()
        return _moses("en")[2].detokenize(words)

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        sequence = [self.sep_token_id, *token_ids_0]
        return sequence if token_ids_1 is None else [*sequence, self.sep_token_id, *token_ids_1]

    def create_token_type_ids_from_sequences(self, token_ids_0, token_ids_1=None):
        return [0] * (len(token_ids_0) + 1) + ([1] * (len(token_ids_1) + 1) if token_ids_1 is not None else [])


class XLMTokenizer(_MosesBPE):
    def __init__(self, vocab_file, merges_file, unk_token="<unk>", bos_token="<s>", sep_token="</s>",
                 pad_token="<pad>", cls_token="</s>", mask_token="<special1>", lang2id=None, id2lang=None,
                 do_lowercase_and_remove_accent=True, extra_special_tokens=None, **kwargs):
        additional = kwargs.pop("additional_special_tokens", None)
        if extra_special_tokens is None:
            extra_special_tokens = additional if additional is not None else [f"<special{i}>" for i in range(10)]
        self.lang2id = lang2id
        self.id2lang = id2lang
        self.do_lowercase_and_remove_accent = do_lowercase_and_remove_accent
        self.ja_word_tokenizer = None
        super().__init__(vocab_file, merges_file, unk_token=unk_token, bos_token=bos_token, sep_token=sep_token,
                         pad_token=pad_token, cls_token=cls_token, mask_token=mask_token, lang2id=lang2id,
                         id2lang=id2lang, do_lowercase_and_remove_accent=do_lowercase_and_remove_accent,
                         extra_special_tokens=extra_special_tokens, **kwargs)

    def _tokenize(self, text, lang="en", bypass_tokenizer=False, **kwargs):
        if bypass_tokenizer:
            return self._pieces(text.split())
        normalizer, tokenizer, _ = _moses(lang)
        if lang == "zh":
            import rjieba

            words = normalizer.normalize(" ".join(rjieba.cut(text))).split()
        else:
            text = normalizer.normalize(text)
            if lang == "th":
                from pythainlp.tokenize import word_tokenize

                words = word_tokenize(text)
            elif lang == "ja":
                if self.ja_word_tokenizer is None:
                    import Mykytea

                    self.ja_word_tokenizer = Mykytea.Mykytea(f"-model {Path.home()}/local/share/kytea/model.bin")
                words = self.ja_word_tokenizer.getWS(text)
            else:
                if lang == "ro":
                    text = text.translate(_ROMANIAN)
                words = tokenizer.tokenize(text, escape=False)
        if self.do_lowercase_and_remove_accent:
            normalized = unicodedata.normalize("NFD", " ".join(words).lower())
            words = "".join(char for char in normalized if unicodedata.category(char) != "Mn").split()
        return self._pieces(words)

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        sequence = [self.bos_token_id, *token_ids_0, self.sep_token_id]
        return sequence if token_ids_1 is None else [*sequence, *token_ids_1, self.sep_token_id]

    def create_token_type_ids_from_sequences(self, token_ids_0, token_ids_1=None):
        return [0] * (len(token_ids_0) + 2) + ([1] * (len(token_ids_1) + 1) if token_ids_1 is not None else [])
