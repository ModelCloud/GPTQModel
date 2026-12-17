# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original Marian, PLBART, and M2M100 assets backed by the package SentencePiece engine."""

import json
import os
from contextvars import ContextVar
from pathlib import Path
from shutil import copyfile

from tokenicer.legacy_sentencepiece import (
    literal_decode_spellings,
    literal_decode_tokens,
    literal_piece_ids,
    literal_piece_types,
    literal_token_ids,
)
from tokenicer.legacy_translation import (
    normalize_language_code,
    split_language_prefix,
)
from tokenicer.local_asset import copy_assets

from ._framework import PythonBackend
from .engines import SentencePieceProcessor


class _TranslationTokenizer(PythonBackend):
    model_input_names = ["input_ids", "attention_mask"]

    def _switch_to_input_mode(self):
        self._target.set(False)

    def _switch_to_target_mode(self):
        self._target.set(True)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return copy_assets(self.files, save_directory, filename_prefix)

    def _decode(
        self,
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=None,
        **kwargs,
    ):
        if type(self) in (MarianTokenizer, PLBartTokenizer) and type(token_ids) is list:
            skipped = set(self.all_special_ids) if skip_special_tokens else ()
            added = self._added_tokens_decoder
            ordinary = literal_token_ids(
                token_ids, skip_ids=skipped, blocked_ids=added
            )
            if ordinary is not None:
                text = self._decode_ordinary_ids(ordinary)
                if text is not None:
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


class MarianTokenizer(_TranslationTokenizer):
    vocab_files_names = {
        "source_spm": "source.spm",
        "target_spm": "target.spm",
        "vocab": "vocab.json",
        "target_vocab_file": "target_vocab.json",
    }

    def __init__(
        self,
        source_spm,
        target_spm,
        vocab,
        target_vocab_file=None,
        separate_vocabs=False,
        unk_token="<unk>",
        eos_token="</s>",
        pad_token="<pad>",
        sp_model_kwargs=None,
        **kwargs,
    ):
        self.files = {
            "source.spm": source_spm,
            "target.spm": target_spm,
            "vocab.json": vocab,
            "target_vocab.json": target_vocab_file if separate_vocabs else None,
        }
        self.spms = tuple(
            SentencePieceProcessor(file, **(sp_model_kwargs or {}))
            for file in (source_spm, target_spm)
        )
        self.source_vocab = json.loads(Path(vocab).read_text(encoding="utf-8"))
        self.target_vocab = (
            json.loads(Path(target_vocab_file).read_text(encoding="utf-8"))
            if separate_vocabs
            else self.source_vocab
        )
        self.by_id = {index: token for token, index in self.target_vocab.items()}
        self._target = ContextVar("marian_target", default=False)
        super().__init__(
            unk_token=unk_token,
            eos_token=eos_token,
            pad_token=pad_token,
            separate_vocabs=separate_vocabs,
            sp_model_kwargs=sp_model_kwargs or {},
            **kwargs,
        )
        vocabulary_pieces = {piece: piece for piece in self.by_id.values()}
        decode_piece_ids = []
        for processor in self.spms:
            # Reuse the output vocabulary's spellings in the lookup table.
            raw, table = literal_piece_ids(processor, vocabulary_pieces)
            decode_piece_ids.append((raw, table))
        self._decode_piece_ids = tuple(decode_piece_ids)

    def _decode_ordinary_ids(self, token_ids):
        tokens = list(map(self.by_id.get, token_ids))
        special = set(self.all_special_tokens)
        if None in tokens or not special.isdisjoint(tokens):
            return None
        for processor, (raw, table) in zip(self.spms, self._decode_piece_ids):
            text = literal_decode_spellings(processor, raw, table, tokens)
            if text is not None:
                return text
        return None

    @property
    def vocab_size(self):
        return len(self.source_vocab)

    def get_vocab(self):
        return self.source_vocab | self.added_tokens_encoder

    def _tokenize(self, text, **kwargs):
        prefix, text = split_language_prefix(text)
        head = [prefix] if prefix else []
        return head + self.spms[int(self._target.get())].encode(text, out_type=str)

    def _convert_token_to_id(self, token):
        vocab = self.target_vocab if self._target.get() else self.source_vocab
        return vocab.get(token, vocab[self.unk_token])

    def _convert_id_to_token(self, index):
        return self.by_id.get(index, self.unk_token)

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        return [*token_ids_0, *(token_ids_1 or []), self.eos_token_id]

    def get_special_tokens_mask(
        self, token_ids_0, token_ids_1=None, already_has_special_tokens=False
    ):
        if already_has_special_tokens:
            return [
                int(token in self.all_special_ids and token != self.unk_token_id)
                for token in token_ids_0
            ]
        return [0] * (len(token_ids_0) + len(token_ids_1 or [])) + [1]

    def convert_tokens_to_string(self, tokens):
        output, ordinary = [], []
        special = set(self.all_special_tokens)
        for token in tokens:
            if token in special:
                output.extend(
                    ("".join(ordinary).replace("▁", " ").lstrip(), token, " ")
                )
                ordinary.clear()
            else:
                ordinary.append(token)
        output.append("".join(ordinary).replace("▁", " ").lstrip())
        return "".join(output).strip()


class PLBartTokenizer(_TranslationTokenizer):
    vocab_files_names = {"vocab_file": "sentencepiece.bpe.model"}
    _supported = {
        "base": ("java", "python", "en_XX"),
        "multi": ("java", "python", "en_XX", "javascript", "php", "ruby", "go"),
    }

    def __init__(
        self,
        vocab_file,
        src_lang=None,
        tgt_lang=None,
        language_codes="base",
        sp_model_kwargs=None,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        mask_token="<mask>",
        **kwargs,
    ):
        self.files = {"sentencepiece.bpe.model": vocab_file}
        self.processor = SentencePieceProcessor(vocab_file, **(sp_model_kwargs or {}))
        if src_lang is None and language_codes == "multi":
            src_lang = "en_XX"
        self.src_lang = normalize_language_code(src_lang)
        self.tgt_lang = normalize_language_code(tgt_lang)
        self._target = ContextVar("plbart_target", default=False)
        self.prefix_tokens = []
        self.special_ids = {
            str(bos_token): 0,
            str(pad_token): 1,
            str(eos_token): 2,
            str(unk_token): 3,
        }
        self.lang_tokens = [
            "__" + lang + "__" for lang in self._supported[language_codes]
        ]
        self.lang_code_to_id = {
            tok: i
            for i, tok in enumerate(self.lang_tokens, self.processor.GetPieceSize() + 1)
        }
        self.id_to_lang_code = {
            index: code for code, index in self.lang_code_to_id.items()
        }
        self.special_ids.update(self.lang_code_to_id)
        if language_codes == "base":
            self.special_ids[str(mask_token)] = (
                self.processor.GetPieceSize() + 1 + len(self.lang_tokens)
            )
        self.by_id = {index: token for token, index in self.special_ids.items()}
        kwargs.setdefault("additional_special_tokens", self.lang_tokens)
        kwargs.setdefault("clean_up_tokenization_spaces", True)
        kwargs.setdefault("cls_token", bos_token)
        kwargs.setdefault("sep_token", eos_token)
        kwargs.setdefault("special_tokens_pattern", "prefix_suffix")
        kwargs.setdefault("token_type_ids_pattern", "all_zeros")
        super().__init__(
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            language_codes=language_codes,
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            mask_token=mask_token,
            sp_model_kwargs=sp_model_kwargs or {},
            **kwargs,
        )

        if language_codes == "multi":
            # This release recognizes the mask spelling but maps it to its unknown id.
            mask_id = self._added_tokens_encoder.pop(str(mask_token), None)
            if mask_id is not None:
                self._added_tokens_decoder.pop(mask_id, None)
                self._update_total_vocab_size()
        self._decode_piece_types = literal_piece_types(self.processor)

    def _decode_ordinary_ids(self, token_ids):
        raw, ordinary = self._decode_piece_types
        return literal_decode_tokens(
            self.processor,
            raw,
            ordinary,
            token_ids,
            blocked_ids=self.by_id,
            offset=1,
        )

    @property
    def suffix_tokens(self):
        lang = self.tgt_lang if self._target.get() else self.src_lang
        if not lang:
            return [self.eos_token_id]
        code = normalize_language_code(lang)
        return [self.eos_token_id, self.special_ids[code]]

    @property
    def vocab_size(self):
        return max(self.special_ids.values()) + 1

    def get_vocab(self):
        return {
            self._convert_id_to_token(i): i for i in range(self.vocab_size)
        } | self.added_tokens_encoder

    def _tokenize(self, text, **kwargs):
        return self.processor.encode(text, out_type=str)

    def _convert_token_to_id(self, token):
        if token in self.special_ids:
            return self.special_ids[token]
        index = self.processor.PieceToId(token)
        return index + 1 if index else 3

    def _convert_id_to_token(self, index):
        if index in self.by_id:
            return self.by_id[index]
        return self.processor.IdToPiece(index - 1)

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens).replace("▁", " ").strip()


M2M100_VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.json",
    "spm_file": "sentencepiece.bpe.model",
    "tokenizer_config_file": "tokenizer_config.json",
}

M2M100_LANGUAGE_CODES = {
    "m2m100": [
        "af", "am", "ar", "ast", "az", "ba", "be", "bg", "bn", "br", "bs", "ca",
        "ceb", "cs", "cy", "da", "de", "el", "en", "es", "et", "fa", "ff", "fi",
        "fr", "fy", "ga", "gd", "gl", "gu", "ha", "he", "hi", "hr", "ht", "hu",
        "hy", "id", "ig", "ilo", "is", "it", "ja", "jv", "ka", "kk", "km", "kn",
        "ko", "lb", "lg", "ln", "lo", "lt", "lv", "mg", "mk", "ml", "mn", "mr",
        "ms", "my", "ne", "nl", "no", "ns", "oc", "or", "pa", "pl", "ps", "pt",
        "ro", "ru", "sd", "si", "sk", "sl", "so", "sq", "sr", "ss", "su", "sv",
        "sw", "ta", "th", "tl", "tn", "tr", "uk", "ur", "uz", "vi", "wo", "xh",
        "yi", "yo", "zh", "zu",
    ],
    "wmt21": ["en", "ha", "is", "ja", "cs", "ru", "zh", "de"],
}


def _load_m2m100_spm(path, sp_model_kwargs):
    processor = SentencePieceProcessor(**(sp_model_kwargs or {}))
    processor.Load(str(path))
    return processor


class M2M100Tokenizer(PythonBackend):
    vocab_files_names = M2M100_VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]

    prefix_tokens: list[int] = []
    suffix_tokens: list[int] = []

    def __init__(
        self,
        vocab_file,
        spm_file,
        src_lang=None,
        tgt_lang=None,
        bos_token="<s>",
        eos_token="</s>",
        sep_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        language_codes="m2m100",
        sp_model_kwargs=None,
        num_madeup_words=8,
        **kwargs,
    ):
        self.sp_model_kwargs = {} if sp_model_kwargs is None else sp_model_kwargs
        self.language_codes = language_codes
        fairseq_language_code = M2M100_LANGUAGE_CODES[language_codes]
        self.lang_code_to_token = {
            lang_code: f"__{lang_code}__" for lang_code in fairseq_language_code
        }

        additional_special_tokens = kwargs.pop("additional_special_tokens", [])
        for lang_code in fairseq_language_code:
            token = self.get_lang_token(lang_code)
            if (
                token not in additional_special_tokens
                and lang_code not in str(token) not in self.added_tokens_encoder
            ):
                additional_special_tokens.append(token)

        self.vocab_file = vocab_file
        self.encoder = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
        self.decoder = {value: key for key, value in self.encoder.items()}
        self.spm_file = spm_file
        self.sp_model = _load_m2m100_spm(spm_file, self.sp_model_kwargs)

        self.encoder_size = len(self.encoder)

        self.lang_token_to_id = {
            self.get_lang_token(lang_code): self.encoder_size + index
            for index, lang_code in enumerate(fairseq_language_code)
        }
        self.lang_code_to_id = {
            lang_code: self.encoder_size + index
            for index, lang_code in enumerate(fairseq_language_code)
        }
        self.id_to_lang_token = {
            value: key for key, value in self.lang_token_to_id.items()
        }

        self._src_lang = src_lang if src_lang is not None else "en"
        self.tgt_lang = tgt_lang
        self.cur_lang_id = self.get_lang_id(self._src_lang)

        self.num_madeup_words = num_madeup_words

        super().__init__(
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            bos_token=bos_token,
            eos_token=eos_token,
            sep_token=sep_token,
            unk_token=unk_token,
            pad_token=pad_token,
            language_codes=language_codes,
            sp_model_kwargs=self.sp_model_kwargs,
            additional_special_tokens=additional_special_tokens,
            num_madeup_words=num_madeup_words,
            **kwargs,
        )
        self.set_src_lang_special_tokens(self._src_lang)

    @property
    def vocab_size(self) -> int:
        return len(self.encoder)

    def get_vocab(self) -> dict:
        vocab = {self.convert_ids_to_tokens(i): i for i in range(self.vocab_size)}
        vocab.update(self.added_tokens_encoder)
        return vocab

    @property
    def src_lang(self) -> str:
        return self._src_lang

    @src_lang.setter
    def src_lang(self, new_src_lang: str) -> None:
        self._src_lang = new_src_lang
        self.set_src_lang_special_tokens(self._src_lang)

    def _tokenize(self, text: str) -> list[str]:
        return self.sp_model.encode(text, out_type=str)

    def _convert_token_to_id(self, token):
        if token in self.lang_token_to_id:
            return self.lang_token_to_id[token]
        return self.encoder.get(token, self.encoder[self.unk_token])

    def _convert_id_to_token(self, index: int) -> str:
        if index in self.id_to_lang_token:
            return self.id_to_lang_token[index]
        return self.decoder.get(index, self.unk_token)

    def convert_tokens_to_string(self, tokens):
        all_special_tokens = set(self.all_special_tokens)
        current_sub_tokens = []
        out_string = ""
        for token in tokens:
            if token in all_special_tokens:
                out_string += self.sp_model.decode(current_sub_tokens) + token
                current_sub_tokens = []
            else:
                current_sub_tokens.append(token)
        out_string += self.sp_model.decode(current_sub_tokens)
        return out_string.strip()

    def get_special_tokens_mask(
        self,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
        already_has_special_tokens: bool = False,
    ) -> list[int]:
        if already_has_special_tokens:
            return super().get_special_tokens_mask(
                token_ids_0=token_ids_0,
                token_ids_1=token_ids_1,
                already_has_special_tokens=True,
            )

        prefix_ones = [1] * len(self.prefix_tokens)
        suffix_ones = [1] * len(self.suffix_tokens)
        if token_ids_1 is None:
            return prefix_ones + ([0] * len(token_ids_0)) + suffix_ones
        return (
            prefix_ones
            + ([0] * len(token_ids_0))
            + ([0] * len(token_ids_1))
            + suffix_ones
        )

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        if token_ids_1 is None:
            return self.prefix_tokens + token_ids_0 + self.suffix_tokens
        return self.prefix_tokens + token_ids_0 + token_ids_1 + self.suffix_tokens

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["sp_model"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__ = state
        if not hasattr(self, "sp_model_kwargs"):
            self.sp_model_kwargs = {}
        self.sp_model = _load_m2m100_spm(self.spm_file, self.sp_model_kwargs)

    def save_vocabulary(
        self, save_directory: str, filename_prefix: str | None = None
    ) -> tuple[str]:
        save_dir = Path(save_directory)
        if not save_dir.is_dir():
            raise OSError(f"{save_directory} should be a directory")
        prefix = (filename_prefix + "-") if filename_prefix else ""
        vocab_save_path = save_dir / (
            prefix + self.vocab_files_names["vocab_file"]
        )
        spm_save_path = save_dir / (
            prefix + self.vocab_files_names["spm_file"]
        )

        vocab_save_path.write_text(
            json.dumps(self.encoder, indent=2), encoding="utf-8"
        )

        if (
            os.path.abspath(self.spm_file) != os.path.abspath(spm_save_path)
            and os.path.isfile(self.spm_file)
        ):
            copyfile(self.spm_file, spm_save_path)
        elif not Path(self.spm_file).is_file():
            spm_save_path.write_bytes(self.sp_model.serialized_model_proto())

        return (str(vocab_save_path), str(spm_save_path))

    def prepare_seq2seq_batch(
        self,
        src_texts: list[str],
        src_lang: str = "en",
        tgt_texts: list[str] | None = None,
        tgt_lang: str = "ro",
        **kwargs,
    ):
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.set_src_lang_special_tokens(self.src_lang)
        return super().prepare_seq2seq_batch(src_texts, tgt_texts, **kwargs)

    def _build_translation_inputs(
        self, raw_inputs, src_lang: str | None, tgt_lang: str | None, **extra_kwargs
    ):
        if src_lang is None or tgt_lang is None:
            raise ValueError(
                "Translation requires a `src_lang` and a `tgt_lang` for this model"
            )
        self.src_lang = src_lang
        inputs = self(raw_inputs, add_special_tokens=True, **extra_kwargs)
        tgt_lang_id = self.get_lang_id(tgt_lang)
        inputs["forced_bos_token_id"] = tgt_lang_id
        return inputs

    def _switch_to_input_mode(self):
        self.set_src_lang_special_tokens(self.src_lang)

    def _switch_to_target_mode(self):
        self.set_tgt_lang_special_tokens(self.tgt_lang)

    def set_src_lang_special_tokens(self, src_lang: str) -> None:
        lang_token = self.get_lang_token(src_lang)
        self.cur_lang_id = self.lang_token_to_id[lang_token]
        self.prefix_tokens = [self.cur_lang_id]
        self.suffix_tokens = [self.eos_token_id]

    def set_tgt_lang_special_tokens(self, tgt_lang: str) -> None:
        lang_token = self.get_lang_token(tgt_lang)
        self.cur_lang_id = self.lang_token_to_id[lang_token]
        self.prefix_tokens = [self.cur_lang_id]
        self.suffix_tokens = [self.eos_token_id]

    def get_lang_token(self, lang: str) -> str:
        return self.lang_code_to_token[lang]

    def get_lang_id(self, lang: str) -> int:
        lang_token = self.get_lang_token(lang)
        return self.lang_token_to_id[lang_token]
