# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load original BERT-family vocabulary assets without model-specific Transformers code."""

import json
import unicodedata
from pathlib import Path

import pcre
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from .engines.sentencepiece import ModelProto
from .engines.sentencepiece_backend import SentencePieceBackend
from .legacy_bpe import copy_assets


def _bert_template(backend, cls_token, sep_token):
    cls_token, sep_token = str(cls_token), str(sep_token)
    return processors.TemplateProcessing(
        single=f"{cls_token} $A {sep_token}",
        pair=f"{cls_token} $A {sep_token} $B:1 {sep_token}:1",
        special_tokens=[
            (token, backend.token_to_id(token)) for token in (cls_token, sep_token)
        ],
    )


class _AssetsTokenizer(TokenizersBackend):
    @classmethod
    def convert_to_native_format(cls, trust_remote_code=False, **kwargs):
        # Constructors understand both the original assets and tokenizer.json.
        return kwargs


class BertTokenizer(_AssetsTokenizer):
    vocab_files_names = {"vocab_file": "vocab.txt", "tokenizer_file": "tokenizer.json"}
    model_input_names = ["input_ids", "token_type_ids", "attention_mask"]
    wordpiece_cleanup = True

    def __init__(
        self,
        vocab_file=None,
        tokenizer_file=None,
        do_lower_case=True,
        tokenize_chinese_chars=True,
        strip_accents=None,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        mask_token="[MASK]",
        **kwargs,
    ):
        if tokenizer_file:
            core = Tokenizer.from_file(str(tokenizer_file))
        else:
            with open(vocab_file, encoding="utf-8") as stream:
                vocab = {line.rstrip("\n"): i for i, line in enumerate(stream)}
            core = Tokenizer(models.WordPiece(vocab=vocab, unk_token=str(unk_token)))
            core.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
            core.decoder = decoders.WordPiece(cleanup=self.wordpiece_cleanup)
            core.post_processor = _bert_template(core, cls_token, sep_token)
        if not tokenizer_file or isinstance(
            core.normalizer, normalizers.BertNormalizer
        ):
            core.normalizer = normalizers.BertNormalizer(
                clean_text=True,
                handle_chinese_chars=tokenize_chinese_chars,
                strip_accents=strip_accents,
                lowercase=do_lower_case,
            )
        super().__init__(
            tokenizer_object=core,
            vocab_file=vocab_file,
            do_lower_case=do_lower_case,
            tokenize_chinese_chars=tokenize_chinese_chars,
            strip_accents=strip_accents,
            unk_token=unk_token,
            cls_token=cls_token,
            sep_token=sep_token,
            pad_token=pad_token,
            mask_token=mask_token,
            **kwargs,
        )


class _RoFormerWords:
    def __init__(self):
        try:
            import rjieba
        except ImportError as error:
            raise ImportError(
                "RoFormer tokenization requires the rjieba package."
            ) from error
        self.segment = rjieba.cut

    def split(self, index, normalized):
        position = 0
        words = []
        for word in self.segment(str(normalized), False):
            end = position + len(word)
            if word and not word.isspace():
                words.append(normalized[position:end])
            position = end
        return words

    def pre_tokenize(self, text):
        text.split(self.split)


class RoFormerTokenizer(BertTokenizer):
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.backend_tokenizer.pre_tokenizer = pre_tokenizers.PreTokenizer.custom(
            _RoFormerWords()
        )

    def _save_pretrained(
        self, save_directory, file_names, legacy_format=None, filename_prefix=None
    ):
        # External word segmentation is reconstructed from vocab.txt when loading.
        return file_names + tuple(
            self.backend_tokenizer.model.save(str(save_directory), filename_prefix)
        )


class _CleanCharacters:
    def normalize(self, normalized):
        normalized.filter(
            lambda char: char in "\t\r\n"
            or not unicodedata.category(char).startswith("C")
        )


class RoCBertTokenizer(BertTokenizer):
    vocab_files_names = {
        **BertTokenizer.vocab_files_names,
        "word_shape_file": "word_shape.json",
        "word_pronunciation_file": "word_pronunciation.json",
    }
    model_input_names = ["input_ids", "attention_mask"]
    wordpiece_cleanup = False

    def __init__(self, word_shape_file, word_pronunciation_file, **kwargs):
        self.sidecars = {
            "word_shape.json": word_shape_file,
            "word_pronunciation.json": word_pronunciation_file,
        }
        super().__init__(**kwargs)
        self.backend_tokenizer.normalizer = normalizers.Sequence(
            [
                normalizers.Normalizer.custom(_CleanCharacters()),
                self.backend_tokenizer.normalizer,
            ]
        )
        vocab = self.get_vocab()
        self.features = {}
        for key, filename in (
            ("input_shape_ids", word_shape_file),
            ("input_pronunciation_ids", word_pronunciation_file),
        ):
            table = json.loads(Path(filename).read_text(encoding="utf-8"))
            unknown = table[str(self.unk_token)]
            self.features[key] = (
                {index: table.get(word, unknown) for word, index in vocab.items()},
                unknown,
            )

    def _convert_encoding(self, encoding, **kwargs):
        output, encodings = super()._convert_encoding(encoding, **kwargs)
        for key, (table, unknown) in self.features.items():
            output[key] = [
                [table.get(index, unknown) for index in row]
                for row in output["input_ids"]
            ]
        return output, encodings

    def _save_pretrained(
        self, save_directory, file_names, legacy_format=None, filename_prefix=None
    ):
        paths = file_names + tuple(
            self.backend_tokenizer.model.save(str(save_directory), filename_prefix)
        )
        return paths + copy_assets(self.sidecars, save_directory, filename_prefix)


class BertGenerationTokenizer(SentencePieceBackend):
    vocab_files_names = {"vocab_file": "spiece.model"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        sep_token="<::::>",
        pad_token="<pad>",
        **kwargs,
    ):
        kwargs.setdefault("special_tokens_pattern", "none")
        super().__init__(
            vocab_file=vocab_file,
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            sep_token=sep_token,
            pad_token=pad_token,
            **kwargs,
        )

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return copy_assets(
            {"spiece.model": self.vocab_file}, save_directory, filename_prefix
        )


_EXTRA_SPACES = pcre.compile(r" +\z| {2,}")


class _ExtraSpaces:
    def normalize(self, normalized):
        text = normalized.normalized
        if "  " not in text and not text.endswith(" "):
            return
        keep = bytearray(b"\x01") * len(text)
        for match in _EXTRA_SPACES.finditer(text):
            start, end = match.span()
            # A sequence inside the string contributes one metaspace.
            cut = end if end == len(text) else end - 1
            keep[start:cut] = bytes(cut - start)
        flags = iter(keep)
        normalized.filter(lambda char: bool(next(flags)))


class BigBirdTokenizer(_AssetsTokenizer):
    vocab_files_names = {
        "vocab_file": "spiece.model",
        "tokenizer_file": "tokenizer.json",
    }
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file=None,
        tokenizer_file=None,
        unk_token="<unk>",
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="<pad>",
        mask_token="[MASK]",
        bos_token="<s>",
        eos_token="</s>",
        **kwargs,
    ):
        if tokenizer_file:
            core = Tokenizer.from_file(str(tokenizer_file))
        else:
            model = ModelProto.FromString(Path(vocab_file).read_bytes())
            pieces = [(p.piece, p.score) for p in model.pieces]
            core = Tokenizer(
                models.Unigram(
                    pieces, model.trainer_spec.unk_id, model.trainer_spec.byte_fallback
                )
            )
            rules = []
            if model.normalizer_spec.precompiled_charsmap:
                rules.append(
                    normalizers.Precompiled(model.normalizer_spec.precompiled_charsmap)
                )
            core.normalizer = normalizers.Sequence(rules)
            scheme = "always" if model.normalizer_spec.add_dummy_prefix else "never"
            core.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme=scheme)
            core.decoder = decoders.Metaspace(prepend_scheme=scheme)
            core.post_processor = _bert_template(core, cls_token, sep_token)
        super().__init__(
            tokenizer_object=core,
            vocab_file=vocab_file,
            unk_token=unk_token,
            cls_token=cls_token,
            sep_token=sep_token,
            pad_token=pad_token,
            mask_token=mask_token,
            bos_token=bos_token,
            eos_token=eos_token,
            **kwargs,
        )

        self._uses_original_model = not tokenizer_file
        if self._uses_original_model and model.normalizer_spec.remove_extra_whitespaces:
            self.backend_tokenizer.normalizer = normalizers.Sequence(
                [
                    self.backend_tokenizer.normalizer,
                    normalizers.Normalizer.custom(_ExtraSpaces()),
                ]
            )

    def _save_pretrained(
        self, save_directory, file_names, legacy_format=None, filename_prefix=None
    ):
        if self._uses_original_model:
            return file_names + copy_assets(
                {"spiece.model": self.vocab_file}, save_directory, filename_prefix
            )
        return super()._save_pretrained(
            save_directory, file_names, legacy_format, filename_prefix
        )
