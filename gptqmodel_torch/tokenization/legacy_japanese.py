# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ABEJA GPT-NeoX-Japanese vocabulary aliases, emoji classes and UTF-8 fallback."""

from tokenicer.legacy_japanese import JapaneseVocabulary
from tokenicer.local_asset import copy_assets

from ._framework import PythonBackend


class GPTNeoXJapaneseTokenizer(PythonBackend):
    vocab_files_names = {"vocab_file": "vocab.txt", "emoji_file": "emoji.json"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file,
        emoji_file,
        do_clean_text=False,
        bos_token="<|startoftext|>",
        eos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        **kwargs,
    ):
        self.files = {"vocab.txt": vocab_file, "emoji.json": emoji_file}
        self._vocab = JapaneseVocabulary(vocab_file, emoji_file)
        self.clean = do_clean_text
        self._native_decoder = None
        self._native_rendered = None
        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            do_clean_text=do_clean_text,
            **kwargs,
        )
        self._native_decoder, self._native_rendered = self._build_native_decoder()

    @property
    def raw(self):
        return self._vocab.raw

    @property
    def ids(self):
        return self._vocab.ids

    @property
    def canonical(self):
        # Callers may mutate the returned list in place.
        self._native_decoder = None
        self._native_rendered = None
        return self._vocab.canonical

    @canonical.setter
    def canonical(self, value):
        self._native_decoder = None
        self._native_rendered = None
        self._vocab.canonical = value

    @property
    def lengths(self):
        return self._vocab.lengths

    @property
    def emoji(self):
        return self._vocab.emoji

    @property
    def emoji_inv(self):
        # Callers may mutate the returned mapping in place.
        self._native_decoder = None
        self._native_rendered = None
        return self._vocab.emoji_inv

    @emoji_inv.setter
    def emoji_inv(self, value):
        self._native_decoder = None
        self._native_rendered = None
        self._vocab.emoji_inv = value

    @property
    def emoji_by_initial(self):
        return self._vocab.emoji_by_initial

    def __getstate__(self):
        # A shallow copy can expose the same mutable vocabulary.
        self._native_decoder = None
        self._native_rendered = None
        state = self.__dict__.copy()
        state.pop("_native_decoder", None)
        state.pop("_native_rendered", None)
        state["canonical"] = self._vocab.canonical
        state["emoji_inv"] = self._vocab.emoji_inv
        return state

    def __setstate__(self, state):
        # Preserve the state keys used by the original provider and older pickles.
        state = state.copy()
        canonical = state.pop("canonical")
        emoji_inv = state.pop("emoji_inv")
        vocab = state.pop("_vocab", None)
        if vocab is None:
            vocab = JapaneseVocabulary.__new__(JapaneseVocabulary)
            vocab.raw = state.pop("raw")
            vocab.ids = state.pop("ids")
            vocab.lengths = state.pop("lengths")
            vocab.emoji = state.pop("emoji")
            vocab.emoji_by_initial = state.pop("emoji_by_initial")
        vocab.canonical = canonical
        vocab.emoji_inv = emoji_inv
        self.__dict__.update(state)
        self._vocab = vocab
        self._native_decoder = None
        self._native_rendered = None

    def _build_native_decoder(self):
        if type(self) is not GPTNeoXJapaneseTokenizer:
            return None, None
        return self._vocab.native_decoder()

    @property
    def vocab_size(self):
        return len(self._vocab.canonical)

    def get_vocab(self):
        return self._vocab.raw | self.added_tokens_encoder

    def _convert_token_to_id(self, token):
        return self._vocab.ids.get(token, self._vocab.ids[self.unk_token])

    def _convert_id_to_token(self, index):
        return self._vocab.render_id(index)

    def _decode(
        self,
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=None,
        **kwargs,
    ):
        native = self._native_decoder
        rendered = self._native_rendered
        if (
            native is not None
            and rendered is not None
            and not kwargs
            and type(token_ids) in (list, tuple)
            and "convert_tokens_to_string" not in self.__dict__
            and "_convert_id_to_token" not in self.__dict__
        ):
            n_vocab = len(rendered)
            added = self._added_tokens_decoder
            if all(
                rendered[token_id] == token.content
                for token_id, token in added.items()
                if 0 <= token_id < n_vocab
            ):
                try:
                    if skip_special_tokens:
                        special_ids = set(self.all_special_ids)
                        selected = [
                            token_id
                            for token_id in token_ids
                            if token_id not in special_ids
                        ]
                    else:
                        selected = token_ids
                    raw = native.decode_str(selected)
                except (KeyError, OverflowError, TypeError):
                    pass
                else:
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

    def _tokenize(self, text, **kwargs):
        return self._vocab.tokenize(text, clean=self.clean)

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens).strip()

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return copy_assets(self.files, save_directory, filename_prefix)
