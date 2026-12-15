# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ABEJA GPT-NeoX-Japanese vocabulary aliases, emoji classes and UTF-8 fallback."""

import json
from pathlib import Path

import pcre
from tokenicer.legacy_bpe import native_bpe_decoder
from transformers.tokenization_python import PythonBackend

from .legacy_bpe import copy_assets


# ABEJA's released tokenizer identifies these content classes, including bare
# handles and partial dates. The order matters when the classes overlap.
_MONTH = r"(?:0?[1-9]|1[0-2])"
_DAY = r"(?:0?[1-9]|[12][0-9]|3[01])"
_TIME = r"(?:\d{1,2}|:|\d{1,2}[時分]|\([日月火水木金土]\)|[㈰㈪㈫㈬㈭㈮㈯])*"
_CLEAN = (
    (pcre.compile(r"(?:https?|ftp)://[A-Za-z0-9_.!~*'();/?:@&=+$,%#-]+"), "<URL>"),
    (pcre.compile(r"[A-Za-z0-9._+]*@[-_0-9A-Za-z]+(?:\.[A-Za-z]+)*"), "<EMAIL>"),
    (pcre.compile(r"\(?[0-9]{2,4}[)(-]?[0-9]{2,4}[)-]?[0-9]{3,4}"), "<TEL>"),
    (
        pcre.compile(
            r"(?:[12]\d{3}[/年-])*" + _MONTH + r"[/月-](?:" + _DAY + r"日?)*" + _TIME
        ),
        "<DATE>",
    ),
    (
        pcre.compile(
            r"(?:明治|大正|昭和|平成|令和|[㍾㍽㍼㍻㋿])\d{1,2}年"
            + _MONTH
            + "月"
            + _DAY
            + "日"
            + _TIME
        ),
        "<DATE>",
    ),
    (
        pcre.compile(
            r"(?:\d,\d{3}|[\d億])*+(?:\d,\d{3}|[\d万])*+(?:\d,\d{3}|[\d千])*+"
            r"(?:(?:千|万|千万)?(?:円|ドル|ユーロ))+(?:\(税込\)|\(税抜\)|\+tax)*"
        ),
        "<PRICE>",
    ),
    (pcre.compile(r"[\x{2500}-\x{259F}]+"), "<BLOCK>"),
)
_SPACE = {
    " ": "<SP>",
    "\u3000": "<SP>",
    "\n": "<BR>",
    "\r": "<BR>",
    "\t": "<TAB>",
    "−": "ー",
    "—": "ー",
}
_DECODE = {
    "<SP>": " ",
    "<BR>": "\n",
    "<TAB>": "\t",
    "<BLOCK>": "▀",
    "<KIGOU>": "ǀ",
    "<U2000U2BFF>": "‖",
}


def _render_token(token, emoji_inv):
    if token.startswith("<|byte") and token.endswith("|>"):
        return bytes([int(token[6:-2])]).decode("utf-8", errors="replace")
    return emoji_inv.get(token, _DECODE.get(token, token))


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
        lines = Path(vocab_file).read_text(encoding="utf-8").splitlines()
        self.raw = dict(zip(lines, range(len(lines))))
        self.ids, canonical, self.lengths = {}, [], set()
        for index, line in enumerate(lines):
            variants = line.split(",")
            canonical.append(variants[0])
            for token in variants:
                if token:
                    self.ids[token] = index
                    self.lengths.add(len(token))
        self._canonical = canonical
        self.lengths = sorted(self.lengths, reverse=True)
        emoji = json.loads(Path(emoji_file).read_text(encoding="utf-8"))
        self.emoji = emoji["emoji"]
        self._emoji_inv = emoji["emoji_inv"]
        # Match sequences in asset order, including variation selectors and joiners.
        self.emoji_by_initial = {}
        for token in self.emoji:
            self.emoji_by_initial.setdefault(token[0], []).append(token)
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

    def __getstate__(self):
        # A shallow copy can expose the same mutable vocabulary.
        self._native_decoder = None
        self._native_rendered = None
        state = self.__dict__.copy()
        state.pop("_native_decoder", None)
        state.pop("_native_rendered", None)
        state["canonical"] = state.pop("_canonical")
        state["emoji_inv"] = state.pop("_emoji_inv")
        return state

    def __setstate__(self, state):
        # Preserve the state keys used by the original provider.
        state = state.copy()
        self._canonical = state.pop("canonical")
        self._emoji_inv = state.pop("emoji_inv")
        self.__dict__.update(state)
        self._native_decoder = None
        self._native_rendered = None

    def _build_native_decoder(self):
        if type(self) is not GPTNeoXJapaneseTokenizer:
            return None, None
        try:
            rendered = [
                _render_token(token, self._emoji_inv) for token in self._canonical
            ]
        except (TypeError, ValueError):
            return None, None
        decoder = native_bpe_decoder(dict(enumerate(rendered)))
        if decoder is None:
            return None, None
        return decoder, rendered

    @property
    def canonical(self):
        # Callers may mutate the returned list in place.
        self._native_decoder = None
        self._native_rendered = None
        return self._canonical

    @canonical.setter
    def canonical(self, value):
        self._native_decoder = None
        self._native_rendered = None
        self._canonical = value

    @property
    def emoji_inv(self):
        # Callers may mutate the returned mapping in place.
        self._native_decoder = None
        self._native_rendered = None
        return self._emoji_inv

    @emoji_inv.setter
    def emoji_inv(self, value):
        self._native_decoder = None
        self._native_rendered = None
        self._emoji_inv = value

    @property
    def vocab_size(self):
        return len(self._canonical)

    def get_vocab(self):
        return self.raw | self.added_tokens_encoder

    def _convert_token_to_id(self, token):
        return self.ids.get(token, self.ids[self.unk_token])

    def _convert_id_to_token(self, index):
        return _render_token(self._canonical[index], self._emoji_inv)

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
        text = text.replace("\r\n", "\n")
        if self.clean:
            for pattern, value in _CLEAN:
                text = pattern.sub(value, text)
        text = "".join(_SPACE.get(char, char) for char in text)
        out = []
        i = 0
        while i < len(text):
            emoji = next(
                (
                    token
                    for token in self.emoji_by_initial.get(text[i], ())
                    if text.startswith(token, i)
                ),
                None,
            )
            if emoji is not None:
                out.append(self.emoji[emoji])
                i += len(emoji)
                continue
            if text[i] == "<":
                end = text.find(">", i + 1, i + self.lengths[0] + 1)
                if end >= 0 and text[i : end + 1] in self.ids:
                    out.append(text[i : end + 1])
                    i = end + 1
                    continue
            options = [
                text[i : i + n]
                for n in self.lengths
                if n <= min(3, len(text) - i) and text[i : i + n] in self.ids
            ]
            if options:
                token = min(options, key=self.ids.__getitem__)
                out.append(token)
                i += len(token)
                continue
            cp = ord(text[i])
            if 0x2000 <= cp <= 0x2BFF:
                out.append("<U2000U2BFF>")
            elif 0xA1 <= cp <= 0xBF or 0x1C0 <= cp <= 0x1C3 or 0x2B9 <= cp <= 0x362:
                out.append("<KIGOU>")
            else:
                out.extend(f"<|byte{b}|>" for b in text[i].encode("utf-8"))
            i += 1
        return out

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens).strip()

    def save_vocabulary(self, save_directory, filename_prefix=None):
        return copy_assets(self.files, save_directory, filename_prefix)
