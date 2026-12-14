# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared native text operations for Kimi rank-file tokenizers."""

from collections.abc import Iterator


class KimiNativeDecodeMixin:
    """Use a shared input splitter and TokeNicer's native byte decoder."""

    @staticmethod
    def _split_whitespaces_or_nonwhitespaces(text: str, max_consecutive_slice_len: int) -> Iterator[str]:
        """Bound consecutive whitespace and non-whitespace runs in each slice."""
        if len(text) <= max_consecutive_slice_len:
            yield text
            return

        length = 0
        is_space = text[0].isspace() if text else False
        start = 0
        for index, char in enumerate(text):
            now_space = char.isspace()
            if is_space != now_space:
                length = 1
                is_space = now_space
            else:
                length += 1
                if length > max_consecutive_slice_len:
                    yield text[start:index]
                    start = index
                    length = 1
        yield text[start:]

    def _try_native_decode(
        self,
        token_ids,
        *,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=None,
    ) -> str | None:
        if type(token_ids) is int:
            if skip_special_tokens:
                return None
            tokens = (token_ids,)
        elif type(token_ids) in (list, tuple):
            tokens = token_ids
        else:
            return None

        skipped = set(self.all_special_ids) if skip_special_tokens else ()
        added = self._added_tokens_decoder
        decoder = self.decoder
        n_words = self.n_words
        ids = []
        for token in tokens:
            if type(token) is not int:
                return None
            if token in skipped:
                continue
            if not 0 <= token < n_words:
                return None
            if token in added and added[token].content != decoder.get(token):
                return None
            ids.append(token)

        text = self.model.decode(ids)
        cleanup = (
            self.clean_up_tokenization_spaces
            if clean_up_tokenization_spaces is None
            else clean_up_tokenization_spaces
        )
        return self.clean_up_tokenization(text) if cleanup else text

    def decode(
        self,
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=None,
        **kwargs,
    ):
        if (
            not kwargs
            and type(self)._decode is KimiNativeDecodeMixin._decode
            and "_decode" not in self.__dict__
        ):
            text = self._try_native_decode(
                token_ids,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            )
            if text is not None:
                return text

        return super().decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    def _decode(
        self,
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=None,
        **kwargs,
    ):
        if not kwargs:
            text = self._try_native_decode(
                token_ids,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            )
            if text is not None:
                return text

        return super()._decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    def get_vocab(self) -> dict[str, int]:
        added = getattr(self, "_added_tokens_encoder", None)
        if not added:
            return dict(self.encoder)
        return self.encoder | added

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        added = getattr(self, "_added_tokens_encoder", ())
        byte_decoder = self.byte_decoder
        parts: list[str] = []
        pending = bytearray()
        for token in tokens:
            if token in added:
                if pending:
                    parts.append(pending.decode("utf-8", "replace"))
                    pending.clear()
                parts.append(token)
            else:
                pending.extend(byte_decoder[char] for char in token)
        if pending:
            parts.append(pending.decode("utf-8", "replace"))
        return "".join(parts)

    def _encode_with_transformers_options(self, text, allow_special_tokens, options):
        # Passing IDs lets Transformers apply padding, truncation and sequence
        # preparation without interpreting literal marker strings again.
        if not allow_special_tokens:
            if type(text) is str:
                text = self.encode(text, allow_special_tokens=False)
            pair = options.get("text_pair")
            if type(pair) is str:
                options["text_pair"] = self.encode(pair, allow_special_tokens=False)
        return super().encode(text, **options)
