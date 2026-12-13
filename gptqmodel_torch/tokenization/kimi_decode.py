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

    def _decode(
        self,
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=None,
        **kwargs,
    ):
        if not kwargs and type(token_ids) in (list, tuple):
            skipped = set(self.all_special_ids) if skip_special_tokens else ()
            added = self._added_tokens_decoder
            ids = []
            for token in token_ids:
                if type(token) is not int:
                    break
                if token in skipped:
                    continue
                if token in added or not 0 <= token < self.n_words:
                    break
                ids.append(token)
            else:
                text = self.model.decode(ids)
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
