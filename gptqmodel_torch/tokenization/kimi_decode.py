# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native decode for the Kimi rank-file tokenizer providers."""


class KimiNativeDecodeMixin:
    """Send unmodified model IDs directly to TokeNicer's byte decoder."""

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
