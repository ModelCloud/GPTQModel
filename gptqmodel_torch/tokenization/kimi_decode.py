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
