# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""IQuest-Q1 fast ByteLevel BPE tokenizer."""

from __future__ import annotations

import json

from tokenicer.compat.runtime.chat_templates import compile_jinja_template

from ..runtime import TokenizersBackend


class IQuestQ1Tokenizer(TokenizersBackend):
    """Released ByteLevel BPE tokenizer with the adjacent chat template."""

    def apply_chat_template(self, *args, **kwargs):
        chat_template = self.get_chat_template(
            kwargs.get("chat_template"), kwargs.get("tools")
        )
        compiled = compile_jinja_template(chat_template)
        compiled.environment.filters.setdefault("fromjson", json.loads)
        return super().apply_chat_template(*args, **kwargs)


__all__ = ["IQuestQ1Tokenizer"]
