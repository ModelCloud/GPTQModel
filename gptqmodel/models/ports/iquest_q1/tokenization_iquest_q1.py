# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""IQuest-Q1 fast ByteLevel BPE tokenizer."""

from __future__ import annotations

import json
from functools import lru_cache

import pcre
from jinja2 import Environment
from tokenicer.compat.runtime.chat_template_utils import _normalize_chat_messages

from ..runtime import TokenizersBackend


_TOOL_ARGUMENTS_FILTER = pcre.compile(r"\(\s*tc\.arguments\s*\|\s*fromjson\s*\)")


@lru_cache
def _normalize_tool_arguments_template(source: str) -> str:
    """Use the already-decoded tool arguments at the two released call sites."""
    if not _TOOL_ARGUMENTS_FILTER.search(source):
        return source

    parts, expression = [], []
    replaced = False
    for _, kind, value in Environment(keep_trailing_newline=True).lex(source):
        if kind in {"data", "string", "comment", "raw_begin", "raw_end"}:
            original = "".join(expression)
            normalized = _TOOL_ARGUMENTS_FILTER.sub("tc.arguments", original)
            replaced |= normalized != original
            parts.append(normalized)
            parts.append(value)
            expression.clear()
        else:
            expression.append(value)
    original = "".join(expression)
    normalized = _TOOL_ARGUMENTS_FILTER.sub("tc.arguments", original)
    parts.append(normalized)
    return "".join(parts) if replaced or normalized != original else source


def _decode_tool_arguments(conversation):
    messages = _normalize_chat_messages(conversation)
    for message in messages:
        if message.get("role") != "assistant" or not message.get("tool_calls"):
            continue
        calls = []
        for call in message["tool_calls"]:
            function = call.get("function")
            arguments = (function or call).get("arguments")
            if isinstance(arguments, str):
                decoded = json.loads(arguments)
                call = (
                    {**call, "function": {**function, "arguments": decoded}}
                    if function
                    else {**call, "arguments": decoded}
                )
            calls.append(call)
        message["tool_calls"] = calls
    return messages


class IQuestQ1Tokenizer(TokenizersBackend):
    """Released ByteLevel BPE tokenizer with the adjacent chat template."""

    def apply_chat_template(self, conversation, tools=None, documents=None, chat_template=None, *args, **kwargs):
        source = self.get_chat_template(chat_template, tools)
        normalized = _normalize_tool_arguments_template(source)
        if normalized != source:
            if (
                isinstance(conversation, (list, tuple))
                and conversation
                and (isinstance(conversation[0], (list, tuple)) or hasattr(conversation[0], "messages"))
            ):
                conversation = [_decode_tool_arguments(chat) for chat in conversation]
            else:
                conversation = _decode_tool_arguments(conversation)
        return super().apply_chat_template(
            conversation, tools, documents, normalized, *args, **kwargs
        )


__all__ = ["IQuestQ1Tokenizer"]
