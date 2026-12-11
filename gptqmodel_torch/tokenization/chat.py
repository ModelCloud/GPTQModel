# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Select a chat renderer while preserving tokenizer and processor behavior."""

from functools import lru_cache

import pcre
from transformers import PreTrainedTokenizerBase

from .tokenicer import Tokenicer


_LOOKUP = pcre.compile(r"\.\s*([A-Za-z_][A-Za-z_0-9]*)")
_PLAIN_FIELDS = {"role", "content", "index", "index0", "first", "last", "length"}
_RESERVED = pcre.compile(r"\b(?:true|false|none|True|False|None)\b|{%[- ]*\s*for\s+(?:and|or|not|is|if|else|for|in)\b")


@lru_cache(maxsize=64)
def _compile(compiler, source):
    try:
        return compiler(source)
    except ValueError:
        return None


def _plain_text(backend, apply, conversation, compiler, options):
    # Keep custom providers, media, tools, tokenization options and assistant
    # span tracking on their existing backend.
    if (
        options.get("tokenize") is not False
        or options.keys() - {"tokenize", "add_generation_prompt"}
        or type(options.get("add_generation_prompt", False)) is not bool
        or getattr(apply, "__func__", None) is not PreTrainedTokenizerBase.apply_chat_template
        or getattr(backend.get_chat_template, "__func__", None) is not PreTrainedTokenizerBase.get_chat_template
        or type(conversation) not in (tuple, list)
        or not conversation
        or any(
            type(message) is not dict
            or message.keys() != {"role", "content"}
            or any(type(value) is not str for value in message.values())
            for message in conversation
        )
    ):
        return None

    source = backend.chat_template
    # The simple source engine uses its own whitespace rules. The eligible
    # single-line form also avoids Jinja's dictionary attribute precedence.
    if (
        type(source) is not str
        or len(source) > 16384
        or source != source.lstrip()
        or any(char.isspace() and char not in " \t" for char in source)
        or _RESERVED.search(source)
        or any(name not in _PLAIN_FIELDS for name in _LOOKUP.findall(source))
    ):
        return None
    template = _compile(compiler, source)
    if template is None:
        return None

    try:
        return template.render(messages=conversation, add_generation_prompt=options.get("add_generation_prompt", False))
    except (KeyError, TypeError, ValueError):
        return None


def render_chat(tokenizer, conversation, *, compile_template=None, **options):
    """Apply a chat template through a provider or an explicit text compiler.

    The optional compiler may handle simple text render requests. All other
    requests use the tokenizer or processor's existing chat template method.
    """
    if isinstance(tokenizer, Tokenicer):
        backend, lock = tokenizer._binding
        with lock:
            return _render(backend, conversation, compile_template, options)
    return _render(tokenizer, conversation, compile_template, options)


def _render(backend, conversation, compiler, options):
    apply = backend.apply_chat_template
    if compiler is not None:
        rendered = _plain_text(backend, apply, conversation, compiler, options)
        if rendered is not None:
            return rendered
    return apply(conversation, **options)
