# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Select a chat renderer while preserving tokenizer and processor behavior."""

from tokenicer.chat import render_chat_result
from transformers import PreTrainedTokenizerBase

from .tokenicer import Tokenicer


def _plain_text_eligible(backend, options):
    apply = backend.apply_chat_template
    # Keep custom providers, media, tools, tokenization options and assistant
    # span tracking on their existing backend.
    return not (
        options.get("tokenize") is not False
        or options.keys() - {"tokenize", "add_generation_prompt"}
        or type(options.get("add_generation_prompt", False)) is not bool
        or getattr(apply, "__func__", None) is not PreTrainedTokenizerBase.apply_chat_template
        or getattr(backend.get_chat_template, "__func__", None) is not PreTrainedTokenizerBase.get_chat_template
    )


def render_chat(tokenizer, conversation, *, compile_template=None, **options):
    """Apply a chat template through a provider or an explicit text compiler.

    The optional compiler may handle simple text render requests. All other
    requests use the tokenizer or processor's existing chat template method.
    """
    if isinstance(tokenizer, Tokenicer):
        backend, lock = tokenizer._binding
        with lock:
            return render_chat_result(
                backend,
                conversation,
                compile=compile_template,
                eligibility=_plain_text_eligible,
                **options,
            )
    return render_chat_result(
        tokenizer,
        conversation,
        compile=compile_template,
        eligibility=_plain_text_eligible,
        **options,
    )
