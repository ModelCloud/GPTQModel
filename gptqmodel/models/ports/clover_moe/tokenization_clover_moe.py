# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clover tokenizer with released chat rendering."""

from __future__ import annotations

from pathlib import Path

from ..qwen3_5_tokenizer import Qwen3_5Tokenizer
from .generation_clover_moe import CloverGenerationConfig


_CHAT_TEMPLATE_PATH = Path(__file__).with_name("chat_template.jinja")
DEFAULT_CHAT_TEMPLATE = _CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")


class CloverTokenizer(Qwen3_5Tokenizer):
    """Qwen3.5-compatible tokenizer with Clover chat rendering."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("chat_template", DEFAULT_CHAT_TEMPLATE)
        super().__init__(*args, **kwargs)

    @classmethod
    def render_chat_template(
        cls,
        messages,
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        **kwargs,
    ) -> str:
        tokenizer = cls()
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            **kwargs,
        )


__all__ = ["CloverGenerationConfig", "CloverTokenizer", "DEFAULT_CHAT_TEMPLATE"]
