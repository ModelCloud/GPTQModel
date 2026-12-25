# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clover tokenizer with released chat rendering and mask-literal mapping."""

from __future__ import annotations

from pathlib import Path

from ..qwen3_5_tokenizer import Qwen3_5Tokenizer
from .generation_clover_moe import CloverGenerationConfig


_CHAT_TEMPLATE_PATH = Path(__file__).with_name("chat_template.jinja")
DEFAULT_CHAT_TEMPLATE = _CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")


class CloverTokenizer(Qwen3_5Tokenizer):
    """Qwen3.5-compatible tokenizer with Clover's literal mask token."""

    MASK_TOKEN = "<|mask|>"
    MASK_TOKEN_ID = 151669

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("chat_template", DEFAULT_CHAT_TEMPLATE)
        super().__init__(*args, **kwargs)

    def _encode_plain(self, text: str, **kwargs) -> list[int]:
        result = super().encode(text, **kwargs)
        if not isinstance(result, list):
            result = result.tolist()
        return result

    def encode(
        self,
        text,
        text_pair=None,
        add_special_tokens: bool = True,
        padding=False,
        truncation=None,
        max_length=None,
        stride: int = 0,
        padding_side=None,
        return_tensors=None,
        **kwargs,
    ):
        if text_pair is not None or not isinstance(text, str):
            return super().encode(
                text,
                text_pair=text_pair,
                add_special_tokens=add_special_tokens,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                stride=stride,
                padding_side=padding_side,
                return_tensors=return_tensors,
                **kwargs,
            )
        if self.MASK_TOKEN not in text:
            return self._encode_plain(text, add_special_tokens=add_special_tokens, **kwargs)

        ids: list[int] = []
        segments = text.split(self.MASK_TOKEN)
        for index, segment in enumerate(segments):
            if segment:
                ids.extend(self._encode_plain(segment, add_special_tokens=False, **kwargs))
            if index != len(segments) - 1:
                ids.append(self.MASK_TOKEN_ID)
        return ids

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
