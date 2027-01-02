# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve media placeholder IDs from native checkpoint configuration."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class ConditionalInputTraits:
    """Model-owned generation delegation, cache layout and text token restrictions."""

    decoder_path: str = ""
    text_decoder_path: str = ""
    cross_attention_layers: tuple[int, ...] = ()
    suppress_token_ids: tuple[int, ...] = ()


_DEFAULT_INPUT_TRAITS = ConditionalInputTraits()


def conditional_input_traits(model) -> ConditionalInputTraits:
    return getattr(model, "conditional_input_traits", _DEFAULT_INPUT_TRAITS)


def conditional_media_tokens(config):
    """Accept both spellings, including distinct placeholders in nested media configs."""
    def field(section, name):
        return section.get(name) if isinstance(section, Mapping) else getattr(section, name, None)

    tokens = set()
    for section in (config, field(config, "vision_config"), field(config, "audio_config")):
        if section is None:
            continue
        for modality in ("image", "audio", "video"):
            for suffix in ("id", "index"):
                value = field(section, f"{modality}_token_{suffix}")
                if isinstance(value, int):
                    tokens.add(value)
    return tokens
