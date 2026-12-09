# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve media placeholder IDs from native checkpoint configuration."""

from collections.abc import Mapping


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
