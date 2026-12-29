# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned helpers for applying checkpoint conversion transforms."""

from __future__ import annotations

import pcre


def apply_renamings(source_key: str, weight_renamings: list) -> str:
    """Rename ``source_key`` by applying every transform in order."""
    renamed_key = source_key
    for renaming in weight_renamings:
        renamed_key, _ = renaming.rename_source_key(renamed_key)
    return renamed_key


def apply_converters(source_key: str, weight_converters: list) -> tuple[str, str | None]:
    """Apply at most the first matching converter and return its source pattern."""
    renamed_key = source_key
    source_pattern = None
    for converter in weight_converters:
        renamed_key, source_pattern = converter.rename_source_key(renamed_key)
        if source_pattern is not None:
            break
    return renamed_key, source_pattern


def build_glob_alternation(globs: list) -> tuple[pcre.Pattern, dict[str, str], dict[str, str]]:
    """Build one alternation regex with a named group per glob or transform."""
    src_group_to_glob: dict[str, str] = {}
    tgt_group_to_glob: dict[str, str] = {}
    branches: list[str] = []
    index = 0
    for glob in globs:
        if isinstance(glob, str):
            sources = [glob]
            target = glob
        else:
            sources = glob.source_patterns
            target = glob.target_patterns[0]
        for source in sources:
            group_name = f"g{index}"
            src_group_to_glob[group_name] = source
            tgt_group_to_glob[group_name] = target
            branches.append(f"(?P<{group_name}>{source.replace('*', r'.*')})")
            index += 1
    return pcre.compile("|".join(branches)), src_group_to_glob, tgt_group_to_glob


def _parse_text_component(part):
    text = part.rstrip("0123456789")
    if text == part:
        return (1, text)
    return (1, text, int(part[len(text):]))


def _parse_component(part):
    return (0, int(part)) if part.isdecimal() else _parse_text_component(part)


class _ComponentCache(dict):
    """Parse only cache misses, bounding retained names per sort."""

    def natural_key(self, name: str) -> list:
        return [self[part] for part in name.split(".")]

    def __missing__(self, part):
        parsed = (0, int(part)) if part.isdecimal() else _parse_text_component(part)
        if len(self) < 4096:
            self[part] = parsed
        return parsed


def dot_natural_key(name: str, *, cache: dict | None = None) -> list:
    """Sort state-dict names by dot-separated parts and numeric suffixes."""
    if isinstance(cache, _ComponentCache):
        return cache.natural_key(name)
    if cache is None:
        return [_parse_component(part) for part in name.split(".")]
    parts = []
    for part in name.split("."):
        parsed = cache.get(part)
        if parsed is None:
            parsed = _parse_component(part)
            if len(cache) < 4096:
                cache[part] = parsed
        parts.append(parsed)
    return parts


__all__ = ["apply_converters", "apply_renamings", "build_glob_alternation", "dot_natural_key"]
