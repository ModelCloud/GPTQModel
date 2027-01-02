# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint routing policies. None selects the family's registered default."""


def exact_head(variants):
    """Require a single declared task, preserving strict checkpoint matching."""
    def resolve(key, config, heads, default):
        if isinstance(heads, list) and len(heads) == 1 and isinstance(heads[0], str):
            return variants.get(heads[0], default)
        return default

    return resolve


def any_head(variants):
    """The first registered matching head wins, regardless of metadata order."""
    def resolve(key, config, heads, default):
        return next((cls for name, cls in variants.items() if name in (heads or ())), default)

    return resolve


def by_head(select):
    def resolve(key, config, heads, default):
        result = select(heads)
        return default if result is None else result

    return resolve


def by_decoder(select=None):
    def resolve(key, config, heads, default):
        choose = select or default.for_architecture
        return choose(heads, getattr(config, "is_decoder", False), getattr(config, "add_cross_attention", False))

    return resolve


def when(predicate, definition):
    def resolve(key, config, heads, default):
        return definition if predicate(config) else default

    return resolve
