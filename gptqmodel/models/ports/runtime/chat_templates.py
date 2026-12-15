# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Chat-template inspection helper used by the processing ports."""

from __future__ import annotations

from functools import lru_cache

import jinja2
import jinja2.meta


_CONTROL_TOKEN_START = "\U000f0000"
_CONTROL_TOKEN_END = "\U000f0001"


@lru_cache
def _get_template_variables(chat_template: str | None) -> frozenset[str]:
    """Return the undeclared variables referenced by a chat template."""

    if chat_template is None:
        return frozenset()
    ast = jinja2.Environment().parse(chat_template)
    return frozenset(jinja2.meta.find_undeclared_variables(ast))


__all__ = ["_CONTROL_TOKEN_END", "_CONTROL_TOKEN_START", "_get_template_variables"]
