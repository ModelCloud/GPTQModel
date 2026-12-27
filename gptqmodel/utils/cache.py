# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Resolve the single per-user cache root for GPT-QModel's on-disk artifacts.

Generated kernel sources and compiled JIT extensions must agree on where the
cache lives, otherwise moving the cache with ``GPTQMODEL_CACHE_DIR`` or
``XDG_CACHE_HOME`` only relocates half of it.
"""

from __future__ import annotations

import os
from pathlib import Path


_CACHE_DIR_ENV = "GPTQMODEL_CACHE_DIR"
_XDG_CACHE_HOME_ENV = "XDG_CACHE_HOME"


def gptqmodel_cache_dir() -> Path:
    """Return the per-user cache root, following the repo's XDG convention.

    ``GPTQMODEL_CACHE_DIR`` wins, then ``$XDG_CACHE_HOME/gptqmodel``, then
    ``~/.cache/gptqmodel``.
    """

    configured = os.getenv(_CACHE_DIR_ENV)
    if configured:
        return Path(configured).expanduser()
    xdg_cache_home = os.getenv(_XDG_CACHE_HOME_ENV)
    if xdg_cache_home:
        return Path(xdg_cache_home).expanduser() / "gptqmodel"
    return Path.home() / ".cache" / "gptqmodel"


__all__ = ["gptqmodel_cache_dir"]
