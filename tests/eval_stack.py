# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Guards for the optional evaluation stack.

``pytest.importorskip("evalution")`` only proves the top-level package imports.
The engine that the evaluation tests actually drive imports ``tokenicer``
symbols, and a release pairing that no longer matches fails there. Probe the
engine too, so an unusable optional stack skips instead of aborting collection.
Only the known ``tokenicer.Tokenicer`` removal is downgraded to a skip; any
other import failure stays a hard collection error.
"""

import importlib
import importlib.metadata

import pytest


_EVALUTION_ENGINE = "evalution.engines.transformers"
_REQUIRED_TOKENICER_ATTR = "Tokenicer"


def _distribution_version(distribution):
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _tokenicer_api_removed(exc):
    """Return True only when evalution needs ``tokenicer.Tokenicer`` and it is gone."""
    if getattr(exc, "name", None) != "tokenicer":
        return False
    try:
        tokenicer = importlib.import_module("tokenicer")
    except ImportError:
        return False
    return not hasattr(tokenicer, _REQUIRED_TOKENICER_ATTR)


def require_eval_stack():
    """Skip the calling module unless the evalution engine can be imported."""

    try:
        importlib.import_module(_EVALUTION_ENGINE)
    except ModuleNotFoundError as exc:
        if exc.name == "evalution":
            pytest.skip("evalution is not installed", allow_module_level=True)
        raise
    except ImportError as exc:
        if not _tokenicer_api_removed(exc):
            raise
        pytest.skip(
            f"evalution {_distribution_version('evalution')} requires "
            f"tokenicer.{_REQUIRED_TOKENICER_ATTR}, removed in tokenicer "
            f"{_distribution_version('tokenicer')}",
            allow_module_level=True,
        )
