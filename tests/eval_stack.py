# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Guards for the optional evaluation stack.

``pytest.importorskip("evalution")`` only proves the top-level package imports.
The engine that the evaluation tests actually drive imports ``tokenicer``
symbols, and a release pairing that no longer matches fails there. Probe the
engine too, so an unusable optional stack skips instead of aborting collection.
"""

import pytest


def require_eval_stack():
    """Skip the calling module unless the evalution engine can be imported."""

    pytest.importorskip("evalution")
    try:
        import evalution.engines.transformers  # noqa: F401
    except ImportError as exc:
        pytest.skip(
            f"installed evalution cannot import its transformers engine: {exc}. "
            "Upgrade evalution to a release that matches the installed tokenicer.",
            allow_module_level=True,
        )
