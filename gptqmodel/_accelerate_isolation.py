# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Keep Accelerate out of Transformers in every GPT-QModel process.

GPT-QModel does not depend on Accelerate, but Transformers imports and calls it
whenever it happens to be installed:

* ``transformers.integrations.accelerate`` imports ``accelerate`` at import time;
* ``modeling_utils`` binds ``accelerate.hooks.add_hook_to_module`` (used by
  ``resize_token_embeddings`` on any module that carries an ``_hf_hook``,
  which GPT-QModel's execution hooks do) and
  ``accelerate.utils.extract_model_from_parallel`` (``unwrap_model``);
* ``generation.utils`` binds ``AlignDevicesHook`` / ``add_hook_to_module``
  (``generate`` on an encoder-decoder model with ``hf_device_map``);
* ``from_pretrained(gguf_file=...)`` refuses to run without Accelerate even
  though the GGUF path uses nothing from it.

:func:`install` runs before any Transformers modeling module is imported (it is
the first thing ``gptqmodel/__init__`` does after the environment setup). It:

1. makes ``is_accelerate_available()`` false for Transformers, so Transformers
   never imports Accelerate (or, if something imported Transformers models
   first, never calls into it);
2. binds the names Transformers would have taken from Accelerate to
   :mod:`gptqmodel.weight_loader` equivalents;
3. in ``modeling_utils`` only, reports those helpers as bound, which keeps its
   two runtime decisions working: the GGUF guard and ``unwrap_model``.

Consequence: in a process that imports GPT-QModel, Transformers behaves as if
Accelerate were not installed. ``from_pretrained(device_map=...)`` therefore
raises Transformers' own "requires accelerate" error; GPT-QModel never passes a
``device_map``, placement is ``gptqmodel.weight_loader.Placement``.

This is a deliberate, maintainer-sanctioned exception to the "never patch
Transformers" rule (AGENTS.md); ``tests/test_transformers_unpatched.py`` pins
that it is the only one.
"""

from __future__ import annotations

import sys
from typing import Dict


__all__ = ["PATCHED_BINDINGS", "install", "is_installed"]

_INSTALLED = False

# module -> names this patch rebinds (pinned by tests/test_transformers_unpatched.py)
PATCHED_BINDINGS: Dict[str, tuple] = {
    "transformers.utils.import_utils": ("is_accelerate_available",),
    "transformers.utils": ("is_accelerate_available",),
    "transformers.modeling_utils": ("is_accelerate_available", "add_hook_to_module", "extract_model_from_parallel"),
    "transformers.generation.utils": ("is_accelerate_available", "AlignDevicesHook", "add_hook_to_module"),
}


def _accelerate_unavailable(min_version: str = "") -> bool:
    """Transformers' view of Accelerate inside a GPT-QModel process."""

    return False


def _weight_loader_helpers_bound(min_version: str = "") -> bool:
    """``modeling_utils``: the helpers it gates on Accelerate are GPT-QModel's."""

    return True


def _extract_model_from_parallel(model, recursive: bool = False, **_unused):
    """Unwrap distributed / compiled containers (Transformers' non-Accelerate rule, plus torch.compile)."""

    while True:
        inner = getattr(model, "_orig_mod", None)
        if inner is not None:
            model = inner
            continue
        inner = getattr(model, "module", None)
        if inner is not None:
            model = inner
            continue
        return model


def is_installed() -> bool:
    return _INSTALLED


def _require(module, name: str):
    if not hasattr(module, name):
        raise RuntimeError(
            f"GPT-QModel's Accelerate isolation expects `{module.__name__}.{name}` (Transformers 5.23 ABI); "
            "the installed Transformers does not provide it."
        )


def install() -> None:
    """Idempotently isolate Transformers from Accelerate (see module docs)."""

    global _INSTALLED
    if _INSTALLED:
        return

    import transformers.utils as tf_utils
    import transformers.utils.import_utils as import_utils

    for module in (import_utils, tf_utils):
        _require(module, "is_accelerate_available")
        module.is_accelerate_available = _accelerate_unavailable

    # Modules imported before GPT-QModel captured the original function.
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "transformers" or name.startswith("transformers.")):
            continue
        if "is_accelerate_available" in getattr(module, "__dict__", {}):
            module.is_accelerate_available = _accelerate_unavailable

    # Import the two modeling modules now, with Accelerate hidden, then give them
    # GPT-QModel's helpers in place of Accelerate's.
    import transformers.generation.utils as generation_utils
    import transformers.modeling_utils as modeling_utils

    from .weight_loader.hooks import AlignDevicesHook, add_hook_to_module

    modeling_utils.add_hook_to_module = add_hook_to_module
    modeling_utils.extract_model_from_parallel = _extract_model_from_parallel
    _require(modeling_utils, "is_accelerate_available")
    modeling_utils.is_accelerate_available = _weight_loader_helpers_bound

    _require(generation_utils, "is_accelerate_available")
    generation_utils.is_accelerate_available = _accelerate_unavailable
    generation_utils.AlignDevicesHook = AlignDevicesHook
    generation_utils.add_hook_to_module = add_hook_to_module

    _INSTALLED = True
