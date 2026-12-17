# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Keep Accelerate out of GPT-QModel's own calls into Transformers.

GPT-QModel does not depend on Accelerate, but Transformers calls it whenever it
happens to be installed:

* ``modeling_utils`` binds ``accelerate.hooks.add_hook_to_module`` (used by
  ``resize_token_embeddings`` on any module that carries an ``_hf_hook``,
  which GPT-QModel's execution hooks do) and
  ``accelerate.utils.extract_model_from_parallel`` (``unwrap_model``);
* ``generation.utils`` binds ``AlignDevicesHook`` / ``add_hook_to_module``
  (``generate`` on an encoder-decoder model with ``hf_device_map``);
* ``from_pretrained`` dispatches through Accelerate for any ``device_map``, and
  refuses ``gguf_file=`` without Accelerate although the GGUF path uses nothing
  from it.

The isolation is **scoped to GPT-QModel's entry points** (``GPTQModel.load`` /
``from_pretrained`` / ``from_quantized``, ``quantize``, ``generate``, ``save``,
``serve``), which run under :func:`isolated`. Inside that scope:

1. ``is_accelerate_available()`` is false for Transformers, so it neither takes
   an Accelerate path nor accepts a ``device_map``;
2. ``modeling_utils`` reports its Accelerate-gated helpers as bound and uses
   :mod:`gptqmodel.weight_loader` equivalents (the GGUF guard and
   ``unwrap_model`` keep working);
3. ``generate`` builds GPT-QModel's ``AlignDevicesHook``.

Outside it, Transformers sees the real ``is_accelerate_available`` and its own
Accelerate bindings, exactly as upstream: plain Transformers, Optimum, PEFT and
the ``Trainer`` (which needs Accelerate) work unchanged in a process that
imported GPT-QModel, including Accelerate ``device_map`` dispatch of a
GPT-QModel checkpoint through the HF bridge.

``add_hook_to_module`` dispatches by hook type in both cases: a
:mod:`gptqmodel.weight_loader` hook is attached by GPT-QModel, any other hook
by Accelerate.

A Transformers module first imported inside the scope is executed with the
scope suspended, so its import-time ``if is_accelerate_available(): from
accelerate import ...`` binds what it would have bound anyway; otherwise a
later plain-Transformers call into that module would find the name missing.

The scope is a :class:`contextvars.ContextVar`, so it follows the calling
thread (and asyncio task); a plain-Transformers call on another thread is not
affected.

This is a deliberate, maintainer-sanctioned exception to the "never patch
Transformers" rule (AGENTS.md); ``tests/test_transformers_unpatched.py`` pins
that it is the only one.

When Transformers is not installed, :func:`install` is a no-op and
:func:`is_installed` stays false: there is no framework to isolate.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from contextvars import ContextVar
from typing import Callable, Dict, Optional


__all__ = ["PATCHED_BINDINGS", "install", "is_installed", "is_isolated", "isolated", "isolate"]

_INSTALLED = False

# module -> names this patch rebinds (pinned by tests/test_transformers_unpatched.py)
PATCHED_BINDINGS: Dict[str, tuple] = {
    "transformers.utils.import_utils": ("is_accelerate_available",),
    "transformers.utils": ("is_accelerate_available",),
    "transformers.modeling_utils": ("is_accelerate_available", "add_hook_to_module", "extract_model_from_parallel"),
    "transformers.generation.utils": ("is_accelerate_available", "AlignDevicesHook", "add_hook_to_module"),
}

_ISOLATED: ContextVar[bool] = ContextVar("gptqmodel_accelerate_isolated", default=False)

_ORIGINAL_IS_ACCELERATE_AVAILABLE: Optional[Callable[..., bool]] = None
# Transformers' own Accelerate bindings, captured at install (None: Accelerate absent).
_ACCELERATE_ADD_HOOK: Optional[Callable] = None
_ACCELERATE_ALIGN_DEVICES_HOOK: Optional[type] = None
_ACCELERATE_EXTRACT_MODEL: Optional[Callable] = None


def is_isolated() -> bool:
    """Whether the calling context is inside a GPT-QModel entry point."""

    return _ISOLATED.get()


@contextlib.contextmanager
def isolated():
    """Run the block as a GPT-QModel path: Transformers sees no Accelerate."""

    token = _ISOLATED.set(True)
    try:
        yield
    finally:
        _ISOLATED.reset(token)


@contextlib.contextmanager
def _suspended():
    token = _ISOLATED.set(False)
    try:
        yield
    finally:
        _ISOLATED.reset(token)


def isolate(fn):
    """Decorator form of :func:`isolated` for GPT-QModel entry points."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with isolated():
            return fn(*args, **kwargs)

    return wrapper


def _is_accelerate_available(*args, **kwargs) -> bool:
    """Transformers' view of Accelerate: hidden inside GPT-QModel calls only."""

    if _ISOLATED.get():
        return False
    return _ORIGINAL_IS_ACCELERATE_AVAILABLE(*args, **kwargs)


def _modeling_is_accelerate_available(*args, **kwargs) -> bool:
    """``modeling_utils``: inside GPT-QModel calls its gated helpers are GPT-QModel's."""

    if _ISOLATED.get():
        return True
    return _ORIGINAL_IS_ACCELERATE_AVAILABLE(*args, **kwargs)


def _gptqmodel_extract_model_from_parallel(model, recursive: bool = False, **_unused):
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


def _extract_model_from_parallel(model, *args, **kwargs):
    if _ISOLATED.get() or _ACCELERATE_EXTRACT_MODEL is None:
        return _gptqmodel_extract_model_from_parallel(model, *args, **kwargs)
    return _ACCELERATE_EXTRACT_MODEL(model, *args, **kwargs)


def _is_gptqmodel_hook(hook) -> bool:
    from .weight_loader.hooks import ModuleHook

    return isinstance(hook, ModuleHook)


def _add_hook_to_module(module, hook, append: bool = False):
    """Attach ``hook`` with the implementation that owns its type."""

    if _is_gptqmodel_hook(hook) or _ACCELERATE_ADD_HOOK is None:
        from .weight_loader.hooks import add_hook_to_module

        return add_hook_to_module(module, hook, append=append)
    return _ACCELERATE_ADD_HOOK(module, hook, append=append)


def _align_devices_hook(*args, **kwargs):
    """``generation.utils.AlignDevicesHook``: GPT-QModel's inside GPT-QModel calls."""

    if _ISOLATED.get() or _ACCELERATE_ALIGN_DEVICES_HOOK is None:
        from .weight_loader.hooks import AlignDevicesHook

        return AlignDevicesHook(*args, **kwargs)
    return _ACCELERATE_ALIGN_DEVICES_HOOK(*args, **kwargs)


class _UnscopedLoader(importlib.abc.Loader):
    """Execute a Transformers module with the GPT-QModel scope suspended."""

    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        with _suspended():
            self._inner.exec_module(module)

    def __getattr__(self, name):  # get_source, get_filename, ... for inspect/linecache
        return getattr(self._inner, name)


class _TransformersImportFinder(importlib.abc.MetaPathFinder):
    """Only active inside the scope; outside it imports are untouched."""

    def find_spec(self, fullname, path, target=None):
        if not _ISOLATED.get() or not fullname.startswith("transformers."):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return spec
        spec.loader = _UnscopedLoader(spec.loader)
        return spec


def is_installed() -> bool:
    """Whether the isolation was installed for an installed Transformers."""
    return _INSTALLED


def _transformers_available() -> bool:
    """Whether Transformers can be imported, without importing it."""

    try:
        return importlib.util.find_spec("transformers") is not None
    except (ImportError, ValueError):
        return False


def _require(module, name: str):
    if not hasattr(module, name):
        raise RuntimeError(
            f"GPT-QModel's Accelerate isolation expects `{module.__name__}.{name}` (Transformers 5.26 ABI); "
            "the installed Transformers does not provide it."
        )


def install() -> None:
    """Idempotently install the scoped isolation (see module docs).

    No-op when Transformers is not installed: there is no framework to isolate.
    """

    global _INSTALLED, _ORIGINAL_IS_ACCELERATE_AVAILABLE
    global _ACCELERATE_ADD_HOOK, _ACCELERATE_ALIGN_DEVICES_HOOK, _ACCELERATE_EXTRACT_MODEL
    if _INSTALLED:
        return
    if not _transformers_available():
        return

    import transformers.utils as tf_utils
    import transformers.utils.import_utils as import_utils

    _require(import_utils, "is_accelerate_available")
    original = import_utils.is_accelerate_available
    _ORIGINAL_IS_ACCELERATE_AVAILABLE = original

    # Modeling modules bind Accelerate's helpers at import time when it is
    # installed; import them unscoped first so those bindings are upstream's.
    import transformers.generation.utils as generation_utils
    import transformers.modeling_utils as modeling_utils

    _ACCELERATE_ADD_HOOK = modeling_utils.__dict__.get("add_hook_to_module")
    _ACCELERATE_EXTRACT_MODEL = modeling_utils.__dict__.get("extract_model_from_parallel")
    _ACCELERATE_ALIGN_DEVICES_HOOK = generation_utils.__dict__.get("AlignDevicesHook")

    for module in (import_utils, tf_utils):
        _require(module, "is_accelerate_available")
        module.is_accelerate_available = _is_accelerate_available

    # Every Transformers module already holding the original function; later
    # imports pick the scoped one up from ``transformers.utils``.
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "transformers" or name.startswith("transformers.")):
            continue
        if getattr(module, "__dict__", {}).get("is_accelerate_available") is original:
            module.is_accelerate_available = _is_accelerate_available

    _require(modeling_utils, "is_accelerate_available")
    modeling_utils.is_accelerate_available = _modeling_is_accelerate_available
    modeling_utils.add_hook_to_module = _add_hook_to_module
    modeling_utils.extract_model_from_parallel = _extract_model_from_parallel

    _require(generation_utils, "is_accelerate_available")
    generation_utils.is_accelerate_available = _is_accelerate_available
    generation_utils.AlignDevicesHook = _align_devices_hook
    generation_utils.add_hook_to_module = _add_hook_to_module

    if not any(isinstance(finder, _TransformersImportFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _TransformersImportFinder())

    _INSTALLED = True
