# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Two-way compatibility between package runtime classes and framework classes.

Some framework entry points still check package-owned objects with
``isinstance(obj, FrameworkClass)`` or pass framework instances into package
code that checks ``isinstance(obj, PackageClass)``. The package does not import
Transformers, so this bridge uses only class metadata and ``sys.modules``:

- :class:`FrameworkCompatMeta` recognizes the framework counterpart by its
  module and class name, so framework instances and classes satisfy package
  ``isinstance``/``issubclass`` checks.
- :class:`FrameworkCompat` exposes an already-loaded framework counterpart
  through ``__class__``, so package instances satisfy framework checks. It
  returns the real class when the framework module is not loaded or has no
  class with the runtime class's name, preserving model subclass identity.
  Do not mix it into a base class of model instances: a ``__class__`` property
  prevents ``instance.__class__ = alias`` (used by the defuser).
"""

from __future__ import annotations

import sys
from typing import ClassVar


def _is_framework_class(candidate, package_cls) -> bool:
    framework_module = getattr(package_cls, "__framework_module__", None)
    if framework_module is None:
        return False
    for base in getattr(candidate, "__mro__", ()):
        if base.__name__ == package_cls.__name__ and base.__module__ == framework_module:
            return True
    return False


class FrameworkCompatMeta(type):
    """Accept framework counterpart instances and classes in package checks."""

    def __instancecheck__(cls, instance):
        return super().__instancecheck__(instance) or _is_framework_class(type(instance), cls)

    def __subclasscheck__(cls, subclass):
        return super().__subclasscheck__(subclass) or _is_framework_class(subclass, cls)


class FrameworkCompat:
    """Expose a loaded framework counterpart through ``__class__``."""

    __framework_module__: ClassVar[str | None] = None

    @property
    def __class__(self):
        runtime_class = type(self)
        framework_module = getattr(runtime_class, "__framework_module__", None)
        if framework_module is None:
            return runtime_class
        module = sys.modules.get(framework_module)
        if module is None:
            return runtime_class
        return vars(module).get(runtime_class.__name__, runtime_class)


__all__ = ["FrameworkCompat", "FrameworkCompatMeta"]
