# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Passive interoperability for objects supplied by external callers."""

import sys


def loaded_namespace(name: str) -> dict:
    """Read existing bindings without invoking a lazy module's __getattr__."""
    module = sys.modules.get(name)
    return vars(module) if module is not None else {}


def external_fold_types(families, activations=()):
    """Resolve only classes already loaded by the caller."""
    for family, name in families:
        cls = loaded_namespace(f"transformers.models.{family}.modeling_{family}").get(name)
        if isinstance(cls, type):
            yield cls
    for activation in activations:
        cls = loaded_namespace("transformers.activations").get(activation.__name__)
        if isinstance(cls, type):
            yield cls
