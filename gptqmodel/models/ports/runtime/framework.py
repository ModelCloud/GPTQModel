# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Framework class lookup for the vendored auto registry.

The auto registry resolves checkpoint-declared class names to package-owned
classes first, then falls back to framework infrastructure classes. It never
resolves ``transformers.models.*`` families. This seam owns the framework's
lazy export table access so the registry does not import Transformers directly.
"""


def framework_export_names() -> frozenset[str]:
    """Return the names the framework exports lazily without importing them."""
    import transformers

    return frozenset(getattr(transformers, "_class_to_module", {}))


def resolve_framework_class(name: str):
    """Resolve ``name`` to a framework infrastructure class, never a model family."""
    import transformers

    # Consult the lazy export table first: ``getattr`` on a model-family name
    # (e.g. a checkpoint's ``tokenizer_class="BertTokenizer"``) would import
    # that ``transformers.models`` module even though it is then rejected.
    submodule = getattr(transformers, "_class_to_module", {}).get(name)
    if not isinstance(submodule, str) or submodule == "models" or submodule.startswith("models."):
        return None
    try:
        value = getattr(transformers, name, None)
    except ImportError:
        return None
    module = getattr(value, "__module__", "")
    if isinstance(value, type) and module.startswith("transformers.") and not module.startswith("transformers.models."):
        return value
    return None


__all__ = ["framework_export_names", "resolve_framework_class"]
