# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned infrastructure class lookup for the vendored auto registry.

Checkpoint configs can name tokenizer, processor, feature-extractor and config
classes. The auto registry resolves those names to vendored port classes
first, then to the package runtime seams exposed by
``gptqmodel.models.ports.runtime``. It never resolves a
``transformers.models.*`` family because only package runtime seams are
consulted; it never reads the framework's lazy export table.
"""

from importlib import import_module


_RUNTIME_MODULES = (
    "base",
    "cache",
    "configuration",
    "generation",
    "image_processing",
    "image_utils",
    "processing",
    "tokenization",
    "tokenization_base",
)

_EXTRA_CLASSES = {
    "SentencePieceBackend": (
        "gptqmodel_torch.tokenization.engines.sentencepiece_backend",
        "SentencePieceBackend",
    ),
}

_INFRASTRUCTURE_CLASSES = None


def _runtime_classes():
    global _INFRASTRUCTURE_CLASSES
    if _INFRASTRUCTURE_CLASSES is None:
        classes = {}
        for module_name in _RUNTIME_MODULES:
            module = import_module(f"{__package__}.{module_name}")
            exported = getattr(module, "__all__", None)
            names = exported if exported is not None else (name for name in dir(module) if not name.startswith("_"))
            for name in names:
                value = getattr(module, name, None)
                if isinstance(value, type):
                    classes.setdefault(name, value)
        _INFRASTRUCTURE_CLASSES = classes
    return _INFRASTRUCTURE_CLASSES


def resolve_framework_class(name: str):
    """Resolve ``name`` to a package runtime infrastructure class.

    Only classes exported by the package runtime seams are returned; unknown
    names and non-class exports resolve to ``None``. Model families under
    ``transformers.models`` are not part of those seams and are never returned.
    """
    if not isinstance(name, str):
        return None
    value = _runtime_classes().get(name)
    if value is None:
        extra = _EXTRA_CLASSES.get(name)
        if extra is not None:
            value = getattr(import_module(extra[0]), extra[1])
    if isinstance(value, type):
        return value
    return None


def known_tokenizer_class_names() -> frozenset[str]:
    """Return tokenizer class names recognized by the Transformers 5.26 ABI."""
    from gptqmodel_torch.tokenization._tokenizer_classes import FRAMEWORK_TOKENIZER_CLASS_NAMES

    return FRAMEWORK_TOKENIZER_CLASS_NAMES


__all__ = ["known_tokenizer_class_names", "resolve_framework_class"]
