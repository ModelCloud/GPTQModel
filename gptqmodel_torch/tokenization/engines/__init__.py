# Adapted for GPT-QModel from Tokenicer 0.0.30.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free SentencePiece and tiktoken engines.

The implementations read checkpoint vocabulary files directly and match the
reference encoders' token ids without the native ``sentencepiece`` or
``tiktoken`` wheels.
"""

from importlib import import_module


_EXPORT_MODULES = {
    "Encoding": ".tiktoken",
    "EngineConfig": ".config",
    "SentencePieceBackend": ".sentencepiece_backend",
    "SentencePieceProcessor": ".sentencepiece",
    "load_tiktoken_bpe": ".tiktoken",
}


def __getattr__(name):
    if name not in _EXPORT_MODULES:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = list(_EXPORT_MODULES)
