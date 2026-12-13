# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free SentencePiece engine, owned by Tokenicer."""

from tokenicer.engines.sentencepiece import (
    ModelProto,
    NormalizerSpec,
    SentencePiece,
    SentencePieceProcessor,
    TrainerSpec,
)


def _literal_decode_model(processor):
    """Return the loaded model bytes and pieces when decode has no denormalizer."""
    raw = processor.serialized_model_proto()
    proto = ModelProto.FromString(raw)
    return raw, () if proto.denormalizer_spec.precompiled_charsmap else proto.pieces


__all__ = [
    "ModelProto",
    "NormalizerSpec",
    "SentencePiece",
    "SentencePieceProcessor",
    "TrainerSpec",
]
