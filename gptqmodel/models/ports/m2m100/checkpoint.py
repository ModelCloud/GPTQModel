# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map released M2M100 and dense NLLB weights onto the native stack."""

from ..speech_to_text.checkpoint import fairseq_text_checkpoint_key


_EMBEDDING_FALLBACKS = ("model.encoder.embed_tokens", "model.decoder.embed_tokens")
_EMBEDDING_FALLBACK_KEYS = {owner + ".weight" for owner in _EMBEDDING_FALLBACKS}
LAZY_CHECKPOINT_ALIASES = tuple(
    (r"^model\.(?:encoder|decoder)\.token_embedding(?=\.|$)", owner)
    for owner in ("model.encoder.token_embedding", "model.decoder.token_embedding", "model.shared", *_EMBEDDING_FALLBACKS)
)


def checkpoint_key(name):
    if name == "model.shared.weight" or name in _EMBEDDING_FALLBACK_KEYS:
        return "model.encoder.token_embedding.weight"
    return fairseq_text_checkpoint_key(name)


def checkpoint_key_for_lazy_load(name):
    return name if name in _EMBEDDING_FALLBACK_KEYS else checkpoint_key(name)
