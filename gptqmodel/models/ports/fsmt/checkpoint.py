# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate FSMT checkpoint paths to the shared Fairseq decoder vocabulary."""

from ..marian.checkpoint import checkpoint_key as _fairseq_checkpoint_key


TIED_EMBEDDING_KEYS = {
    "model.decoder.token_embedding.weight": "model.encoder.token_embedding.weight",
    "lm_head.weight": "model.encoder.token_embedding.weight",
}

_TIED_OWNERS = (
    r"^model\.encoder\.token_embedding(?=\.|$)",
    r"^model\.decoder\.token_embedding(?=\.|$)",
    r"^lm_head(?=\.|$)",
)
_PUBLISHED_OWNERS = ("model.encoder.embed_tokens", "model.decoder.embed_tokens", "model.decoder.output_projection")
TIED_CHECKPOINT_ALIASES = tuple((owner, published) for owner in _TIED_OWNERS for published in _PUBLISHED_OWNERS)


def checkpoint_key(name):
    if name == "model.decoder.output_projection.weight":
        return "lm_head.weight"
    return _fairseq_checkpoint_key(name)
