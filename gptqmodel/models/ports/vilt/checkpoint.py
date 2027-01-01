# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(key):
    if key.startswith("vilt."):
        key = key.replace(".word_embeddings.", ".token_embedding.").replace(".LayerNorm.", ".norm.")
        return "vilt." + vit_key("vit." + key[5:])[4:]
    return key


def encoder_key(key):
    return checkpoint_key("vilt." + key.removeprefix("vilt."))[5:]


def normalize_checkpoint_state(state, convert=checkpoint_key):
    converted = {convert(k): v for k, v in state.items()}
    if len(converted) != len(state):
        raise ValueError("Duplicate ViLT checkpoint keys")
    return converted
