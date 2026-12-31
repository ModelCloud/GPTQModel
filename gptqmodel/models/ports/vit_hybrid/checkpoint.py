# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as vit_key
from ..vit.checkpoint import normalize_checkpoint_state as normalize_vit


def checkpoint_key(name):
    prefix = "vit.embeddings.patch_embeddings.backbone.bit."
    if name.startswith(prefix):
        path = name.removeprefix(prefix).replace("embedder.convolution.", "stem.conv.")
        path = path.replace("embedder.norm.", "stem.norm.").removeprefix("encoder.")
        return "vit.embedder.backbone." + path
    return vit_key(name)


def feature_key(name):
    return checkpoint_key("vit." + name.removeprefix("vit.")).removeprefix("vit.")


def normalize_checkpoint_state(state_dict, *, key_fn=checkpoint_key):
    return normalize_vit(state_dict, key_fn=key_fn)
