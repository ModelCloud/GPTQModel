# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..clipseg.checkpoint import checkpoint_key as vision_key


def checkpoint_key(name):
    if name.startswith("vision_model."):
        return vision_key(name)
    return (name.replace(".word_embeddings.", ".token_embedding.")
            .replace(".attention.self.query.", ".attention.self.q.")
            .replace(".attention.self.key.", ".attention.self.k.")
            .replace(".attention.self.value.", ".attention.self.v.")
            .replace(".attention.output.dense.", ".attention.output.out.")
            .replace(".intermediate.dense.", ".intermediate.up.")
            .replace(".output.dense.", ".output.down."))


def vision_checkpoint_key(name):
    return vision_key(name.removeprefix("vision_model."))


def text_checkpoint_key(name):
    return checkpoint_key(name.removeprefix("text_model."))
