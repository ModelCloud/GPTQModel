# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map InstructBLIP's instruction branch before shared BLIP-2 key translation."""

from ..blip2.checkpoint import checkpoint_key as blip2_key
from ..blip2.checkpoint import checkpoint_key_for_lazy_load as blip2_lazy_key


_EMBEDDING_NAMES = {
    "word_embeddings": "token_embedding",
    "position_embeddings": "position_embedding",
}


def _translate_qformer(name):
    if name.startswith("qformer.embeddings."):
        slot, _, field = name.removeprefix("qformer.embeddings.").partition(".")
        return f"qformer.{_EMBEDDING_NAMES.get(slot, slot)}.{field}"
    if name.startswith("qformer.encoder.layer."):
        name = name.replace(".intermediate.dense.", ".text_mlp.up.")
        if ".attention." not in name and ".crossattention." not in name:
            name = name.replace(".output.dense.", ".text_mlp.down.")
            name = name.replace(".output.LayerNorm.", ".text_final_layernorm.")
    return name


def checkpoint_key(name):
    return blip2_key(_translate_qformer(name))


def checkpoint_key_for_lazy_load(name):
    return blip2_lazy_key(_translate_qformer(name))
