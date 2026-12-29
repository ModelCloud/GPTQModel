# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .configuration import L3_DEPTHS


def checkpoint_key(name):
    if name.startswith("swiftformer.patch_embed.patch_embedding."):
        return "embedder." + name.removeprefix("swiftformer.patch_embed.patch_embedding.")
    if not name.startswith("swiftformer.encoder.network."):
        return name
    index, _, path = name.removeprefix("swiftformer.encoder.network.").partition(".")
    stage = (int(index) + 1) // 2
    prefix = f"encoder.layers.{stage}."
    if int(index) % 2:
        return prefix + "downsample." + path
    block, _, tail = path.removeprefix("blocks.").partition(".")
    if int(block) != L3_DEPTHS[stage] - 1:
        return prefix + path
    tail = (
        tail.replace("attn.", "self_attn.")
        .replace("to_query.", "q.")
        .replace("to_key.", "k.")
        .replace("final.", "out.")
    )
    tail = (
        tail.replace("linear.fc1.", "mlp.up.")
        .replace("linear.fc2.", "mlp.down.")
        .replace("linear.norm1.", "mlp.norm.")
    )
    return prefix + tail


def normalize_checkpoint_state(state_dict):
    result = {}
    for source, value in state_dict.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple SwiftFormer weights resolve to {owner!r}")
        result[owner] = value
    return result
