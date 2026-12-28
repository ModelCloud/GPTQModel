# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load the speech encoder and the tied text decoder of the v2 checkpoint."""

from ..seamless_m4t.checkpoint import checkpoint_key as seamless_key


def checkpoint_key(name):
    name = seamless_key(name)
    name = name.replace(".self_attn.distance_embedding.", ".self_attn.relative_key_embedding.")
    return name.replace(".conv.depthwise_layer_norm.", ".conv.depth_layernorm.")


def checkpoint_key_for_lazy_load(name):
    # Use the shared table as an alias when the checkpoint omits the decoder embedding.
    return name if name == "shared.weight" else checkpoint_key(name)
