# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..swinv2.checkpoint import checkpoint_key as window_key


def checkpoint_key(name):
    if name.startswith("upsample.conv."):
        return "decoder.0." + name.removeprefix("upsample.conv.")
    name = name.removeprefix("swin2sr.")
    if name.startswith("encoder.stages."):
        if ".layers." in name:
            mapped = name.replace(".layers.", ".blocks.").replace(".stages.", ".layers.")
            return window_key("swinv2." + mapped).removeprefix("encoder.")
        return name.removeprefix("encoder.").replace(".patch_embed.projection.", ".proj.")
    if name.startswith("embeddings."):
        return window_key("swinv2." + name).removeprefix("encoder.").replace(".layernorm.", ".norm.")
    if name.startswith("layernorm."):
        return "final_layernorm." + name.removeprefix("layernorm.")
    return name
