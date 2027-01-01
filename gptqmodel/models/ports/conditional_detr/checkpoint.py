# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..detr.checkpoint import checkpoint_key as detection_key


def checkpoint_key(name):
    if name.startswith("model.decoder.layers."):
        for prefix, owner in (("sa", "self_attn"), ("ca", "cross_attn")):
            for field, target in (
                ("qcontent", "q"), ("kcontent", "k"), ("v", "v"),
                ("qpos", "query_position"), ("kpos", "key_position"), ("qpos_sine", "query_sine"),
            ):
                name = name.replace(f".{prefix}_{field}_proj.", f".{owner}.{target}.")
    return detection_key(name)


def feature_key(name):
    if name.startswith(("backbone.", "input_projection.", "query_position_embeddings.", "encoder.", "decoder.")):
        name = "model." + name
    return checkpoint_key(name)
