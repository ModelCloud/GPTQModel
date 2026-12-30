# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..chinese_clip.checkpoint import checkpoint_key as encoder_key


def checkpoint_key(name):
    name = name.replace("answer_head.logit_fc.", "answer_head.")
    name = name.replace(".visual_attention.att.", ".exchange.self.").replace(".visual_attention.", ".exchange.")
    for prefix, stream in (("lang", "language"), ("visn", "vision")):
        name = name.replace(f".{prefix}_self_att.", f".{stream}.attention.")
        name = name.replace(f".{prefix}_inter.", f".{stream}.intermediate.")
        name = name.replace(f".{prefix}_output.", f".{stream}.output.")
    if ".exchange." in name:
        return encoder_key(name.replace(".exchange.", ".attention.")).replace(".attention.", ".exchange.")
    return encoder_key(name)
