# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..depth_anything.checkpoint import checkpoint_key as depth_key
from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    if name.startswith("dpt."):
        return vit_key("vit." + name.removeprefix("dpt."))
    if name.startswith("neck.reassemble_stage.readout_projects."):
        level, _, leaf = name.removeprefix("neck.reassemble_stage.readout_projects.").partition(".0.")
        return f"neck.readouts.{level}.{leaf}"
    if name.startswith("head.head."):
        index, _, leaf = name.removeprefix("head.head.").partition(".")
        if index in ("0", "2", "4"):
            return f"depth_head.conv{1 + int(index) // 2}.{leaf}"
    return depth_key(name)


def normalize_checkpoint_state(state):
    result = {}
    for name, value in state.items():
        owner = checkpoint_key(name)
        if owner in result:
            raise ValueError(f"Multiple DPT checkpoint tensors resolve to {owner!r}")
        result[owner] = value
    return result
