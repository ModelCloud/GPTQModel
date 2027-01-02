# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..chinese_clip.checkpoint import checkpoint_key as encoder_key


def checkpoint_key(name):
    owner, _, leaf = name.rpartition(".")
    if owner.endswith(".LayerNorm") and leaf in {"gamma", "beta"}:
        return owner + (".weight" if leaf == "gamma" else ".bias")
    return encoder_key(name)
