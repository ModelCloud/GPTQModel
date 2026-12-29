# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    for src, dst in (
        ("attention.self.query", "self_attn.q"),
        ("attention.self.key", "self_attn.k"),
        ("attention.self.value", "self_attn.v"),
        ("attention.output.dense", "self_attn.out"),
        ("mlp.0.linear", "mlp.up"),
        ("mlp.0.batch_norm", "mlp.batch_norm"),
        ("mlp.1", "mlp.down"),
    ):
        name = name.replace(f".{src}.", f".{dst}.")
    return name


def normalize_checkpoint_state(state_dict):
    result = {}
    for source, value in state_dict.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple SuperGlue weights resolve to {owner!r}")
        result[owner] = value
    return result
