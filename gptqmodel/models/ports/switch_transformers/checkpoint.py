# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate the released Switch Transformer expert owners at load time."""

from ..t5.checkpoint import checkpoint_key as t5_checkpoint_key
from ..t5.checkpoint import checkpoint_key_for_lazy_load as t5_lazy_checkpoint_key


def _map_mlp(name):
    parts = name.split(".")
    if len(parts) < 7 or parts[0] not in {"encoder", "decoder"} or parts[1] != "block":
        return None
    stack, _, layer, block_kind, _, owner, *tail = parts
    if block_kind != "layer" or owner != "mlp":
        return None
    if tail[0] == "router" and tail[1:2] == ["classifier"]:
        tail.pop(1)
    if tail[0] == "experts" and len(tail) > 2 and tail[1].startswith("expert_"):
        tail[1] = tail[1].removeprefix("expert_")
    leaves = {"wi": "up", "wi_0": "gate", "wi_1": "up", "wo": "down"}
    if len(tail) >= 2:
        tail[-2] = leaves.get(tail[-2], tail[-2])
    return ".".join((stack, "layers", layer, "mlp", *tail))


def checkpoint_key(name):
    return _map_mlp(name) or t5_checkpoint_key(name)


def checkpoint_key_for_lazy_load(name):
    return _map_mlp(name) or t5_lazy_checkpoint_key(name)
