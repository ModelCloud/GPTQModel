# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    if name.startswith(("patch_embeddings.", "encoder.stages.")):
        name = "levit." + name
    if name.startswith("stages."):
        return name.replace(".self_attn.attention_bias", ".self_attn.attn_bias")
    if name.startswith("levit.patch_embeddings."):
        _, _, layer, kind, tail = name.split(".", 4)
        return f"embedder.{int(layer[-1]) - 1}.{int(kind == 'batch_norm')}.{tail}"
    if not name.startswith("levit.encoder."):
        return name
    _, _, _, stage, _, index, rest = name.split(".", 6)
    layer = int(index)
    if stage != "2" and (not rest.startswith("module.") or layer == (5, 7)[int(stage)]):
        prefix = f"stages.{stage}.transition."
    else:
        prefix = f"stages.{stage}.layers.{layer // 2}."
    rest = rest.removeprefix("module.")
    op, _, suffix = rest.partition(".")
    if op.startswith("attention_bias"):
        return prefix + "self_attn.attn_" + rest.removeprefix("attention_")
    path = {
        "linear_up": "mlp.up",
        "linear_down": "mlp.down",
        "queries_keys_values": "self_attn.fused_qkv",
        "queries": "self_attn.q",
        "keys_values": "self_attn.fused_kv",
        "projection": "self_attn.out",
    }[op]
    if suffix.startswith("batch_norm."):
        path = "self_attn.qkv_norm" if op == "queries_keys_values" else path + "_norm"
    return prefix + path + "." + suffix.split(".", 1)[1]


def normalize_checkpoint_state(state):
    result = {}
    for name, value in state.items():
        owner = checkpoint_key(name)
        if owner in result:
            raise ValueError(f"Duplicate LeViT tensor {owner}")
        result[owner] = value
    return result
