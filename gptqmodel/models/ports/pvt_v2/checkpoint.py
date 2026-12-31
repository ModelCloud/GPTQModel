# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    if name.startswith("encoder.layers."):
        name = "pvt_v2." + name
    if not name.startswith("pvt_v2.encoder.layers."):
        return name
    stage, path = name.removeprefix("pvt_v2.encoder.layers.").split(".", 1)
    for source, target in (
        ("patch_embedding.proj", "patch_embedding"),
        ("patch_embedding.layer_norm", "patch_norm"),
        ("blocks.", "layers."),
        ("layer_norm_1", "input_layernorm"),
        ("layer_norm_2", "pre_mlp_layernorm"),
        ("attention.query", "self_attn.q"),
        ("attention.key", "self_attn.k"),
        ("attention.value", "self_attn.v"),
        ("attention.proj", "self_attn.out"),
        ("attention.spatial_reduction", "self_attn.reduction"),
        ("attention.layer_norm", "self_attn.norm"),
        ("layer_norm.", "norm."),
        ("mlp.dense1", "mlp.up"),
        ("mlp.dense2", "mlp.down"),
        ("mlp.dwconv.dwconv", "mlp.depthwise"),
    ):
        path = path.replace(source, target)
    return f"encoder.stages.{stage}.{path}"


def normalize_checkpoint_state(state_dict):
    normalized = {}
    for name, tensor in state_dict.items():
        owner = checkpoint_key(name)
        if owner in normalized:
            raise ValueError(f"Multiple PVTv2 tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
