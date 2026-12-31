# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    if name.startswith(("decode_head.linear_c.", "decode_head.linear_projections.")):
        return "decode_head.projections." + name.split(".", 2)[2].replace(".proj.", ".")
    if name.startswith(("stages.", "encoder.patch_embeddings.", "encoder.block.", "encoder.layer_norm.")):
        name = "segformer." + name
    if name.startswith("segformer.stages."):
        index, group, rest = name.removeprefix("segformer.stages.").split(".", 2)
    elif name.startswith("segformer.encoder."):
        group, index, rest = name.removeprefix("segformer.encoder.").split(".", 2)
    else:
        return name
    prefix = f"encoder.stages.{index}."
    if group == "patch_embeddings":
        return prefix + rest.replace("proj.", "patch_embedding.").replace("layer_norm.", "patch_norm.")
    if group == "layer_norm":
        return prefix + "norm." + rest
    if group not in ("block", "blocks"):
        return name
    for source, target in (
        ("attention.q_proj", "self_attn.q"),
        ("attention.k_proj", "self_attn.k"),
        ("attention.v_proj", "self_attn.v"),
        ("attention.o_proj", "self_attn.out"),
        ("attention.sequence_reduction.layer_norm", "self_attn.norm"),
        ("attention.sequence_reduction.sequence_reduction", "self_attn.reduction"),
        ("layernorm_before", "input_layernorm"),
        ("layernorm_after", "pre_mlp_layernorm"),
        ("mlp.fc1", "mlp.up"),
        ("mlp.fc2", "mlp.down"),
        ("attention.self.query", "self_attn.q"),
        ("attention.self.key", "self_attn.k"),
        ("attention.self.value", "self_attn.v"),
        ("attention.self.layer_norm", "self_attn.norm"),
        ("attention.self.sr", "self_attn.reduction"),
        ("attention.output.dense", "self_attn.out"),
        ("layer_norm_1", "input_layernorm"),
        ("layer_norm_2", "pre_mlp_layernorm"),
        ("mlp.dense1", "mlp.up"),
        ("mlp.dense2", "mlp.down"),
        ("mlp.dwconv.dwconv", "mlp.depthwise"),
    ):
        rest = rest.replace(source, target)
    return prefix + "layers." + rest


def normalize_checkpoint_state(state_dict):
    normalized = {}
    for name, tensor in state_dict.items():
        owner = checkpoint_key(name)
        if owner in normalized:
            raise ValueError(f"Multiple SegFormer tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
