# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..segformer.checkpoint import checkpoint_key as spatial_key


def checkpoint_key(name):
    if name.startswith(("encoder.patch_embeddings.", "encoder.block.", "encoder.layer_norm.")):
        name = "pvt." + name
    if name.startswith("pvt.encoder.patch_embeddings."):
        stage, path = name.removeprefix("pvt.encoder.patch_embeddings.").split(".", 1)
        path = path.replace("projection.", "patch_embedding.").replace("layer_norm.", "patch_norm.")
        path = path.replace("position_embeddings", "position_embedding").replace("cls_token", "class_embedding")
        return f"encoder.stages.{stage}.embedder.{path}"
    if name.startswith("pvt.encoder.block."):
        block = name.removeprefix("pvt.encoder.block.").replace("attention.self.sequence_reduction.", "attention.self.sr.")
        return spatial_key("segformer.encoder.block." + block)
    if name.startswith("pvt.encoder.layer_norm."):
        return "encoder.final_layernorm." + name.removeprefix("pvt.encoder.layer_norm.")
    return name


def normalize_checkpoint_state(state_dict):
    normalized = {}
    for name, tensor in state_dict.items():
        owner = checkpoint_key(name)
        if owner in normalized:
            raise ValueError(f"Multiple PVT tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
