# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize Kimi K3's released packed experts without retaining dense copies."""

from dataclasses import replace

import pcre
import torch

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .kimi_linear import _rename_key
from .mx import MxFp4Weight


_FORMAT = "mxfp4-pack-quantized"
_EXPERT = pcre.compile(
    r"language_model\.model\.layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)(?:_proj)?"
)


def native_k3_quantization(config):
    quant = config["text_config"].get("quantization_config")
    if quant is None:
        return False
    groups = quant.get("config_groups") if isinstance(quant, dict) else None
    if not isinstance(groups, dict) or set(groups) != {"group_0"}:
        raise ValueError("Kimi K3 requires the released compressed-tensors MXFP4 format")
    group = groups["group_0"]
    weights = group.get("weights") if isinstance(group, dict) else None
    options = {"num_bits": 4, "group_size": 32, "type": "float", "symmetric": True, "dynamic": False, "scale_dtype": "torch.uint8"}
    if (
        quant.get("quant_method") != "compressed-tensors" or quant.get("format") != _FORMAT
        or not isinstance(weights, dict) or group.get("format") != _FORMAT
        or any(weights.get(key) != value for key, value in options.items())
        or group.get("input_activations") is not None or group.get("output_activations") is not None
    ):
        raise ValueError("Kimi K3 requires packed E2M1 with block-32 E8M0 weights")
    return True


def k3_requantization_config(config):
    if native_k3_quantization(config):
        text = dict(config["text_config"])
        del text["quantization_config"]
        return {**config, "text_config": text}
    return config


def k3_expert_parts(packed, scales, width, rows):
    blocks = width // 32
    if (
        packed is None or scales is None or width % 32
        or packed.shape != (rows, blocks * 16) or scales.shape != (rows, blocks)
        or packed.dtype != torch.uint8 or scales.dtype != torch.uint8
    ):
        raise ValueError("Invalid Kimi K3 MXFP4 expert shape or dtype")
    wire = packed.wire._replace(shape=(rows, blocks, 16))
    return replace(packed, wire=wire), scales


def k3_expert_geometry(owner, width, inner):
    expert = _EXPERT.fullmatch(owner)
    if expert is None:
        raise ValueError(f"Unexpected Kimi K3 MXFP4 projection {owner}")
    return (inner, width) if expert[1] == "down" else (width, inner)


def inspect_k3_projections(refs, config):
    text = config["text_config"]
    width, inner = text["routed_expert_hidden_size"], text["moe_intermediate_size"]
    count = parameters = 0
    for key, packed in refs.items():
        if key.endswith(".weight_packed"):
            owner = key.removesuffix(".weight_packed")
            inputs, outputs = k3_expert_geometry(_rename_key(owner + ".weight").removesuffix(".weight"), width, inner)
            if owner + ".weight" in refs:
                raise ValueError(f"Conflicting Kimi K3 MXFP4 payload for {owner}")
            k3_expert_parts(packed, refs.get(owner + ".weight_scale"), inputs, outputs)
            count += 1
            parameters += inputs * outputs
    if not count or count != sum(name.endswith(".weight_scale") for name in refs):
        raise ValueError("Kimi K3 requires matching pairs of packed expert weights and scales")
    return _FORMAT, count, parameters


def normalize_k3_index(index, native, heads, width, inner):
    refs = dict(rename_checkpoint_keys(index, _rename_key, "Kimi K3").refs)
    trimmed = []
    for key in tuple(refs):
        if key.endswith(".self_attn.A_log") and key.startswith("language_model.model.layers."):
            ref = refs[key]
            if ref.shape == (heads,):
                continue
            if (
                heads != 96 or ref.shape != (128,) or ref.dtype != torch.float32
                or torch.count_nonzero(ref.load(rows=(96, 128)).view(torch.uint8))
            ):
                raise ValueError(f"{key}: invalid Kimi K3 A_log padding")
            head = key + ".active"
            split_checkpoint_rows(refs, key, [(head, heads), (key, 128 - heads)], ())
            trimmed.append((key, refs.pop(head)))
        if key.endswith(".weight_packed"):
            owner = key.removesuffix(".weight_packed")
            inputs, outputs = k3_expert_geometry(owner, width, inner)
            blocks, scales = k3_expert_parts(refs.pop(key), refs.pop(owner + ".weight_scale", None), inputs, outputs)
            target = owner + ".weight"
            additions = {owner + ".blocks": blocks, owner + ".scales": scales} if native else {
                target: MxFp4Weight(target, blocks, scales),
            }
            if refs.keys() & (additions.keys() | {target}):
                raise ValueError(f"Conflicting Kimi K3 MXFP4 payload for {owner}")
            refs.update(additions)
    refs.update(trimmed)
    return CheckpointIndexView(refs)
