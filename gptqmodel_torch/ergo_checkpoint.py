# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map Amazon's Ergo tensors and expose bounded routed expert projections."""

from dataclasses import replace

import torch

from .checkpoint import (
    _FLOAT_TYPES,
    CheckpointIndexView,
    TransposedCheckpointWeight,
    rename_checkpoint_keys,
    split_checkpoint_rows,
)
from .mx import MxFp4Weight


def is_native_ergo(config):
    quant = config.get("quantization_config")
    return config.get("model_type") == "ergo" and isinstance(quant, dict) and quant.get("quant_method") == "mxfp4"


def ergo_release_weights(layer_types, *, native):
    yield "model.embed_tokens.weight", "tok_embeddings.weight", False
    yield "model.norm.weight", "norm.weight", False
    yield "lm_head.weight", "output.weight", False
    for i, kind in enumerate(layer_types):
        names = [
            ("self_attn.qkv_proj.weight", "attention.wqkv.weight", False),
            ("self_attn.o_proj.weight", "attention.wo.weight", False),
            ("self_attn.q_norm.weight", "attention.q_norm.weight", False),
            ("self_attn.k_norm.weight", "attention.k_norm.weight", False),
            ("input_layernorm.weight", "attention_norm.weight", False),
            ("post_attn_layernorm.weight", "post_attention_norm.weight", False),
            ("pre_feedforward_layernorm.weight", "ffn_norm.weight", False),
            ("post_feedforward_layernorm.weight", "post_ffn_norm.weight", False),
            ("attn_residual_gate.weight", "post_attention_residual.scale", False),
            ("feedforward_residual_gate.weight", "post_ffn_residual.scale", False),
        ]
        if kind == "dense":
            names.extend([("mlp.up_proj.weight", "feed_forward.up.weight", False),
                          ("mlp.down_proj.weight", "feed_forward.down.weight", False)])
        else:
            names.extend([
                ("mlp.router.linear.weight", "feed_forward.gate_kernel", True),
                ("mlp.router.e_score_correction_bias", "feed_forward.router_bias", False),
                ("mlp.shared_experts.norm.weight", "feed_forward.shared_expert_output_norm.scale", False),
                ("mlp.experts.post_expert_norm.weight", "feed_forward.expert_output_norm.scale", False),
            ])
            for p in ("up_proj", "down_proj"):
                names.append((f"mlp.shared_experts.{p}.weight", f"feed_forward.shared_{p}", True))
                names.append((f"mlp.experts.{p}", f"feed_forward.{p}", False))
                if native:
                    names.append((f"mlp.experts.{p}_scale", f"feed_forward.{p}_scale", False))
        for runtime, source, transpose in names:
            yield f"model.layers.{i}.{runtime}", f"layers.{i}.{source}", transpose


def _split(refs, name, names, shape, dtypes):
    if name not in refs or refs[name].dtype not in dtypes:
        raise ValueError(f"Missing or invalid Ergo expert tensor {name}")
    split_checkpoint_rows(refs, name, [(key, 1) for key in names], shape, drop_row_axis=True)


def _expert_projections(refs, prefix, name, count, inputs, outputs, native):
    bank = prefix + name
    has_scales = bank + "_scale" in refs
    if bank not in refs and not has_scales:
        return
    keys = [f"{prefix}{expert}.{name}" for expert in range(count)]
    weights = [key + ".weight" for key in keys]
    if not has_scales and not native:
        _split(refs, bank, weights, (inputs, outputs), _FLOAT_TYPES)
        for key in weights:
            refs[key] = TransposedCheckpointWeight(key, refs[key])
        return
    if inputs % 32:
        raise ValueError(f"Invalid MXFP4 projection width for {bank}")
    blocks = [key + ".blocks" for key in keys]
    scales = [key + ".scales" for key in keys]
    _split(refs, bank, blocks, (outputs, inputs // 2), (torch.uint8,))
    _split(refs, bank + "_scale", scales, (outputs, inputs // 32), (torch.uint8,))
    for weight_key, block_key, scale_key in zip(weights, blocks, scales, strict=True):
        if native:
            part = refs[block_key]
            wire = part.wire._replace(shape=(outputs, inputs // 32, 16))
            refs[block_key] = replace(part, wire=wire)
        else:
            if weight_key in refs:
                raise ValueError(f"Conflicting Ergo checkpoint tensors for {weight_key}")
            refs[weight_key] = MxFp4Weight(weight_key, refs.pop(block_key), refs.pop(scale_key))


def normalize_ergo_index(index, config, *, native):
    index = rename_checkpoint_keys(
        index, lambda name: name.replace(".attention_residual_gate.", ".attn_residual_gate."), "Ergo"
    )
    refs = dict(index.refs)
    types = config["mlp_layer_types"]
    for key, source, transpose in ergo_release_weights(types, native=True):
        if source in refs:
            if key in refs:
                raise ValueError(f"Conflicting Ergo checkpoint tensors for {key}")
            ref = refs.pop(source)
            refs[key] = TransposedCheckpointWeight(key, ref) if transpose else ref
    width, inner, count = config["hidden_size"], config["moe_intermediate_size"], config["experts"]
    for i, kind in enumerate(types):
        if kind == "dense":
            continue
        prefix = f"model.layers.{i}.mlp.experts."
        norm = prefix + "post_expert_norm.weight"
        if norm in refs:
            _split(refs, norm, [f"{prefix}{expert}.norm.weight" for expert in range(count)], (width,), _FLOAT_TYPES)
        _expert_projections(refs, prefix, "up_proj", count, width, inner, native)
        _expert_projections(refs, prefix, "down_proj", count, inner, width, native)
    return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
