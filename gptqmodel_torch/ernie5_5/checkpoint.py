# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released and canonical ERNIE 5.5 tensor names at the boundary."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TensorSpec:
    key: str
    transpose: bool = False
    alpha_slot: int | None = None


def _attention_leaf(rest):
    if rest == "linear_o_group_proj":
        return "self_attn.wo_a.weight"
    if rest == "linear_o_group_proj_scale_inv":
        return "self_attn.wo_a.scale"
    if rest.startswith("core_attention.compressor."):
        tail = rest[len("core_attention.compressor."):]
        if tail.startswith("linear_wgate."):
            tail = "wgate." + tail[len("linear_wgate."):]
        elif tail.startswith("linear_wkv."):
            tail = "wkv." + tail[len("linear_wkv."):]
        return "self_attn.compressor." + tail
    if rest.startswith("core_attention.indexer."):
        tail = rest[len("core_attention.indexer."):]
        if tail.endswith(".weight_scale_inv"):
            tail = tail[:-len(".weight_scale_inv")] + ".scale"
        return "self_attn.indexer." + tail
    if rest == "core_attention.attn_sink":
        return "self_attn.attn_sink"
    if rest == "core_attention.softmax_offset":
        return "self_attn.attn_sink"
    rules = (
        ("linear_q_down_proj.", "wq_a."),
        ("linear_q_up_proj.", "wq_b."),
        ("q_layernorm.", "q_norm."),
        ("linear_kv_proj.", "wkv."),
        ("kv_layernorm.", "kv_norm."),
        ("linear_o_group_proj", "wo_a."),
        ("o_proj.", "wo_b."),
        ("gate_proj.", "gate."),
        ("vha_postmix_U", "vha_u"),
        ("vha_postmix_V", "vha_v"),
        ("q_a_proj.", "wq_a."),
        ("q_a_layernorm.", "q_norm."),
        ("q_b_proj.", "wq_b."),
        ("kv_a_proj_with_mqa.", "wkv_a."),
        ("kv_a_layernorm.", "kv_norm."),
        ("kv_b_proj.", "wkv_b."),
    )
    for prefix, target in rules:
        if rest.startswith(prefix):
            rest = target + rest[len(prefix):]
            break
    if rest.endswith(".weight_scale_inv"):
        rest = rest[:-len(".weight_scale_inv")] + ".scale"
    if rest.endswith("_scale_inv"):
        rest = rest[:-len("_scale_inv")] + ".scale"
    return "self_attn." + rest


def _moe_leaf(rest):
    was_sparse = rest.startswith("block_sparse_moe.")
    if was_sparse:
        rest = "mlp." + rest[len("block_sparse_moe."):]
    if not rest.startswith("mlp."):
        return rest
    tail = rest[len("mlp."):]
    if tail.startswith("down_proj.") or tail.startswith("gate_proj.") or tail.startswith("up_proj."):
        if tail.endswith(".weight_scale_inv"):
            base = tail[:-len(".weight_scale_inv")]
            base = base.replace("down_proj", "down").replace("gate_proj", "gate").replace("up_proj", "up")
            return "mlp." + base + ".scale"
        base = tail.replace("down_proj", "down").replace("gate_proj", "gate").replace("up_proj", "up")
        return "mlp." + base
    if was_sparse and tail.startswith("e_score_correction_bias"):
        return "mlp.router.e_score_correction_bias"
    if was_sparse and tail.startswith("gate.routed_scaling_factor_param"):
        return "mlp.router.routed_scaling_factor"
    if was_sparse and tail.startswith("gate.weight_1"):
        return "mlp.router.weight_1"
    if was_sparse and tail.startswith("gate.weight"):
        return "mlp.router.weight"
    if tail.startswith("shared_experts."):
        tail = tail[len("shared_experts."):]
        if tail.endswith(".weight_scale_inv"):
            tail = tail[:-len(".weight_scale_inv")]
            tail = tail.replace("w1", "gate").replace("w2", "down").replace("w3", "up")
            return "mlp.shared_experts." + tail + ".scale"
        tail = tail.replace("w1", "gate").replace("w2", "down").replace("w3", "up")
        return "mlp.shared_experts." + tail
    if tail.startswith("experts."):
        head, sep, expert_tail = tail[len("experts."):].partition(".")
        if sep and expert_tail.endswith(".weight_scale_inv"):
            base = expert_tail[:-len(".weight_scale_inv")]
            base = base.replace("w1", "gate").replace("w2", "down").replace("w3", "up")
            return f"mlp.experts.{head}.{base}.scale"
        if sep:
            base = expert_tail.replace("w1", "gate").replace("w2", "down").replace("w3", "up")
            return f"mlp.experts.{head}.{base}"
    if tail.startswith("fc1_latent_proj.weight_scale_inv"):
        return "mlp.fc1_latent_proj.scale"
    if tail.startswith("fc2_latent_proj.weight_scale_inv"):
        return "mlp.fc2_latent_proj.scale"
    if tail.startswith("fc1_latent_proj.weight"):
        return "mlp.fc1_latent_proj.weight"
    if tail.startswith("fc2_latent_proj.weight"):
        return "mlp.fc2_latent_proj.weight"
    if tail.startswith("latent_norm.weight"):
        return "mlp.latent_norm.weight"
    return "mlp." + tail


def _layer_leaf(leaf):
    if leaf.startswith("post_attention_layernorm."):
        return TensorSpec("post_attn_layernorm." + leaf.split(".", 1)[1])
    hyper = (
        ("self_attention_hyper_connection.mapping_proj.weight", "attn_hc.fn", True, None),
        ("self_attention_hyper_connection.bias", "attn_hc.base", False, None),
        ("self_attention_hyper_connection.alpha_pre", "attn_hc.scale", False, 0),
        ("self_attention_hyper_connection.alpha_post", "attn_hc.scale", False, 1),
        ("self_attention_hyper_connection.alpha_res", "attn_hc.scale", False, 2),
        ("mlp_hyper_connection.mapping_proj.weight", "ffn_hc.fn", True, None),
        ("mlp_hyper_connection.bias", "ffn_hc.base", False, None),
        ("mlp_hyper_connection.alpha_pre", "ffn_hc.scale", False, 0),
        ("mlp_hyper_connection.alpha_post", "ffn_hc.scale", False, 1),
        ("mlp_hyper_connection.alpha_res", "ffn_hc.scale", False, 2),
    )
    for prefix, target, transpose, slot in hyper:
        if leaf == prefix:
            return TensorSpec(target, transpose, slot)
    if leaf.startswith("self_attn."):
        return TensorSpec(_attention_leaf(leaf[len("self_attn."):]))
    if leaf.startswith(("mlp.", "block_sparse_moe.")):
        return TensorSpec(_moe_leaf(leaf))
    if leaf.startswith(("input_layernorm.", "post_attn_layernorm.", "attn_hc.", "ffn_hc.", "mlp.")):
        return TensorSpec(leaf)
    return TensorSpec(leaf)


def runtime_key(source):
    """Map one released or canonical tensor name to its runtime owner and slot."""
    if source.startswith("model.layers.") or source.startswith("layers."):
        prefix = "model.layers." if source.startswith("model.layers.") else "layers."
        rest = source[len(prefix):]
        index, _, leaf = rest.partition(".")
        return _join("layers", index, _layer_leaf(leaf))
    if source.startswith("model.mtp.") or source.startswith("mtp."):
        prefix = "model.mtp." if source.startswith("model.mtp.") else "mtp."
        rest = source[len(prefix):]
        if rest.startswith("layers."):
            rest = rest[len("layers."):]
            index, _, leaf = rest.partition(".")
            return _join("mtp.layers", index, _layer_leaf(leaf))
        if rest and rest[0].isdigit():
            index, _, leaf = rest.partition(".")
            return _join("mtp.layers", index, _layer_leaf(leaf))
        if rest.startswith("mhc_contract.hc_head_"):
            leaf = rest[len("mhc_contract.hc_head_"):]
            leaf = {"fn": "fn", "base": "base", "scale": "scale"}.get(leaf, leaf)
            return TensorSpec("mtp.mhc_contract." + leaf, transpose=(leaf == "fn" and source.startswith("model.mtp.")))
        if rest.startswith("feature_projection.weight_scale_inv"):
            return TensorSpec("mtp.feature_projection.scale")
        if rest.startswith(("feature_norm.", "feature_projection.", "mhc_contract.", "final_layernorm.")):
            return TensorSpec("mtp." + rest)
        if rest.startswith("confidence_head."):
            return TensorSpec("mtp." + rest)
        if rest.startswith("markov_head.markov_w1.weight"):
            return TensorSpec("mtp.markov_head.markov_w1.weight", transpose=source.startswith("model.mtp."))
        if rest.startswith("markov_head.markov_w2.weight"):
            return TensorSpec("mtp.markov_head.markov_w2.weight")
        if rest.startswith("norm.weight"):
            return TensorSpec("mtp.final_layernorm.weight")
        return TensorSpec("mtp." + rest)
    if source == "model.embed_tokens.weight":
        return TensorSpec("token_embedding.weight")
    if source == "model.norm.weight":
        return TensorSpec("final_layernorm.weight")
    if source.startswith("model.lm_head."):
        return TensorSpec("lm_head." + source[len("model.lm_head."):])
    if source.startswith("model.mhc_contract.hc_head_"):
        tail = source[len("model.mhc_contract.hc_head_"):]
        if tail == "fn":
            return TensorSpec("mhc_contract.fn", transpose=True)
        if tail in ("base", "scale"):
            return TensorSpec("mhc_contract." + tail)
    root, _, leaf = source.partition(".")
    legacy_roots = {"embed": "token_embedding", "norm": "final_layernorm", "head": "lm_head"}
    if root in legacy_roots:
        return TensorSpec(f"{legacy_roots[root]}.{leaf}")
    return TensorSpec(source)


def _join(prefix, index, spec):
    return TensorSpec(prefix + "." + index + "." + spec.key, spec.transpose, spec.alpha_slot)


def canonical_key(runtime_name):
    """Runtime state-dict names are already canonical exported paths."""
    return runtime_name
