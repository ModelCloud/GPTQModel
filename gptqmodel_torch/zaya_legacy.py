# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original Zyphra checkpoints store attention and expert blocks as separate layers."""

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .llama import _positive_int


_ATTENTION_NAMES = {
    "conv_qk.0": "qkv_proj.conv_qk_depthwise",
    "conv_qk.1": "qkv_proj.conv_qk_grouped",
    "linear_q": "qkv_proj.q_proj",
    "linear_k": "qkv_proj.k_proj",
    "val_proj1": "qkv_proj.v_proj_current",
    "val_proj2": "qkv_proj.v_proj_delayed",
}
_ROUTER_NAMES = {
    "rmsnorm_eda.weight": "router_mlp.norm.weight",
    "router_mlp.0.weight": "router_mlp.fc1.weight",
    "router_mlp.0.bias": "router_mlp.fc1.bias",
    "router_mlp.2.weight": "router_mlp.fc2.weight",
    "router_mlp.2.bias": "router_mlp.fc2.bias",
    "router_mlp.4.weight": "router_mlp.out_proj.weight",
}


def _pair_value(values, count, active, inactive, name):
    if (
        not isinstance(values, list) or len(values) != count
        or any(value != inactive for value in values[1 - active::2])
        or len(set(values[active::2])) != 1
    ):
        raise ValueError(f"ZAYA1 legacy {name} must agree across blocks of its type")
    return values[active]


def normalize_zaya_legacy_config(config):
    paired_types = config.get("zaya_layers")
    if paired_types is None:
        count = _positive_int(config["num_hidden_layers"], "num_hidden_layers")
        ffn, experts = config["ffn_hidden_size"], config["num_experts"]
        query_heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    else:
        # The pretraining exports publish their physical layout in zaya_layers.
        count = len(paired_types)
        experts = _pair_value(paired_types, count, 1, "a", "zaya_layers")
        ffn = _pair_value(config["ffn_hidden_size_list"], count, 1, 0, "ffn_hidden_size_list")
        query_heads = _pair_value(config["cca_num_q_heads"], count, 0, 0, "cca_num_q_heads")
        kv_heads = _pair_value(config["num_query_groups_list"], count, 0, 0, "num_query_groups_list")
    _positive_int(ffn, "ffn_hidden_size")
    if count % 2 or ffn % 2 or not config.get("cca") or not config.get("zaya_use_mod"):
        raise ValueError("ZAYA1 legacy layout requires CCA attention and paired evolving expert blocks")
    routers = config["zaya_mlp_expansion"]
    if isinstance(routers, list):
        routers = _pair_value(routers, count, 1, 0, "zaya_mlp_expansion")
    local = config.get("swa_layers", [0] * count)
    if (
        not isinstance(local, list) or len(local) != count or any(local[1::2])
        or any(type(window) is not int or window < 0 for window in local)
    ):
        raise ValueError("ZAYA1 legacy sliding windows must be declared on attention blocks")
    windows = set(local) - {0}
    if len(windows) > 1:
        raise ValueError("ZAYA1 requires one sliding window across its local layers")
    parameters = {
        kind: {"rope_type": "default", "rope_theta": theta}
        for kind, theta in {
            "hybrid": config["rope_theta"], "hybrid_sliding": config.get("swa_rotary_base", 10000),
        }.items()
    }
    return {
        **config,
        "num_hidden_layers": count // 2,
        "layer_types": ["hybrid_sliding" if window else "hybrid" for window in local[::2]],
        # The original windows include a query's key at exactly this distance.
        "sliding_window": next(iter(windows)) + 1 if windows else None,
        "num_experts": experts,
        "num_experts_per_tok": config["moe_router_topk"],
        "num_attention_heads": query_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": config.get("head_dim", config.get("kv_channels", 128)),
        "moe_intermediate_size": ffn // 2,
        "rms_norm_eps": config["norm_epsilon"],
        "router_hidden_size": routers,
        "rope_parameters": parameters,
    }


def _legacy_key(name, depth):
    if name == "model.final_norm.weight":
        return "model.norm.weight"
    if name.startswith("model.res_scale."):
        leaf = name.removeprefix("model.res_scale.")
        return f"model.layers.{depth - 1}.post_mlp_residual_scale.{leaf}"

    parts = name.split(".", 3)
    if len(parts) != 4 or parts[:2] != ["model", "layers"] or not parts[2].isdigit():
        return name
    physical, leaf = int(parts[2]), parts[3]
    index, expert_layer = divmod(physical, 2)
    prefix = f"model.layers.{index}."
    if leaf.startswith("input_norm."):
        norm = "post_attention_layernorm" if expert_layer else "input_layernorm"
        return prefix + norm + "." + leaf.removeprefix("input_norm.")
    if leaf.startswith("res_scale."):
        field = leaf.removeprefix("res_scale.")
        if expert_layer:
            return prefix + "post_attention_residual_scale." + field
        if index:
            return f"model.layers.{index - 1}.post_mlp_residual_scale.{field}"
        return "model.input_" + field
    if not expert_layer and leaf.startswith("self_attn.qkv."):
        projection = leaf.removeprefix("self_attn.qkv.")
        if projection == "temp":
            return prefix + "self_attn.qk_norm.temp"
        owner, _, field = projection.rpartition(".")
        mapped = _ATTENTION_NAMES.get(owner)
        return prefix + f"self_attn.{mapped}.{field}" if mapped is not None else name
    router = "zaya_block.router."
    if expert_layer and leaf.startswith(router):
        field = leaf.removeprefix(router)
        return prefix + "mlp.gate." + _ROUTER_NAMES.get(field, field)
    experts = "zaya_block.experts.local_experts."
    if expert_layer and leaf.startswith(experts):
        field = leaf.removeprefix(experts)
        return prefix + "mlp.experts." + field.replace(".linear_fc1.", ".gate_up_proj.").replace(".linear_fc2.", ".down_proj.")
    if not expert_layer:
        return prefix + leaf
    return name


def normalize_zaya_legacy_index(index, config):
    depth, count = config["num_hidden_layers"], config["num_experts"]
    width, inner = config["hidden_size"], config["moe_intermediate_size"]
    legacy = rename_checkpoint_keys(index, lambda key: _legacy_key(key, depth), "ZAYA1 legacy")
    refs = dict(legacy.refs)
    for layer in range(depth):
        for expert in range(count):
            prefix = f"model.layers.{layer}.mlp.experts.{expert}."
            targets = ((prefix + "gate_proj.weight", inner), (prefix + "up_proj.weight", inner))
            split_checkpoint_rows(refs, prefix + "gate_up_proj.weight", targets, (width,))
    return CheckpointIndexView(refs)
