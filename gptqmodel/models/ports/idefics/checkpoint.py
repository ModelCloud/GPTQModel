# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve the released IDEFICS text, vision and Flamingo tensor paths."""

from gptqmodel_torch.attention_keys import canonicalize_attn_key
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_container_key


_PERCEIVER_SUFFIXES = {
    "0.context_layer_norm": "cross_attn.context_layernorm",
    "0.latents_layer_norm": "cross_attn.latents_layernorm",
    "0.q_layer_norm": "cross_attn.q_norm",
    "0.k_layer_norm": "cross_attn.k_norm",
    "0.q_proj": "cross_attn.q",
    "0.k_proj": "cross_attn.k",
    "0.v_proj": "cross_attn.v",
    "0.output_proj": "cross_attn.out",
    "1.ln": "post_attn_layernorm",
    "1.fc": "mlp.up",
    "1.c_proj": "mlp.down",
}

_GATE_SUFFIXES = {
    "alpha_cross_attn": "attn_gate",
    "alpha_dense": "mlp_gate",
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attn_layernorm.weight",
    "cross_attn.q_proj.weight": "cross_attn.q.weight",
    "cross_attn.k_proj.weight": "cross_attn.k.weight",
    "cross_attn.v_proj.weight": "cross_attn.v.weight",
    "cross_attn.o_proj.weight": "cross_attn.out.weight",
    "cross_attn.q_layer_norm.weight": "cross_attn.q_norm.weight",
    "cross_attn.k_layer_norm.weight": "cross_attn.k_norm.weight",
    "mlp.gate_proj.weight": "mlp.gate.weight",
    "mlp.up_proj.weight": "mlp.up.weight",
    "mlp.down_proj.weight": "mlp.down.weight",
}


def gate_checkpoint_keys(config):
    """Translate archived gate ordinals to the decoder layers that run them."""
    for index in range(0, config.layers_hidden, config.cross_layer_interval):
        ordinal = index // config.cross_layer_interval
        for source, runtime in _GATE_SUFFIXES.items():
            if not config.qk_layer_norms and runtime.startswith(("cross_attn.q_norm.", "cross_attn.k_norm.")):
                continue
            yield f"model.gated_cross_attn_layers.{ordinal}.{source}", f"model.layers.{index}.gated_cross_attn.{runtime}"


def checkpoint_key(name):
    if name.endswith(".gated_cross_attn.attention_gate"):
        return name.removesuffix("attention_gate") + "attn_gate"
    if name == "lm_head.additional_fc.weight":
        return "lm_head.additional_output.weight"
    root = "model." if name.startswith("model.") else ""
    prefix = root + "perceiver_resampler."
    if name.startswith(prefix):
        suffix = name.removeprefix(prefix)
        if suffix.startswith("blocks."):
            _, layer, rest = suffix.split(".", 2)
            owner, _, parameter = rest.rpartition(".")
            if owner in _PERCEIVER_SUFFIXES:
                return f"{prefix}layers.{layer}.{_PERCEIVER_SUFFIXES[owner]}.{parameter}"
        if suffix.startswith("layer_norm."):
            return prefix + "final_layernorm." + suffix.removeprefix("layer_norm.")
    return canonicalize_checkpoint_leaf(canonicalize_attn_key(canonicalize_container_key(name)))


def normalize_checkpoint_state(state_dict, config):
    gates = dict(gate_checkpoint_keys(config))
    gates.update({source.removeprefix("model."): runtime.removeprefix("model.") for source, runtime in tuple(gates.items())})
    normalized = {}
    for source, tensor in state_dict.items():
        runtime = gates.get(source)
        if runtime is None:
            runtime = checkpoint_key(source)
        if runtime in normalized:
            raise ValueError(f"Multiple checkpoint tensors resolve to IDEFICS weight {runtime!r}")
        normalized[runtime] = tensor
    return normalized
