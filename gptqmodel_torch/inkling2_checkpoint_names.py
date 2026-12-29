# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
"""Published Inkling 2 tensor names shared by standalone and integrated loading."""

import pcre


#: Vision tower names.
_VISION_RENAMES = [
    (r"^model\.visual\.backbone\.embeddings\.", "model.vision_tower.embeddings."),
    (r"^model\.visual\.backbone\.ln_pre\.", "model.vision_tower.pre_layernorm."),
    (r"^model\.visual\.backbone\.layers\.", "model.vision_tower.layers."),
    (r"^model\.visual\.proj_in\.", "model.vision_tower.merger.linear_1."),
    (r"^model\.visual\.proj_out\.", "model.vision_tower.merger.linear_2."),
    (r"\.embeddings\.position_embedding$", ".embeddings.position_embedding.weight"),
    (r"(vision_tower\.layers\.\d+)\.ln_1\.", r"\1.layernorm_before."),
    (r"(vision_tower\.layers\.\d+)\.ln_2\.", r"\1.layernorm_after."),
    (r"(vision_tower\.layers\.\d+)\.mlp\.c_fc\.", r"\1.mlp.fc1."),
    (r"(vision_tower\.layers\.\d+)\.mlp\.c_proj\.", r"\1.mlp.fc2."),
    (r"(vision_tower\.layers\.\d+)\.ls_1\.gamma$", r"\1.lambda_1"),
    (r"(vision_tower\.layers\.\d+)\.ls_2\.gamma$", r"\1.lambda_2"),
]

#: Attention block names.
_ATTENTION_RENAMES = [
    (r"\.attn\.wq_du\.", ".self_attn.q.linear."),
    (r"\.attn\.wk_dv\.", ".self_attn.k.linear."),
    (r"\.attn\.wv_dv\.", ".self_attn.v.linear."),
    (r"\.attn\.wo_ud\.", ".self_attn.out.linear."),
    (r"\.attn\.gate_attn\.", ".self_attn.out.gate."),
    (r"\.attn\.wr_du\.", ".self_attn.relative_position_bias.linear."),
    (r"\.attn\.rel_logits_proj\.", ".self_attn.relative_position_bias."),
    (r"\.attn\.q_l2_clip\.", ".self_attn.q.norm."),
    (r"\.attn\.rel_l2_clip\.", ".self_attn.relative_position_bias.norm."),
    (r"\.attn\.attn_sink_proj\.", ".self_attn.sink_proj."),
    (r"\.attn\.k_sconv\.", ".self_attn.k.sconv."),
    (r"\.attn\.v_sconv\.", ".self_attn.v.sconv."),
    (r"\.attn_sconv\.", ".post_attn_convolution."),
    (r"\.mlp_sconv\.", ".post_mlp_convolution."),
    (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.mlp_norm\.", ".post_attn_layernorm."),
    (r"\.(q|k|v)_input_norm\.", r".\1_input_layernorm."),
    # short-convolution leaves, after the wrappers above have been renamed
    (r"(sconv|convolution)\.weight$", r"\1.conv1d.weight"),
    (r"(sconv|convolution)\.static_w$", r"\1.static_weight"),
    (r"(sconv|convolution)\.weight_proj$", r"\1.weight_proj.weight"),
]

#: Message gates, router bias and the packed-expert containers.
_GATE_AND_EXPERT_RENAMES = [
    (r"\.controllers\.attn\.", ".q_message_gate."),
    (r"\.controllers\.k\.", ".k_message_gate."),
    (r"\.controllers\.v\.", ".v_message_gate."),
    (r"\.controllers\.mlp\.", ".mlp_message_gate."),
    # Only the message gates use the `down_weight` spelling. The packed
    # experts also end in `down_weight` after their own rename, so these rules
    # must not fire on them. They are spelled out per gate instead of using one
    # alternation because the runtime->checkpoint walker derives its reverse
    # target regex from this pattern and drops non-capturing groups.
    (r"\.q_message_gate\.down_weight$", ".q_message_gate.down.weight"),
    (r"\.k_message_gate\.down_weight$", ".k_message_gate.down.weight"),
    (r"\.v_message_gate\.down_weight$", ".v_message_gate.down.weight"),
    (r"\.mlp_message_gate\.down_weight$", ".mlp_message_gate.down.weight"),
    # Transformers' released inkling2 modules already spell the gate as
    # ``down_proj``; the runtime uses the canonical ``down``.
    (r"\.(q|k|v|mlp)_message_gate\.down_proj\.", r".\1_message_gate.down."),
    (r"\.gain_weight$", ".message_gate_proj.weight"),
    (r"\.forget_weight$", ".forget_gate_proj.weight"),
    (r"\.mlp\.gate\.bias$", ".mlp.gate.e_score_correction_bias"),
    (r"\.w13_weight$", ".gate_up_weight"),
    (r"\.w13_weight_scale$", ".gate_up_scales"),
    (r"\.w13_weight_amax$", ".gate_up_amax"),
    (r"\.w13_weight_outer_scale_denominator$", ".gate_up_outer_scale"),
    (r"\.w2_weight$", ".down_weight"),
    (r"\.w2_weight_scale$", ".down_scales"),
    (r"\.w2_weight_amax$", ".down_amax"),
    (r"\.w2_weight_outer_scale_denominator$", ".down_outer_scale"),
]



_RELEASE_RENAMES = tuple(
    (pcre.compile(pattern), target) for pattern, target in (*_VISION_RENAMES, *_ATTENTION_RENAMES, *_GATE_AND_EXPERT_RENAMES)
)


def release_key(name, *, composite):
    name = name.replace(".attention_input.", ".attn_input.")
    if name == "model.llm.unembed.weight":
        return "lm_head.weight"
    backbone = "model.language_model" if composite else "model"
    if name.startswith("model.llm."):
        name = backbone + name.removeprefix("model.llm")
    if name.startswith(backbone + ".embed_norm."):
        name = name.replace(".embed_norm.", ".embed_tokens.embed_norm.", 1)
    if name == backbone + ".embed.weight":
        return backbone + ".embed_tokens.weight"
    for kind, target, shift in (("attn", "attn_input", 1), ("mlp", "mlp_input", 0)):
        source = backbone + f".attn_res.{kind}_queries."
        if name.startswith(source) and name[len(source):].isdecimal():
            return backbone + f".layers.{int(name[len(source):]) + shift}.{target}.query"
    suffixes = {
        "attn_res.output_query": "final_input.query",
        "middle_cycle_cross_pass_queries": "message_input.query",
        "middle_cycle_cross_pass_kv_queries": "message_input.kv_query",
    }
    suffix = suffixes.get(name.removeprefix(backbone + "."))
    if suffix is not None:
        return backbone + "." + suffix
    for pattern, target in _RELEASE_RENAMES:
        name = pattern.sub(target, name)
    return name
