# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded views of publisher Inkling projections and canonical checkpoint keys."""

import pcre

from .checkpoint import CheckpointIndexView, InterleavedCheckpointRows, rename_checkpoint_keys, split_checkpoint_rows
from .dimensions import model_dimensions
from .mixtral import normalize_expert_index


_ORIGINAL_PROJECTIONS = {
    "wq_du": "q_proj", "wk_dv": "k_proj", "wv_dv": "v_proj", "wr_du": "r_proj", "wo_ud": "o_proj",
    "k_sconv": "k_sconv.conv1d", "v_sconv": "v_sconv.conv1d",
}


def inkling_checkpoint_config(config, index):
    config = model_dimensions(config)
    text = config.get("text_config", config)
    vocabulary = text["vocabulary"]
    padded = vocabulary.embedding_rows
    visible = vocabulary.visible_tokens
    head = index.refs.get("lm_head.weight") or index.refs.get("model.llm.unembed.weight")
    if head is None:
        rows = padded if text.get("tie_word_embeddings") or config.get("tie_word_embeddings") else vocabulary.output_rows
    else:
        if len(head.shape) != 2 or head.shape[0] not in (padded, visible, vocabulary.output_rows):
            raise ValueError("Inkling LM head does not match its padded or visible vocabulary")
        rows = head.shape[0]
    if rows != vocabulary.output_rows:
        text["vocabulary"] = vocabulary.with_output_rows(rows)
    return config


def _canonical_name(name, backbone):
    name = {
        "model.llm.embed.weight": f"{backbone}.embed_tokens.weight",
        "model.llm.embed_norm.weight": f"{backbone}.embed_tokens.embed_norm.weight",
        "model.llm.norm.weight": f"{backbone}.norm.weight",
        "model.llm.unembed.weight": "lm_head.weight",
        "model.audio.encoder.weight": "model.audio_tower.embed_tokens.weight",
        "model.audio.final_norm.weight": "model.audio_tower.norm.weight",
        "model.audio_tower.embed_audio_tokens.embed_audio_tokens.weight": "model.audio_tower.embed_tokens.weight",
    }.get(name, name)
    if m := pcre.fullmatch(r"model\.visual\.layers\.(linear|norm)_(\d+)\.weight", name):
        target = "projection" if m[1] == "linear" else "layer_norm"
        return f"model.vision_tower.encoder_layers.{m[2]}.{target}.weight"
    if name == "model.visual.final_norm.weight":
        return "model.vision_tower.final_norm.weight"
    if not name.startswith("model.llm.layers."):
        return name
    name = f"{backbone}.layers." + name.removeprefix("model.llm.layers.")
    if ".attn." in name:
        root, leaf = name.split(".attn.", 1)
        projection, _, suffix = leaf.partition(".")
        return f"{root}.self_attn.{_ORIGINAL_PROJECTIONS.get(projection, projection)}.{suffix}"
    for old, new in (
        (".mlp.w2_md.weight", ".mlp.down_proj.weight"),
        (".mlp.gate.bias", ".mlp.gate.e_score_correction_bias"),
        (".attn_sconv.weight", ".attn_sconv.conv1d.weight"),
        (".mlp_sconv.weight", ".mlp_sconv.conv1d.weight"),
        (".attn_norm.weight", ".input_layernorm.weight"),
        (".mlp_norm.weight", ".post_attention_layernorm.weight"),
        (".mlp.shared_experts.shared_w2_weight", ".mlp.shared_experts.down_proj"),
    ):
        if name.endswith(old):
            return name.removesuffix(old) + new
    return name


def _deinterleave(refs, source, targets, shape, *, axis=0):
    value = refs.pop(source, None)
    if value is None:
        return
    if value.shape != shape or any(key in refs for key in targets):
        raise ValueError(f"Invalid or conflicting Inkling gate/up rows for {source}")
    for offset, key in enumerate(targets):
        refs[key] = InterleavedCheckpointRows(key, value, offset, axis)


def normalize_inkling_index(index, config, *, backbone):
    index = rename_checkpoint_keys(index, lambda name: _canonical_name(name, backbone), "Inkling")
    refs = dict(index.refs)
    count, shared = config["n_routed_experts"], config["n_shared_experts"]
    width, inner = config["hidden_size"], config["moe_intermediate_size"]
    layers = f"{backbone}.layers"
    for i, kind in enumerate(config["mlp_layer_types"]):
        owner = f"{layers}.{i}.mlp"
        if kind == "dense":
            targets = tuple(f"{owner}.{part}_proj.weight" for part in ("gate", "up"))
            _deinterleave(refs, owner + ".w13_dn.weight", targets, (config["intermediate_size"] * 2, width))
            continue
        bank = owner + ".experts"
        for leaf, shape in (("w13_weight", (2 * inner, width)), ("w2_weight", (width, inner))):
            target = "interleaved" if leaf == "w13_weight" else "down_proj.weight"
            destinations = [(f"{bank}.{n}.{target}", 1) for n in range(count)]
            split_checkpoint_rows(refs, f"{bank}.{leaf}", destinations, shape, drop_row_axis=True)
        for n in range(count):
            expert = f"{bank}.{n}"
            targets = tuple(f"{expert}.{part}_proj.weight" for part in ("gate", "up"))
            _deinterleave(refs, expert + ".interleaved", targets, (2 * inner, width))
        shared_bank = owner + ".shared_experts"
        targets = tuple(f"{shared_bank}.{part}_proj" for part in ("gate", "up"))
        _deinterleave(refs, shared_bank + ".shared_w13_weight", targets, (shared, 2 * inner, width), axis=1)
    index = index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
    return normalize_expert_index(index, count, width, inner, "Inkling", layers=layers)
