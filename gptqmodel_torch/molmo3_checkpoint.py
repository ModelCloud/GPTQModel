# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate Molmo3 release safetensors to the package's split decoder layout."""

from .checkpoint import CheckpointIndexView, JoinedCheckpointRows, rename_checkpoint_keys, split_checkpoint_rows


_TEXT_NAMES = {
    "attn_norm": "input_layernorm",
    "attn_out": "self_attn.out",
    "q_norm": "self_attn.q_norm",
    "k_norm": "self_attn.k_norm",
    "ff_norm": "post_attention_layernorm",
    "ff_out": "mlp.down",
}
_VISION_NAMES = {
    "attention_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "feed_forward.w1": "mlp.up",
    "feed_forward.w2": "mlp.down",
    "attention.wq": "self_attn.q",
    "attention.wk": "self_attn.k",
    "attention.wv": "self_attn.v",
    "attention.wo": "self_attn.out",
}
_PROJECTOR_NAMES = {
    "image_projector.w1": "image_projector.gate",
    "image_projector.w2": "image_projector.down",
    "image_projector.w3": "image_projector.up",
    **{f"image_pooling_2d.w{part}": f"image_pooling_2d.{part}" for part in "qkv"},
}
# These exact checkpoint owners are retained by the converter for integrated
# consumers. The standalone token decoder never materializes their tensors.
_GROUNDING_NAMES = {
    "build_location_embeddings": "grounding_embed.location_embedding",
    "build_subpatch_embeddings": "grounding_embed.subpatch_embedding",
    "subpatch_hidden": "grounding_subpatch_proj.proj",
    "x_norm": "grounding.norm",
    "patch_k": "grounding.image_encoder.pooled_patch_k_proj",
    "subpatch_conv.conv": "grounding.image_encoder.subpatch_conv.conv",
    "subpatch_conv.proj": "grounding.image_encoder.subpatch_conv.proj",
    "mask_affinity.conv": "grounding.image_encoder.mask_affinity.conv",
    "subpatch_loc_k.w_in1": "grounding.image_encoder.subpatch_location_k_mlp.subpatch_gate_up_proj",
    "subpatch_loc_k.w_in2": "grounding.image_encoder.subpatch_location_k_mlp.pooled_patch_gate_up_proj",
    "subpatch_loc_k.w_out": "grounding.image_encoder.subpatch_location_k_mlp.down",
    "patch_q": "grounding.head.pooled_patch_q_proj",
    "subpatch_q": "grounding.head.subpatch_q_proj",
    "mask_q": "grounding.head.mask_q_proj",
    "loc_q": "grounding.head.location_classifier",
}
_AUX_BIAS_FREE = frozenset({"build_location_embeddings", "x_norm", "subpatch_loc_k.w_in1", "subpatch_loc_k.w_in2"})
GROUNDING_KEYS = frozenset(
    f"model.{target}.{suffix}"
    for source, target in _GROUNDING_NAMES.items()
    for suffix in (("weight",) if source in _AUX_BIAS_FREE else ("weight", "bias"))
)


def _canonical_key(key):
    if not key.startswith("model."):
        return key
    name = key.removeprefix("model.")
    owner, _, leaf = name.rpartition(".")
    if name == "vit.positional_embedding":
        return "model.vision_tower.positional_embedding"
    if name.startswith("transformer.ln_f."):
        return f"model.language_model.norm.{leaf}"
    if name.startswith("transformer.blocks."):
        layer, _, source = owner.removeprefix("transformer.blocks.").partition(".")
        return f"model.language_model.layers.{layer}.{_TEXT_NAMES.get(source, source)}.{leaf}"
    if name.startswith("vit.transformer.resblocks."):
        layer, _, source = owner.removeprefix("vit.transformer.resblocks.").partition(".")
        return f"model.vision_tower.layers.{layer}.{_VISION_NAMES.get(source, source)}.{leaf}"
    if name.startswith("connector."):
        source = owner.removeprefix("connector.")
        return f"model.multi_modal_projector.{_PROJECTOR_NAMES.get(source, source)}.{leaf}"
    if owner == "vit.patch_embedding":
        return f"model.vision_tower.patch_embedding.{leaf}"
    if owner == "subpatch_pos_embed.proj":
        return f"model.patch_position_embedding.proj.{leaf}"
    if owner in _GROUNDING_NAMES:
        return f"model.{_GROUNDING_NAMES[owner]}.{leaf}"
    return key


def normalize_molmo3_index(index, config):
    index = rename_checkpoint_keys(index, _canonical_key, "Molmo3")
    refs = dict(index.refs)
    width = config["hidden_size"]
    kv = config["key_value_heads"] * config["head_dim"]
    q = config["attention_heads"] * config["head_dim"]
    channels = config["intermediate_size"]
    for i in range(config["layers_hidden"]):
        prefix = f"model.language_model.layers.{i}."
        split_checkpoint_rows(refs, prefix + "att_proj.weight", [
            (prefix + f"self_attn.{part}.weight", count) for part, count in (("q", q), ("k", kv), ("v", kv))
        ], (width,))
        split_checkpoint_rows(refs, prefix + "ff_proj.weight", [
            (prefix + f"mlp.{part}.weight", channels) for part in ("up", "gate")
        ], (width,))
    base = refs.pop("model.transformer.wte.embedding", None)
    extra = refs.pop("model.transformer.wte.new_embedding", None)
    if base is not None or extra is not None:
        target = "model.language_model.token_embedding.weight"
        if (
            base is None or extra is None or target in refs or base.dtype != extra.dtype
            or base.shape[1:] != (width,) or extra.shape[1:] != (width,)
            or base.shape[0] + extra.shape[0] != config["vocab"]
        ):
            raise ValueError("Invalid or mixed Molmo3 split embedding tables")
        refs[target] = JoinedCheckpointRows(target, (base, extra), (config["vocab"], width), base.dtype)
    return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
