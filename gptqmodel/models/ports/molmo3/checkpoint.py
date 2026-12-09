# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from transformers.core_model_loading import Chunk, Concatenate, Split, WeightConverter, WeightRenaming


def checkpoint_mapping():
    """Translate AllenAI's stored tensor owners to the local modules."""
    vision_layer = r"vit\.transformer\.resblocks\.(\d+)"
    text_layer = r"transformer\.blocks\.(\d+)"
    vision_runtime = r"vision_tower.layers.\1"
    text_runtime = r"language_model.layers.\1"
    projections = {
        "attn_norm": "input_layernorm",
        "ff_norm": "post_attention_layernorm",
        "attn_out": "self_attn.o_proj",
        "q_norm": "self_attn.q_norm",
        "k_norm": "self_attn.k_norm",
        "ff_out": "mlp.down_proj",
    }
    names = {
        "vit.patch_embedding": "vision_tower.patch_embedding",
        "vit.positional_embedding": "vision_tower.positional_embedding",
        "transformer.ln_f": "language_model.norm",
        "connector.positional_embeddings": "multi_modal_projector.positional_embeddings",
        "subpatch_pos_embed": "patch_position_embedding",
        "subpatch_hidden": "grounding_subpatch_proj.proj",
        "build_subpatch_embeddings": "grounding_embed.subpatch_embedding",
        "build_location_embeddings": "grounding_embed.location_embedding",
        "x_norm": "grounding.norm",
        "subpatch_conv": "grounding.image_encoder.subpatch_conv",
        "mask_affinity": "grounding.image_encoder.mask_affinity",
        "patch_k": "grounding.image_encoder.pooled_patch_k_proj",
        "patch_q": "grounding.head.pooled_patch_q_proj",
        "subpatch_q": "grounding.head.subpatch_q_proj",
        "mask_q": "grounding.head.mask_q_proj",
        "loc_q": "grounding.head.location_classifier",
    }
    rules = []
    for letter in "qkvo":
        rules.append(WeightRenaming(rf"{vision_layer}\.attention\.w{letter}\.", rf"{vision_runtime}.self_attn.{letter}_proj."))
    for letter in "qkv":
        rules.append(WeightRenaming(rf"connector\.image_pooling_2d\.w{letter}\.", f"multi_modal_projector.image_pooling_2d.{letter}_proj."))
    for n, dest in enumerate(("gate", "down", "up"), 1):
        rules.append(WeightRenaming(rf"connector\.image_projector\.w{n}\.", f"multi_modal_projector.image_projector.{dest}_proj."))
    for n, layer in enumerate(("attention", "ffn"), 1):
        rules.append(WeightRenaming(rf"{vision_layer}\.{layer}_norm\.", rf"{vision_runtime}.layer_norm{n}."))
        rules.append(WeightRenaming(rf"{vision_layer}\.feed_forward\.w{n}\.", rf"{vision_runtime}.mlp.fc{n}."))
    for source, dest in projections.items():
        rules.append(WeightRenaming(rf"{text_layer}\.{source}\.", rf"{text_runtime}.{dest}."))
    for source, dest in zip(("w_in1", "w_in2", "w_out"), ("subpatch_gate_up_proj", "pooled_patch_gate_up_proj", "down_proj")):
        rules.append(WeightRenaming(f"subpatch_loc_k\\.{source}\\.", f"grounding.image_encoder.subpatch_location_k_mlp.{dest}."))
    for source, dest in names.items():
        # Include the preceding separator to distinguish patch_q from subpatch_q
        # and prevent a rule from matching names already translated by others.
        path = source.replace(".", r"\.")
        rules.append(WeightRenaming(rf"(?<=\.){path}(?=\.|$)", dest))
    rules.extend((
        WeightRenaming(r"transformer\.blocks\.", "language_model.layers."),
        WeightRenaming(r"transformer\.wte\.", "language_model.wte."),
        WeightConverter("att_proj.weight", [f"self_attn.{letter}_proj.weight" for letter in "qkv"], operations=[Split(dim=0)]),
        WeightConverter("ff_proj.weight", ["mlp.up_proj.weight", "mlp.gate_proj.weight"], operations=[Chunk(dim=0)]),
        WeightConverter(
            ["language_model.wte.embedding", "language_model.wte.new_embedding"],
            "language_model.embed_tokens.weight", operations=[Concatenate(dim=0)],
        ),
    ))
    return rules
