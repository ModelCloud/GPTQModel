# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.molmo3_checkpoint import _GROUNDING_NAMES, _PROJECTOR_NAMES, _TEXT_NAMES, _VISION_NAMES

from ..runtime import Chunk, Concatenate, Split, WeightConverter, WeightRenaming


def checkpoint_mapping():
    """Translate AllenAI's stored tensor owners to the local modules."""
    vision_layer = r"vit\.transformer\.resblocks\.(\d+)"
    text_layer = r"transformer\.blocks\.(\d+)"
    vision_runtime = r"vision_tower.layers.\1"
    text_runtime = r"language_model.layers.\1"
    names = {
        "vit.patch_embedding": "vision_tower.patch_embedding",
        "vit.positional_embedding": "vision_tower.positional_embedding",
        "transformer.ln_f": "language_model.norm",
        "connector.positional_embeddings": "multi_modal_projector.positional_embeddings",
        "subpatch_pos_embed": "patch_position_embedding",
        **_GROUNDING_NAMES,
    }
    rules = []
    for prefix, runtime, projections in (
        (vision_layer, vision_runtime, _VISION_NAMES),
        (r"connector", "multi_modal_projector", _PROJECTOR_NAMES),
        (text_layer, text_runtime, _TEXT_NAMES),
    ):
        for source, dest in projections.items():
            path = source.replace(".", r"\.")
            rules.append(WeightRenaming(rf"{prefix}\.{path}\.", f"{runtime}.{dest}."))
    for source, dest in names.items():
        # Include the preceding separator to distinguish patch_q from subpatch_q
        # and prevent a rule from matching names already translated by others.
        path = source.replace(".", r"\.")
        rules.append(WeightRenaming(rf"(?<=\.){path}(?=\.|$)", dest))
    rules.extend((
        WeightRenaming(r"transformer\.blocks\.", "language_model.layers."),
        WeightRenaming(r"transformer\.wte\.", "language_model.wte."),
        # Hugging Face released checkpoint spelling.
        WeightRenaming(r"\.embed_tokens\.", ".token_embedding."),
        WeightRenaming(r"\.self_attn\.q_proj\.", ".self_attn.q."),
        WeightRenaming(r"\.self_attn\.k_proj\.", ".self_attn.k."),
        WeightRenaming(r"\.self_attn\.v_proj\.", ".self_attn.v."),
        WeightRenaming(r"\.self_attn\.o_proj\.", ".self_attn.out."),
        WeightRenaming(r"\.mlp\.gate_proj\.", ".mlp.gate."),
        WeightRenaming(r"\.mlp\.up_proj\.", ".mlp.up."),
        WeightRenaming(r"\.mlp\.down_proj\.", ".mlp.down."),
        WeightRenaming(r"vision_tower\.layers\.(\d+)\.layer_norm1\.", r"vision_tower.layers.\1.input_layernorm."),
        WeightRenaming(r"vision_tower\.layers\.(\d+)\.layer_norm2\.", r"vision_tower.layers.\1.post_attention_layernorm."),
        WeightRenaming(r"vision_tower\.layers\.(\d+)\.mlp\.fc1\.", r"vision_tower.layers.\1.mlp.up."),
        WeightRenaming(r"vision_tower\.layers\.(\d+)\.mlp\.fc2\.", r"vision_tower.layers.\1.mlp.down."),
        WeightRenaming(r"image_projector\.gate_proj\.", "image_projector.gate."),
        WeightRenaming(r"image_projector\.up_proj\.", "image_projector.up."),
        WeightRenaming(r"image_projector\.down_proj\.", "image_projector.down."),
        WeightRenaming(r"image_pooling_2d\.q_proj\.", "image_pooling_2d.q."),
        WeightRenaming(r"image_pooling_2d\.k_proj\.", "image_pooling_2d.k."),
        WeightRenaming(r"image_pooling_2d\.v_proj\.", "image_pooling_2d.v."),
        WeightConverter("att_proj.weight", [f"self_attn.{letter}.weight" for letter in "qkv"], operations=[Split(dim=0)]),
        WeightConverter("ff_proj.weight", ["mlp.up.weight", "mlp.gate.weight"], operations=[Chunk(dim=0)]),
        WeightConverter(
            ["language_model.wte.embedding", "language_model.wte.new_embedding"],
            "language_model.token_embedding.weight", operations=[Concatenate(dim=0)],
        ),
    ))
    return rules
