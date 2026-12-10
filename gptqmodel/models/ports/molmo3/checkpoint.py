# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from transformers.core_model_loading import Chunk, Concatenate, Split, WeightConverter, WeightRenaming

from gptqmodel_torch.molmo3_checkpoint import _GROUNDING_NAMES, _PROJECTOR_NAMES, _TEXT_NAMES, _VISION_NAMES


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
        WeightConverter("att_proj.weight", [f"self_attn.{letter}_proj.weight" for letter in "qkv"], operations=[Split(dim=0)]),
        WeightConverter("ff_proj.weight", ["mlp.up_proj.weight", "mlp.gate_proj.weight"], operations=[Chunk(dim=0)]),
        WeightConverter(
            ["language_model.wte.embedding", "language_model.wte.new_embedding"],
            "language_model.embed_tokens.weight", operations=[Concatenate(dim=0)],
        ),
    ))
    return rules
