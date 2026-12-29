# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.molmo3_checkpoint import _PROJECTOR_NAMES, _TEXT_NAMES, _VISION_NAMES

from ..runtime import Chunk, Concatenate, Split, WeightConverter, WeightRenaming
from ..runtime.checkpoint_io import apply_renamings


def checkpoint_renamings():
    rules = []
    for source_prefix, target_prefix, names in (
        (r"transformer\.blocks\.(\d+)", r"language_model.layers.\1", {
            **_TEXT_NAMES, "self_attn.attn_out": "self_attn.out", "mlp.ff_out": "mlp.down",
        }),
        (r"vision_backbone\.image_vit\.transformer\.resblocks\.(\d+)", r"vision_tower.layers.\1", _VISION_NAMES),
        (r"vision_backbone", "multi_modal_projector", _PROJECTOR_NAMES),
    ):
        for source, target in names.items():
            dotted_source = source.replace(".", r"\.")
            rules.append(WeightRenaming(rf"{source_prefix}\.{dotted_source}\.", f"{target_prefix}.{target}."))
    rules.extend((
        WeightRenaming(r"vision_backbone\.image_pooling_2d\.wo\.", "multi_modal_projector.image_pooling_2d.out."),
        WeightRenaming(r"vision_backbone\.image_vit\.(?=patch_embedding\.|positional_embedding$)", "vision_tower."),
        WeightRenaming(r"transformer\.ln_f\.", "language_model.norm."),
        WeightRenaming(r"transformer\.blocks\.", "language_model.layers."),
        WeightRenaming(r"transformer\.wte\.", "language_model.wte."),
    ))
    return rules


def checkpoint_conversions():
    return [
        WeightConverter(
            "self_attn.att_proj.weight", [f"self_attn.{part}.weight" for part in ("q", "k", "v")],
            operations=[Split(dim=0)],
        ),
        WeightConverter(
            "self_attn.att_proj.bias", [f"self_attn.{part}.bias" for part in ("q", "k", "v")],
            operations=[Split(dim=0)],
        ),
        WeightConverter("mlp.ff_proj.weight", ["mlp.up.weight", "mlp.gate.weight"], operations=[Chunk(dim=0)]),
        WeightConverter(
            ["language_model.wte.embedding", "language_model.wte.new_embedding"],
            "language_model.token_embedding.weight", operations=[Concatenate(dim=0)],
        ),
    ]


def checkpoint_mapping():
    return [*checkpoint_renamings(), *checkpoint_conversions()]


_DIRECT_KEYS = checkpoint_renamings()


def checkpoint_key(key):
    return apply_renamings(key, _DIRECT_KEYS)


def lazy_checkpoint_mapping():
    # The source indexes direct keys once. The inverse regex search only needs
    # the two paths underlying fused row splits and the joined embedding table.
    return [*_DIRECT_KEYS[-2:], *checkpoint_conversions()]
