# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .roberta import RobertaEncoderQModel


class LukeQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(
        RobertaEncoderQModel.loader,
        config_class="gptqmodel.models.ports.luke.modeling.LukeConfig",
        model_class="gptqmodel.models.ports.luke.modeling.LukeModel",
    )
    calibration_device_modules = ("embeddings", "entity_embeddings")


class LukeMaskedQModel(LukeQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = replace(LukeQModel.loader, model_class="gptqmodel.models.ports.luke.modeling.LukeForMaskedLM")
    calibration_device_modules = ("luke.embeddings", "luke.entity_embeddings")
    module_tree = ["luke", *LukeQModel.module_tree]
    lm_head = "lm_head.decoder"


def luke_definition(architectures):
    if architectures == ["LukeForMaskedLM"]:
        return LukeMaskedQModel
    if not architectures or architectures == ["LukeModel"]:
        return LukeQModel
    raise ValueError(f"Unsupported LUKE architecture: {architectures}")
