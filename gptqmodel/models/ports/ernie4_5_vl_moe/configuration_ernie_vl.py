# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate the pinned Baidu flat schema into the exact native architecture."""

from copy import deepcopy

from gptqmodel_torch.ernie_config import ernie_vl_expert_count, ernie_vl_sparse_layers, ernie_vl_vision_geometry

from ..native.ernie4_5_vl_moe.configuration_ernie4_5_vl_moe import Ernie4_5_VLMoeConfig, Ernie4_5_VLMoeTextConfig


def _legacy_text_config(values):
    text = {key: deepcopy(value) for key, value in values.items() if key in Ernie4_5_VLMoeTextConfig.__dataclass_fields__}
    text["moe_num_experts"] = ernie_vl_expert_count(values.get("moe_num_experts", 64))
    layers = values.get("num_hidden_layers", 28)
    sparse = ernie_vl_sparse_layers(values, layers)
    text["mlp_layer_types"] = ["sparse" if index in sparse else "dense" for index in range(layers)]
    if "rope_parameters" not in text:
        rope = deepcopy(values.get("rope_scaling") or {})
        rope["rope_type"] = rope.pop("type", rope.get("rope_type", "default"))
        rope["rope_theta"] = values.get("rope_theta", 500000.0)
        text["rope_parameters"] = rope
    return text


class ErnieVLConfig(Ernie4_5_VLMoeConfig):
    """Load JSON only and return a canonical native config (including conversions)."""

    @classmethod
    def get_config_dict(cls, pretrained_model_name_or_path, **kwargs):
        values, remaining = super().get_config_dict(pretrained_model_name_or_path, **kwargs)
        values["model_type"] = Ernie4_5_VLMoeConfig.model_type
        return values, remaining

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        values = deepcopy(config_dict)
        if not values.get("text_config"):
            text = _legacy_text_config(values)
            values["text_config"] = text
            values["vision_config"] = ernie_vl_vision_geometry(values)
            values.setdefault("image_token_id", values.get("im_patch_id", 100295))
            fields = set(Ernie4_5_VLMoeConfig.__dataclass_fields__)
            fields.update(("architectures", "dtype", "_name_or_path"))
            # Released checkpoints spell the dtype field ``torch_dtype``; canonicalize at parse time.
            if "torch_dtype" in values:
                values.setdefault("dtype", values.pop("torch_dtype"))
            values = {key: value for key, value in values.items() if key in fields}
        values["model_type"] = Ernie4_5_VLMoeConfig.model_type
        return Ernie4_5_VLMoeConfig.from_dict(values, **kwargs)
