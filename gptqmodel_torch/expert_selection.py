# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's grouped routing parameters and checkpoint spellings."""

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass(frozen=True)
class ExpertSelectionConfig(FlatConfigGroup):
    groups: int | None = 8
    selected_groups: int | None = 4
    experts_per_token: int | None = 8
    normalize_weights: bool | None = True
    scale: float = 2.5

    wire_fields = {
        "n_group": "groups", "topk_group": "selected_groups",
        "num_experts_per_tok": "experts_per_token", "norm_topk_prob": "normalize_weights",
        "routed_scaling_factor": "scale",
    }

    def routing_args(self, *, corrected_weights=False):
        normalize = self.normalize_weights and (not corrected_weights or self.experts_per_token > 1)
        return self.groups, self.selected_groups, self.experts_per_token, normalize, self.scale


@dataclass(frozen=True)
class V2ExpertSelectionConfig(ExpertSelectionConfig):
    groups: int | None = None
    selected_groups: int | None = None
    experts_per_token: int | None = None
    normalize_weights: bool | None = False
    scale: float = 1.0


class OcrExpertSelectionConfig(V2ExpertSelectionConfig):
    wire_fields = {key: value for key, value in V2ExpertSelectionConfig.wire_fields.items() if key != "norm_topk_prob"}


@dataclass(frozen=True)
class PackedV2ExpertSelectionConfig(V2ExpertSelectionConfig):
    experts_per_token: int | None = 6


def packed_selection(config):
    if "expert_selection" in config:
        return config["expert_selection"]
    return ExpertSelectionConfig(
        config.get("n_group"), config.get("topk_group"), config.get("experts_per_token"),
        config.get("norm_topk_prob"), config.get("routed_scaling_factor"),
    )


def typed_selection(config):
    if "expert_selection" in vars(config):
        return config.expert_selection
    return ExpertSelectionConfig(config.n_group, config.topk_group, config.experts_per_token,
                                config.norm_topk_prob, config.routed_scaling_factor)
