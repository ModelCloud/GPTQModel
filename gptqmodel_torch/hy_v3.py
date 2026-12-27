# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tencent Hy3 causal text checkpoints with grouped-query expert layers."""

from .checkpoint import rename_checkpoint_keys
from .deepseek import _RoutedMLP
from .glm4_moe import _GroupedQueryExpertDecoder, _GroupedQueryExpertLayer
from .grouped_expert_config import hy_v3_config


class _HYV3MoE(_RoutedMLP):
    router_bias_path = "e_score_correction_bias"

    def __init__(self, config, group):
        super().__init__(config, group)
        self.wide_expert_sum = config["enable_moe_fp32_combine"]


class _HYV3Layer(_GroupedQueryExpertLayer):
    routed_mlp_class = _HYV3MoE


def _checkpoint_name(name):
    return (
        name.replace(".mlp.router.gate.", ".mlp.gate.")
        .replace(".mlp.shared_mlp.router.gate.", ".mlp.shared_experts.gate.")
        .replace(".mlp.shared_mlp.", ".mlp.shared_experts.")
        .replace(".mlp.expert_bias", ".mlp.e_score_correction_bias")
    )


class StandaloneHYV3(_GroupedQueryExpertDecoder):
    family = "hy_v3"
    layer_class = _HYV3Layer

    def __init__(self, config):
        super().__init__(hy_v3_config(config))
        if self.config["enable_lm_head_fp32"]:
            self.keep_in_fp32.add("lm_head.weight")

    def project_logits(self, hidden):
        return self.lm_head(hidden.to(self.lm_head.weight.dtype))

    def normalize_checkpoint_index(self, index):
        return super().normalize_checkpoint_index(rename_checkpoint_keys(index, _checkpoint_name, self.family))
