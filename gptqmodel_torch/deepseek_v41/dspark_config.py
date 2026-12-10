# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from copy import copy
from dataclasses import dataclass

from ..config_group import FlatConfigGroup


@dataclass
class DSparkConfig(FlatConfigGroup):
    """Draft block geometry and expert overrides for DeepSeek V4.1."""

    target_layer_ids: list[int] | tuple[int, ...] = ()
    block_size: int = 0
    noise_token_id: int = 0
    markov_rank: int = 256
    routed_experts: int = 0
    experts_per_token: int = 0

    wire_fields = {
        "dspark_target_layer_ids": "target_layer_ids",
        "dspark_block_size": "block_size",
        "dspark_noise_token_id": "noise_token_id",
        "dspark_markov_rank": "markov_rank",
        "dspark_n_routed_experts": "routed_experts",
        "dspark_num_experts_per_tok": "experts_per_token",
    }

    def draft_config(self, text):
        """Resolve draft-only expert counts without changing the source decoder."""
        targets = self.target_layer_ids
        depth = text.nextn_predict_layers
        if (
            depth < 0 or not targets or len(set(targets)) != len(targets)
            or any(not 0 <= target < text.layers_hidden for target in targets)
            or self.block_size < 1 or not 0 <= self.noise_token_id < text.vocab
            or self.markov_rank < 1 or any(text.compress_ratios[text.layers_hidden:text.layers_hidden + depth])
        ):
            raise ValueError("Invalid DeepSeek V4.1 dSpark configuration")
        config = copy(text)
        config.n_routed_experts = self.routed_experts or text.n_routed_experts
        config.experts_per_token = self.experts_per_token or text.experts_per_token
        if not 0 < config.experts_per_token <= config.n_routed_experts:
            raise ValueError("Invalid DeepSeek V4.1 dSpark expert counts")
        return config
