# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite decoder with shared and routed feed-forward branches."""

from torch import nn

from ..native.granitemoe.configuration_granitemoe import GraniteMoeConfig
from ..native.granitemoe.modeling_granitemoe import (
    GraniteMoeDecoderLayer,
    GraniteMoeForCausalLM,
    GraniteMoeModel,
    GraniteMoePreTrainedModel,
)
from ..native.granitemoe_swa.modeling_granitemoe_swa import GraniteMoeSWADecoderLayer, GraniteMoeSWAMLP


class GraniteMoeSharedConfig(GraniteMoeConfig):
    model_type = "granitemoeshared"
    shared_intermediate_size: int = 0


class GraniteMoeSharedDecoderLayer(GraniteMoeDecoderLayer):
    _feed_forward = GraniteMoeSWADecoderLayer._feed_forward

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.shared_mlp = GraniteMoeSWAMLP(config) if config.shared_intermediate_size else None


class GraniteMoeSharedModel(GraniteMoeModel):
    config_class = GraniteMoeSharedConfig
    decoder_class = GraniteMoeSharedDecoderLayer


class GraniteMoeSharedForCausalLM(GraniteMoeForCausalLM):
    _can_set_experts_implementation = GraniteMoeModel._can_set_experts_implementation
    config_class = GraniteMoeSharedConfig

    def __init__(self, config):
        GraniteMoePreTrainedModel.__init__(self, config)
        self.model = GraniteMoeSharedModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.vocab_size = config.vocab_size
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_local_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.logits_scaling = config.logits_scaling
        self.post_init()
