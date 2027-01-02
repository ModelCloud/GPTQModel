# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite decoder with shared and routed feed-forward branches."""

from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.granitemoe.configuration_granitemoe import GraniteMoeConfig
from ..native.granitemoe.modeling_granitemoe import (
    GraniteMoeDecoderLayer,
    GraniteMoeForCausalLM,
    GraniteMoeModel,
    GraniteMoeModelBase,
)
from ..native.granitemoe_swa.modeling_granitemoe_swa import GraniteMoeSWADecoderLayer, GraniteMoeSWAMLP


class GraniteMoeSharedConfig(GraniteMoeConfig):
    model_type = "granitemoeshared"
    shared_intermediate_size: int = 0


class GraniteMoeSharedDecoderLayer(GraniteMoeDecoderLayer):
    _feed_forward = GraniteMoeSWADecoderLayer._feed_forward

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.shared_experts = GraniteMoeSWAMLP(config) if config.shared_intermediate_size else None


class GraniteMoeSharedModel(GraniteMoeModel):
    config_class = GraniteMoeSharedConfig
    decoder_class = GraniteMoeSharedDecoderLayer


class GraniteMoeSharedForCausalLM(GraniteMoeForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    supports_experts = True
    config_class = GraniteMoeSharedConfig

    def __init__(self, config):
        GraniteMoeModelBase.__init__(self, config)
        self.model = GraniteMoeSharedModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab = config.vocab
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.routed_experts = config.local_experts
        self.experts_per_token = config.experts_per_token
        self.logits_scaling = config.logits_scaling
        self.post_init()
