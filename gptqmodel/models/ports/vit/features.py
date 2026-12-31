# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.roberta.modeling_roberta import RobertaPooler
from ..runtime import BaseModelOutputWithPooling, can_return_tuple
from ..vit_msn.modeling import ViTMSNModel
from .configuration import ViTConfig


class ViTModel(ViTMSNModel):
    config_class = ViTConfig

    def __init__(self, config):
        super().__init__(config)
        self.pooler = RobertaPooler(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        features = super().forward(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        hidden = features.last_hidden_state
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden,
            pooler_output=self.pooler(hidden),
            hidden_states=features.hidden_states,
            attentions=features.attentions,
        )
