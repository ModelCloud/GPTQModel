# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from ..donut.modeling import DonutVisionEncoder
from ..model_entry import TypedModelBase
from ..runtime import SequenceClassifierOutput, can_return_tuple
from .checkpoint import normalize_checkpoint_state
from .configuration import SwinConfig


class SwinEncoder(DonutVisionEncoder):
    config_class = SwinConfig


class SwinForImageClassification(TypedModelBase):
    config_class = SwinConfig
    encoder_class = SwinEncoder
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.encoder = self.encoder_class(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def get_input_embeddings(self):
        return self.encoder.patch_embedding.proj

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        features = self.encoder(pixel_values, return_dict=True, **kwargs)
        pooled = self.final_layernorm(features.last_hidden_state).mean(dim=1)
        return SequenceClassifierOutput(
            logits=self.classifier(pooled), hidden_states=features.hidden_states, attentions=features.attentions,
        )
