# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Project the selected Conformer block inputs and final output into Granite."""

import torch

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..granite_speech.audio import GraniteSpeechEncoder
from ..granite_speech.modeling import GraniteSpeechForConditionalGeneration, GraniteSpeechModel
from .configuration import GraniteSpeechPlusConfig


class GraniteSpeechPlusEncoder(GraniteSpeechEncoder):
    def __init__(self, config):
        super().__init__(config)
        self.feature_layers = config.encoder_feature_layers

    def forward(self, features):
        final, intermediate = self._encode(features, self.feature_layers)
        return torch.cat((*intermediate, final), dim=-1)


class GraniteSpeechPlusModel(GraniteSpeechModel):
    encoder_type = GraniteSpeechPlusEncoder


class GraniteSpeechPlusForConditionalGeneration(GraniteSpeechForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    config_class = GraniteSpeechPlusConfig
    model_class = GraniteSpeechPlusModel
