# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Liquid decoder with gated attention and sandwich normalization."""

from ..lfm2.modeling_lfm2 import Lfm2PreTrainedModel, Lfm2ForCausalLM, Lfm2Model, Lfm2DecoderLayer
from .configuration_lfm3 import Lfm3Config


class Lfm3PreTrainedModel(Lfm2PreTrainedModel):
    config_class = Lfm3Config


class Lfm3DecoderLayer(Lfm2DecoderLayer):
    pass


class Lfm3Model(Lfm2Model, Lfm3PreTrainedModel):
    config_class = Lfm3Config
    layer_class = Lfm3DecoderLayer


class Lfm3ForCausalLM(Lfm2ForCausalLM, Lfm3PreTrainedModel):
    config_class = Lfm3Config
    model_class = Lfm3Model


__all__ = ["Lfm3ForCausalLM", "Lfm3Model", "Lfm3PreTrainedModel"]
