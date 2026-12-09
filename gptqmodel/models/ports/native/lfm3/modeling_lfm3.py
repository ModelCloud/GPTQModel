# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Liquid decoder with gated attention and sandwich normalization."""

import torch

from ..lfm2.modeling_lfm2 import Lfm2DecoderLayer, Lfm2ForCausalLM, Lfm2Model, Lfm2PreTrainedModel, Lfm2RotaryEmbedding
from .configuration_lfm3 import Lfm3Config


class Lfm3RotaryEmbedding(Lfm2RotaryEmbedding):
    output_dtype = torch.float32


class Lfm3PreTrainedModel(Lfm2PreTrainedModel):
    config_class = Lfm3Config


class Lfm3DecoderLayer(Lfm2DecoderLayer):
    pass


class Lfm3Model(Lfm2Model, Lfm3PreTrainedModel):
    config_class = Lfm3Config
    rotary_class = Lfm3RotaryEmbedding
    layer_class = Lfm3DecoderLayer


class Lfm3ForCausalLM(Lfm2ForCausalLM, Lfm3PreTrainedModel):
    config_class = Lfm3Config
    model_class = Lfm3Model


__all__ = ["Lfm3ForCausalLM", "Lfm3Model", "Lfm3PreTrainedModel"]
