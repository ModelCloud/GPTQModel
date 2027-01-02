# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Liquid decoder with gated attention and sandwich normalization."""

import torch

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..lfm2.modeling_lfm2 import Lfm2DecoderLayer, Lfm2ForCausalLM, Lfm2Model, Lfm2ModelBase, Lfm2RotaryEmbedding
from .configuration_lfm3 import Lfm3Config


class Lfm3RotaryEmbedding(Lfm2RotaryEmbedding):
    output_dtype = torch.float32


class Lfm3ModelBase(Lfm2ModelBase):
    config_class = Lfm3Config


class Lfm3DecoderLayer(Lfm2DecoderLayer):
    pass


class Lfm3Model(Lfm2Model, Lfm3ModelBase):
    config_class = Lfm3Config
    rotary_class = Lfm3RotaryEmbedding
    layer_class = Lfm3DecoderLayer


class Lfm3ForCausalLM(Lfm2ForCausalLM, Lfm3ModelBase):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Lfm3Config
    model_class = Lfm3Model


__all__ = ["Lfm3ForCausalLM", "Lfm3Model", "Lfm3ModelBase"]
