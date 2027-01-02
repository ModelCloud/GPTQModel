# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.minicpmv4_6.modeling_minicpmv4_6 import MiniCPMV4_6ForConditionalGeneration, MiniCPMV4_6Model
from .configuration import MiniCPMOcrConfig


class MiniCPMOcrModel(MiniCPMV4_6Model):
    config_class = MiniCPMOcrConfig


class MiniCPMOcrForConditionalGeneration(MiniCPMV4_6ForConditionalGeneration):
    text_traits = PAGED_TEXT
    config_class = MiniCPMOcrConfig
    decoder_type = MiniCPMOcrModel
