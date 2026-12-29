# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.minicpmv4_6.modeling_minicpmv4_6 import MiniCPMV4_6ForConditionalGeneration, MiniCPMV4_6Model
from .configuration import MiniCPMOcrConfig


class MiniCPMOcrModel(MiniCPMV4_6Model):
    config_class = MiniCPMOcrConfig


class MiniCPMOcrForConditionalGeneration(MiniCPMV4_6ForConditionalGeneration):
    config_class = MiniCPMOcrConfig
    decoder_type = MiniCPMOcrModel
