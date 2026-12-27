# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed dots.llm1 text decoding with grouped-query attention and sigmoid routing."""

from .deepseek import _DeepseekLayer, _fp32_router_keys, _GroupedExpertDecoder
from .deepseek_config import dots1_config
from .llama import _Attention


class _Dots1Layer(_DeepseekLayer):
    attention_class = _Attention


class StandaloneDots1(_GroupedExpertDecoder):
    family = "dots1"
    layer_class = _Dots1Layer

    def __init__(self, config):
        super().__init__(dots1_config(config))
        self.keep_in_fp32 = _fp32_router_keys(self)
