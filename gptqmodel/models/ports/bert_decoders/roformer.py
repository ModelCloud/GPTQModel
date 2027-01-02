# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from .configuration import RoFormerConfig
from .modeling import _Backbone


class RoFormerModel(_Backbone):
    config_class = RoFormerConfig
    base_model_prefix = "roformer"

    def __init__(self, config):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional RoFormer requires an encoder without cross-attention")
        super().__init__(config)
