# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone DETR object queries and spatial features."""

from .modeling import DetrForObjectDetection, DetrOutput


class DetrModel(DetrForObjectDetection):
    def build_heads(self, config):
        pass

    def predict(self, state, memory):
        return DetrOutput(last_hidden_state=state, encoder_last_hidden_state=memory)
