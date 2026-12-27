# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Visual token table shared by the Ovis ports."""

from torch import nn


class VisualEmbedding(nn.Embedding):
    """Embed discrete visual token IDs or mix continuous soft-token probabilities."""

    def forward(self, visual_tokens):
        if not visual_tokens.is_floating_point():
            return super().forward(visual_tokens)
        return visual_tokens @ self.weight
