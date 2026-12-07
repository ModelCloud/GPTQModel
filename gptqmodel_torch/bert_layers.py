# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BERT prediction layers shared by the production and standalone causal heads."""

from torch import nn


class BertPredictionTransform(nn.Module):
    def __init__(self, hidden_size, embedding_width, eps, activation):
        super().__init__()
        self.dense = nn.Linear(hidden_size, embedding_width)
        self.LayerNorm = nn.LayerNorm(embedding_width, eps=eps)
        self.activation = activation

    def forward(self, x):
        return self.LayerNorm(self.activation(self.dense(x)))


class RemBertPredictionHead(BertPredictionTransform):
    def __init__(self, hidden_size, output_width, eps, activation, vocab_size):
        super().__init__(hidden_size, output_width, eps, activation)
        self.decoder = nn.Linear(output_width, vocab_size)

    def forward(self, hidden):
        return self.decoder(super().forward(hidden))
