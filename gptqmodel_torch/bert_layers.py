# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BERT prediction layers shared by the production and standalone causal heads."""

import torch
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


class CharacterEmbeddings(nn.Module):
    def configure_character_features(self, config):
        width, pad_id = config["hidden_size"], config.get("pad_token_id", 0)
        shape_dim, sound_dim = config.get("shape_embed_dim", 512), config.get("pronunciation_embed_dim", 768)
        self.shape_embed = nn.Embedding(config.get("shape_vocab_size", 24858), shape_dim, padding_idx=pad_id)
        self.pronunciation_embed = nn.Embedding(config.get("pronunciation_vocab_size", 910), sound_dim, padding_idx=pad_id)
        self.enable_shape = config.get("enable_shape", True)
        self.enable_pronunciation = config.get("enable_pronunciation", True)
        self.concat_input = config.get("concat_input", True)
        if self.concat_input:
            feature_width = self.enable_shape * shape_dim + self.enable_pronunciation * sound_dim
            self.map_inputs_layer = nn.Linear(width + feature_width, width)

    def character_features(self, chars, shape_ids, sound_ids):
        features = []
        for enabled, bank, ids in (
            (self.enable_shape, self.shape_embed, shape_ids),
            (self.enable_pronunciation, self.pronunciation_embed, sound_ids),
        ):
            if enabled and (self.concat_input or ids is not None):
                if ids is None:
                    ids = torch.zeros(chars.shape[:2], device=chars.device, dtype=torch.long)
                features.append(bank(ids))
        if self.concat_input:
            return self.map_inputs_layer(torch.cat([chars, *features], dim=-1)), ()
        return chars, features

    @staticmethod
    def combine_character_features(hidden, features):
        for feature in features:
            hidden = hidden + feature
        return hidden / (1 + len(features)) if features else hidden
