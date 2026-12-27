# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Frame-level CTC and word-boundary logits."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class CohereAsrV2AlignmentLogits:
    word_timestamp_logits: torch.Tensor
    word_boundary_logits: torch.Tensor | None = None


class MaskedGroupNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x, mask):
        stats = x.float().masked_fill(~mask, 0)
        count = mask.sum(-1, keepdim=True).clamp_min(1) * x.shape[1]
        mean = stats.sum((1, 2), keepdim=True) / count
        centered = (stats - mean).masked_fill(~mask, 0)
        var = centered.square().sum((1, 2), keepdim=True) / count
        y = (centered * torch.rsqrt(var + 1e-5)).to(x.dtype)
        return (y * self.weight[None, :, None] + self.bias[None, :, None]).masked_fill(~mask, 0)


class BoundaryBlock(nn.Module):
    def __init__(self, width, kernel, dilation):
        super().__init__()
        self.norm = MaskedGroupNorm(width)
        self.conv = nn.Conv1d(width, width, kernel, padding=dilation * (kernel // 2), dilation=dilation)
        self.pointwise_conv = nn.Conv1d(width, width, 1)

    def forward(self, x, mask):
        return x + self.pointwise_conv(F.gelu(self.conv(self.norm(x, mask))))


class AlignmentHead(nn.Module):
    def __init__(self, settings, encoder_settings):
        super().__init__()
        width = settings["hidden_size"]
        encoder_width = encoder_settings["hidden_size"]
        self.timestamp_layer = settings["word_timestamp_layer"]
        self.boundary_layer = settings["word_boundary_layer"]
        self.subframe_embeddings = nn.Parameter(torch.zeros(encoder_settings["subsampling_factor"], width))
        self.ctc = nn.Conv1d(encoder_width, settings["vocab_size"], 1)
        self.encoder_projection = nn.Linear(encoder_width, width)
        self.mel_projection = nn.Conv1d(encoder_settings["num_mel_bins"], width, 5, padding=2)
        self.blocks = nn.ModuleList(BoundaryBlock(width, settings["kernel_size"], d)
                                    for d in settings["word_boundary_dilations"])
        self.classifier = nn.Conv1d(width, 2, 1)

    def forward(self, encoder_outputs, input_features=None, attention_mask=None):
        states = encoder_outputs.hidden_states
        if states is None:
            raise ValueError("Run the speech encoder with output_hidden_states=True to compute alignment")
        timestamps = self.ctc(states[self.timestamp_layer + 1].transpose(1, 2)).transpose(1, 2)
        if input_features is None:
            return CohereAsrV2AlignmentLogits(timestamps)
        if attention_mask is None:
            attention_mask = torch.ones(input_features.shape[:2], dtype=torch.bool, device=input_features.device)
        valid = attention_mask[:, None, :].bool()
        encoded = self.encoder_projection(states[self.boundary_layer + 1])
        subframes = (encoded[:, :, None] + self.subframe_embeddings).flatten(1, 2)
        mel = input_features.transpose(1, 2).masked_fill(~valid, 0)
        x = subframes[:, :mel.shape[-1]].transpose(1, 2) + self.mel_projection(mel)
        for layer in self.blocks:
            x = layer(x, valid)
        logits = self.classifier(x).masked_fill(~valid, 0)
        return CohereAsrV2AlignmentLogits(timestamps, logits.transpose(1, 2))


def alignment_key(key):
    if key.startswith("aux_ctc.heads."):
        return "alignment_head.ctc." + key.rsplit(".", 1)[-1]
    if key.startswith("aux_ctc.boundary_head."):
        name = key.removeprefix("aux_ctc.boundary_head.")
        aliases = {"enc_proj": "encoder_projection", "mel_proj": "mel_projection", "sub": "subframe_embeddings",
                   "out": "classifier", "pw": "pointwise_conv"}
        return "alignment_head." + ".".join(aliases.get(part, part) for part in name.split("."))
    return key
