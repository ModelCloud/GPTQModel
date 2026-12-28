# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Greedy CTC decoding shared by acoustic model ports."""

from dataclasses import dataclass

import torch

from .runtime import ModelOutput


@dataclass
class Wav2Vec2CTCOutput(ModelOutput):
    sequences: torch.LongTensor
    logits: torch.Tensor | None = None
    attentions: tuple[torch.Tensor, ...] | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None


def greedy_ctc_output(output, attention_mask, feature_mask, pad_token_id, *, return_dict_in_generate):
    """Format greedy token IDs using the encoder's output-frame mask."""
    tokens = output.logits.argmax(-1)
    if attention_mask is not None:
        keep = feature_mask(attention_mask.to(tokens.device), tokens.size(1))
        tokens = tokens.masked_fill(~keep, pad_token_id)
    if return_dict_in_generate:
        return Wav2Vec2CTCOutput(tokens, output.logits, output.attentions, output.hidden_states)
    return tokens
