# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned generation output dataclasses.

Field order, defaults and docstrings match the Transformers 5.26 ABI so a
port's output can be consumed by framework generation utilities while the
classes live in the package. Adapted from ``transformers.generation.utils``
(Apache-2.0, Copyright 2025 The HuggingFace Team).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .model_output import ModelOutput


if TYPE_CHECKING:
    from .cache import Cache


@dataclass
class GenerateDecoderOnlyOutput(ModelOutput):
    """Outputs of decoder-only generation models using non-beam methods."""

    sequences: torch.LongTensor
    scores: tuple[torch.Tensor] | None = None
    logits: tuple[torch.Tensor] | None = None
    attentions: tuple[tuple[torch.Tensor]] | None = None
    hidden_states: tuple[tuple[torch.Tensor]] | None = None
    cache: Cache | None = None


@dataclass
class GenerateEncoderDecoderOutput(ModelOutput):
    """Outputs of encoder-decoder generation models using non-beam methods."""

    sequences: torch.LongTensor
    scores: tuple[torch.Tensor] | None = None
    logits: tuple[torch.Tensor] | None = None
    encoder_attentions: tuple[torch.Tensor] | None = None
    encoder_hidden_states: tuple[torch.Tensor] | None = None
    decoder_attentions: tuple[tuple[torch.Tensor]] | None = None
    cross_attentions: tuple[tuple[torch.Tensor]] | None = None
    decoder_hidden_states: tuple[tuple[torch.Tensor]] | None = None
    cache: Cache | None = None


@dataclass
class GenerateBeamDecoderOnlyOutput(ModelOutput):
    """Outputs of decoder-only generation models using beam methods."""

    sequences: torch.LongTensor
    sequences_scores: torch.Tensor | None = None
    scores: tuple[torch.Tensor] | None = None
    logits: tuple[torch.Tensor] | None = None
    beam_indices: torch.LongTensor | None = None
    attentions: tuple[tuple[torch.Tensor]] | None = None
    hidden_states: tuple[tuple[torch.Tensor]] | None = None
    cache: Cache | None = None


@dataclass
class GenerateBeamEncoderDecoderOutput(ModelOutput):
    """Outputs of encoder-decoder generation models using beam methods."""

    sequences: torch.LongTensor
    sequences_scores: torch.Tensor | None = None
    scores: tuple[torch.Tensor] | None = None
    logits: tuple[torch.Tensor] | None = None
    beam_indices: torch.LongTensor | None = None
    encoder_attentions: tuple[torch.Tensor | None] | None = None
    encoder_hidden_states: tuple[torch.Tensor | None] | None = None
    decoder_attentions: tuple[tuple[torch.FloatTensor, ...] | None] | None = None
    cross_attentions: tuple[tuple[torch.FloatTensor, ...] | None] | None = None
    decoder_hidden_states: tuple[tuple[torch.FloatTensor, ...] | None] | None = None
    cache: Cache | None = None


GenerateNonBeamOutput = GenerateDecoderOnlyOutput | GenerateEncoderDecoderOutput
GenerateBeamOutput = GenerateBeamDecoderOnlyOutput | GenerateBeamEncoderDecoderOutput
GenerateOutput = GenerateNonBeamOutput | GenerateBeamOutput


__all__ = [
    "GenerateBeamDecoderOnlyOutput",
    "GenerateBeamEncoderDecoderOutput",
    "GenerateBeamOutput",
    "GenerateDecoderOnlyOutput",
    "GenerateEncoderDecoderOutput",
    "GenerateNonBeamOutput",
    "GenerateOutput",
]
