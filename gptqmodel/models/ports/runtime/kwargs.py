# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Keyword-argument types shared by the ports and the flash-attention backends."""

from typing import TypedDict

import torch


class TransformersKwargs(TypedDict, total=False):
    """Keyword arguments the shared forward path accepts."""

    num_items_in_batch: torch.Tensor | None
    output_hidden_states: bool | None
    output_attentions: bool | None
    output_router_logits: bool | None
    cu_seq_lens_q: torch.LongTensor | None
    cu_seq_lens_k: torch.LongTensor | None
    max_length_q: int | None
    max_length_k: int | None
    position_ids: torch.LongTensor | None
    is_causal: bool | None
    seq_idx: torch.IntTensor | None


class FlashAttentionKwargs(TypedDict, total=False):
    """Cumulative sequence lengths and maxima for packed flash attention."""

    cu_seq_lens_q: torch.LongTensor | None
    cu_seq_lens_k: torch.LongTensor | None
    max_length_q: int | None
    max_length_k: int | None
