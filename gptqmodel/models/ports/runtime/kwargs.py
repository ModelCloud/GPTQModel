# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Keyword arguments understood by the flash-attention backends."""

from typing import TypedDict

import torch


class FlashAttentionKwargs(TypedDict, total=False):
    """Cumulative sequence lengths and maxima for packed flash attention."""

    cu_seq_lens_q: torch.LongTensor | None
    cu_seq_lens_k: torch.LongTensor | None
    max_length_q: int | None
    max_length_k: int | None
