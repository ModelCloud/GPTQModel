# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports for the shared PyTorch AWQ scale-search implementation."""

from gptqmodel_torch.awq_search import (
    AWQ_SCALE_GRID,
    ScaleSearchError,
    activation_mean,
    candidate_scales,
    search,
    weight_mean,
    wide_float64,
)


__all__ = [
    "AWQ_SCALE_GRID",
    "ScaleSearchError",
    "activation_mean",
    "candidate_scales",
    "search",
    "weight_mean",
    "wide_float64",
]
