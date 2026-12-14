# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ripple publishes a complete native Rust BPE, selected without checkpoint code."""

from gptqmodel_torch.tokenization.owned_serialized import TokenizersBackend


RicursiveTokenizer = TokenizersBackend
