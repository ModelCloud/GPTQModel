# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Structured outputs shared by standalone Torch causal decoders."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch


class _CachedOutput(Mapping):
    @property
    def past_key_values(self):
        return self.cache

    def __iter__(self):
        yield self.tensor_name
        if self.cache is not None:
            yield "cache"

    def __len__(self):
        return 1 + int(self.cache is not None)

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return self.to_tuple()[key]
        if key == self.tensor_name:
            return getattr(self, key)
        if key == "cache" and self.cache is not None:
            return self.cache
        raise KeyError(key)

    def to_tuple(self):
        tensor = getattr(self, self.tensor_name)
        return (tensor,) if self.cache is None else (tensor, self.cache)


@dataclass
class DecoderOutput(_CachedOutput):
    """Decoder logits and optional KV cache, accessible by field or tuple index."""

    tensor_name = "logits"
    logits: torch.Tensor
    cache: object = None


@dataclass
class BackboneOutput(_CachedOutput):
    """Normalized decoder features and optional KV cache."""

    tensor_name = "last_hidden_state"
    last_hidden_state: torch.Tensor
    cache: object = None
