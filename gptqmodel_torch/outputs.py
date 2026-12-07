# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Structured outputs shared by standalone Torch causal decoders."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch


@dataclass
class DecoderOutput(Mapping):
    """Decoder logits and optional KV cache, accessible by field or tuple index."""

    logits: torch.Tensor
    cache: object = None

    @property
    def past_key_values(self):
        return self.cache

    def __iter__(self):
        yield "logits"
        if self.cache is not None:
            yield "cache"

    def __len__(self):
        return 1 + int(self.cache is not None)

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return self.to_tuple()[key]
        if key == "logits":
            return self.logits
        if key == "cache" and self.cache is not None:
            return self.cache
        raise KeyError(key)

    def to_tuple(self):
        return (self.logits,) if self.cache is None else (self.logits, self.cache)
