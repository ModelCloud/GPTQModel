# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public placement and serving policies."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from gptqmodel_torch.kv_policy import KVCacheConfig

from .p2p import P2PConfig


if TYPE_CHECKING:
    from ..weight_loader import Placement, Target


@dataclass(frozen=True, kw_only=True)
class PlacementConfig:
    """Select the execution family or pool, optional module plan, and peer access."""

    device: str | int | torch.device | Sequence[str | int | torch.device] | None = None
    plan: Placement | str | torch.device | Mapping[str, str | torch.device | Target] | None = None
    p2p: P2PConfig | None = None
    compute_device_filter: Callable[[list[torch.device]], Sequence[torch.device]] | None = None

    def __post_init__(self):
        if self.compute_device_filter is not None and not callable(self.compute_device_filter):
            raise TypeError("PlacementConfig.compute_device_filter must be callable")
        if self.p2p is not None and not isinstance(self.p2p, P2PConfig):
            raise TypeError("PlacementConfig.p2p must be a P2PConfig")


@dataclass(frozen=True, kw_only=True)
class BatchingConfig:
    max_batch_size: int = 8
    kv: KVCacheConfig | None = None

    def __post_init__(self):
        if type(self.max_batch_size) is not int or self.max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        if self.kv is not None and not isinstance(self.kv, KVCacheConfig):
            raise TypeError("BatchingConfig.kv must be a KVCacheConfig")


@dataclass(frozen=True, kw_only=True)
class ServeConfig:
    host: str = "127.0.0.1"
    port: int = 80
    async_mode: bool = False
    api_key: str | list[str] | None = field(default=None, repr=False)
    allowed_hosts: list[str] | None = None
    batching: BatchingConfig | None = None

    def __post_init__(self):
        if self.batching is not None and not isinstance(self.batching, BatchingConfig):
            raise TypeError("ServeConfig.batching must be a BatchingConfig")
