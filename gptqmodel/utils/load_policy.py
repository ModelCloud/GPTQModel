# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public placement and serving policies."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

from gptqmodel_torch.kv_policy import DEFAULT_BATCH, KVCacheConfig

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


class ServerReady:
    """One server startup. Await from any loop, or use result() in synchronous code."""

    def __init__(self, started: Future[bool]):
        self._started = started

    def __await__(self):
        # A timeout or cancellation belongs to the waiter, never the shared startup.
        return asyncio.shield(asyncio.wrap_future(self._started)).__await__()

    def result(self, timeout: float | None = None) -> bool:
        """Block until listening or raise the startup error or TimeoutError."""
        return self._started.result(timeout=timeout)


DEFAULT_QUEUE_SIZE = 4


def validate_serve_mode(mode: str) -> None:
    if not isinstance(mode, str):
        raise TypeError("ServerConfig.mode must be a string")
    if mode not in ("sync", "async"):
        raise ValueError("ServerConfig.mode must be 'sync' or 'async'")


@dataclass(frozen=True, kw_only=True)
class ServerConfig:
    """HTTP limits count active requests and additional FIFO waiters separately."""

    host: str = "127.0.0.1"
    port: int = 80
    mode: Literal["sync", "async"] = "async"
    api_key: str | list[str] | None = field(default=None, repr=False)
    allowed_hosts: list[str] | None = None
    batch: int = DEFAULT_BATCH
    queue: int = DEFAULT_QUEUE_SIZE
    kv: KVCacheConfig | None = None

    def __post_init__(self):
        if type(self.port) is not int:
            raise TypeError("ServerConfig.port must be an integer")
        if not 0 <= self.port <= 65535:
            raise ValueError("ServerConfig.port must be in 0..65535")
        validate_serve_mode(self.mode)
        if not isinstance(self.host, str):
            raise TypeError("ServerConfig.host must be a string")
        if not self.host.strip():
            raise ValueError("ServerConfig.host must not be blank")
        keys = [self.api_key] if isinstance(self.api_key, str) else self.api_key
        for name, values in (("api_key", keys), ("allowed_hosts", self.allowed_hosts)):
            if values is None:
                continue
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise TypeError(f"ServerConfig.{name} must contain strings")
            if any(not value.strip() for value in values):
                raise ValueError(f"ServerConfig.{name} cannot contain blank strings")
        if type(self.queue) is not int or self.queue < 0:
            raise ValueError("ServerConfig.queue must be a nonnegative integer")
        if type(self.batch) is not int or self.batch < 1:
            raise ValueError("ServerConfig.batch must be a positive integer")
        if self.kv is not None and not isinstance(self.kv, KVCacheConfig):
            raise TypeError("ServerConfig.kv must be a KVCacheConfig")
