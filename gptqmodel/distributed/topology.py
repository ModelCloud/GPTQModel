# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inference replica, tensor and pipeline groups in (pipeline, data, tensor) rank order."""

import os
from dataclasses import dataclass, field
from datetime import timedelta
from itertools import product
from typing import Literal

import torch
import torch.distributed as dist


_MODES = ("data", "tensor", "pipeline")


@dataclass(frozen=True, slots=True)
class DistributedConfig:
    mode: Literal["data", "tensor", "pipeline"]
    size: int

    def __post_init__(self):
        if self.mode not in _MODES:
            raise ValueError(f"Distributed mode must be one of {_MODES}, got {self.mode!r}")
        if type(self.size) is not int or self.size < 1:
            raise ValueError("Distributed size must be a positive integer")


def normalize_distributed(distributed) -> tuple[DistributedConfig, ...]:
    """Validate before creating any communicator and canonicalize declaration order."""
    configs = (distributed,) if isinstance(distributed, DistributedConfig) else distributed
    if not isinstance(configs, tuple) or not configs:
        raise ValueError("Expected a DistributedConfig or a nonempty tuple of DistributedConfig")
    by_mode = {}
    for config in configs:
        if not isinstance(config, DistributedConfig):
            raise TypeError("Expected a DistributedConfig for each mode")
        if config.mode in by_mode:
            raise ValueError(f"Duplicate distributed mode {config.mode!r}")
        by_mode[config.mode] = config
    return tuple(by_mode[mode] for mode in _MODES if mode in by_mode)


@dataclass(frozen=True, slots=True)
class ParallelTopology:
    dp_size: int
    tp_size: int
    pp_size: int
    world_size: int
    rank: int
    dp_rank: int = field(init=False)
    tp_rank: int = field(init=False)
    pp_rank: int = field(init=False)

    @classmethod
    def from_config(cls, distributed, *, world_size: int, rank: int):
        sizes = {item.mode: item.size for item in normalize_distributed(distributed)}
        return cls(*(sizes.get(mode, 1) for mode in _MODES), world_size, rank)

    def __post_init__(self):
        sizes = self.dp_size, self.tp_size, self.pp_size, self.world_size
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("All topology sizes must be positive integers")
        expected = self.dp_size * self.tp_size * self.pp_size
        if self.world_size != expected:
            raise ValueError(f"Distributed modes require {expected} processes, got world_size={self.world_size}")
        if type(self.rank) is not int or not 0 <= self.rank < self.world_size:
            raise ValueError(f"Invalid global rank {self.rank}")
        stage_replica, tensor = divmod(self.rank, self.tp_size)
        stage, replica = divmod(stage_replica, self.dp_size)
        object.__setattr__(self, "tp_rank", tensor)
        object.__setattr__(self, "dp_rank", replica)
        object.__setattr__(self, "pp_rank", stage)

    def rank_at(self, dp_rank: int, tp_rank: int, pp_rank: int) -> int:
        for idx, size in ((dp_rank, self.dp_size), (tp_rank, self.tp_size), (pp_rank, self.pp_size)):
            if type(idx) is not int or not 0 <= idx < size:
                raise ValueError(f"Invalid rank coordinate {idx} for size {size}")
        return (pp_rank * self.dp_size + dp_rank) * self.tp_size + tp_rank

    def groups(self):
        """Yield all groups in identical order on every rank, including nonmembers."""
        stages, replicas, lanes = range(self.pp_size), range(self.dp_size), range(self.tp_size)
        for p, d in product(stages, replicas):
            yield "tp", tuple(self.rank_at(d, t, p) for t in lanes)
        for d, t in product(replicas, lanes):
            yield "pp", tuple(self.rank_at(d, t, p) for p in stages)
        for p, t in product(stages, lanes):
            yield "dp", tuple(self.rank_at(d, t, p) for d in replicas)
        for d in replicas:
            yield "replica", tuple(self.rank_at(d, t, p) for p, t in product(stages, lanes))


def _local_device(device):
    if device is None:
        cpu_group = dist.is_initialized() and dist.get_backend() == "gloo"
        device = "cuda" if not cpu_group and torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda":
        if device.index is None:
            index = int(os.environ["LOCAL_RANK"]) if "LOCAL_RANK" in os.environ else torch.cuda.current_device()
            device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("Distributed inference requires a CPU or CUDA device")
    return device


@dataclass(slots=True)
class ParallelContext:
    """All ranks create and close contexts in the same order.

    Singleton groups are None. Skip their collectives, as Torch interprets
    group=None as WORLD. Existing default groups belong to the caller.
    """

    topology: ParallelTopology
    device: torch.device
    tp_group: dist.ProcessGroup | None = None
    pp_group: dist.ProcessGroup | None = None
    dp_group: dist.ProcessGroup | None = None
    replica_group: dist.ProcessGroup | None = None
    _owned: list = field(default_factory=list, init=False, repr=False)

    @classmethod
    def create(cls, distributed, *, device=None, timeout=timedelta(minutes=5)):
        initialized = dist.is_initialized()
        topology = ParallelTopology.from_config(
            distributed,
            world_size=dist.get_world_size() if initialized else int(os.environ.get("WORLD_SIZE", 1)),
            rank=dist.get_rank() if initialized else int(os.environ.get("RANK", 0)),
        )
        context = cls(topology, _local_device(device))
        if topology.world_size == 1:
            return context
        if not initialized:
            backend = "nccl" if context.device.type == "cuda" else "gloo"
            dist.init_process_group(backend=backend, timeout=timeout)
            context._owned.append(dist.group.WORLD)
        known = {tuple(range(topology.world_size)): dist.group.WORLD}
        try:
            # Different decompositions of the same world must fail before new_group.
            device = context.device if dist.get_backend() == "nccl" else "cpu"
            sizes = torch.tensor([topology.dp_size, topology.tp_size, topology.pp_size], device=device)
            layouts = torch.empty((topology.world_size * 3,), dtype=sizes.dtype, device=device)
            dist.all_gather_into_tensor(layouts, sizes)
            if not torch.equal(layouts.view(-1, 3), sizes.expand(topology.world_size, -1)):
                raise ValueError("All ranks must use the same distributed modes and sizes")
            for axis, ranks in topology.groups():
                if len(ranks) == 1:
                    continue
                if ranks not in known:
                    group = dist.new_group(ranks=list(ranks), timeout=timeout)
                    known[ranks] = group
                    if topology.rank in ranks:
                        context._owned.append(group)
                if topology.rank in ranks:
                    setattr(context, f"{axis}_group", known[ranks])
        except BaseException:
            context.close()
            raise
        return context

    @property
    def replica_leader(self):
        return self.topology.rank_at(self.topology.dp_rank, 0, 0)

    @property
    def sampling_rank(self):
        t = self.topology
        return t.rank_at(t.dp_rank, 0, t.pp_size - 1)

    @property
    def prev_rank(self):
        t = self.topology
        return t.rank_at(t.dp_rank, t.tp_rank, t.pp_rank - 1) if t.pp_rank else None

    @property
    def next_rank(self):
        t = self.topology
        return t.rank_at(t.dp_rank, t.tp_rank, t.pp_rank + 1) if t.pp_rank + 1 < t.pp_size else None

    def close(self):
        while self._owned and dist.is_initialized():
            dist.destroy_process_group(self._owned.pop())
