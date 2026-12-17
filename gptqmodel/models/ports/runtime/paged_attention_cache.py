# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned paged-attention cache for continuous batching.

Adapted from ``transformers.generation.continuous_batching.cache`` and its
supporting allocator, request, distributed and utility helpers (Apache-2.0,
Copyright The HuggingFace Team).

The package owns :class:`PagedAttentionCache` and its allocators. Framework
continuous-batching entry points still construct the framework class, so
``PagedAttentionCache`` uses a compatibility metaclass that recognizes the
framework class by name/module in ``isinstance`` and ``issubclass`` checks.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import time
import warnings
from abc import ABC, abstractmethod
from array import array
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timedelta
from enum import IntEnum
from math import ceil, lcm
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import pcre
import torch

from .configuration import PreTrainedConfig
from .generation_config import ContinuousBatchingConfig
from .generic import is_flash_attention_requested
from .import_utils import is_torch_distributed_available, is_torch_xpu_available
from .logging import get_logger


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
else:
    DeviceMesh = object


logger = get_logger(__name__)

_FRAMEWORK_PAGED_CACHE_MODULE = "transformers.generation.continuous_batching.cache"


def _is_framework_paged_cache_class(candidate, package_cls) -> bool:
    for base in getattr(candidate, "__mro__", ()):
        if base.__name__ == package_cls.__name__ and base.__module__ == _FRAMEWORK_PAGED_CACHE_MODULE:
            return True
    return False


class _PagedAttentionCacheCompatMeta(type):
    """Accept framework paged-cache instances where the package class is expected."""

    def __instancecheck__(cls, instance):
        return super().__instancecheck__(instance) or _is_framework_paged_cache_class(type(instance), cls)

    def __subclasscheck__(cls, subclass):
        return super().__subclasscheck__(subclass) or _is_framework_paged_cache_class(subclass, cls)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


_NUMA_BIND_POLICY_PATTERN = pcre.compile(r"bind(=[a-z|]+)?:(?P<nodes>\d+(-\d+)?(,\d+(-\d+)?)*)")
_NUMA_NODE_MEMTOTAL_PATTERN = pcre.compile(r"Node \d+ MemTotal:\s+(?P<size_kb>\d+) kB")


def find_num_key_value_heads(config: PreTrainedConfig) -> int:
    """Find the number of key-value heads for the given config."""
    kv_heads = getattr(config, "num_key_value_heads", None)
    if kv_heads is not None:
        return kv_heads
    kv_heads = getattr(config, "num_attention_heads", None)
    if kv_heads is not None:
        return kv_heads
    raise ValueError(f"num_key_value_heads or num_attention_heads could not be found in the config:\n{config}")


def find_head_dim(config: PreTrainedConfig) -> int:
    """Find the head dimension for the given config."""
    head_dim = getattr(config, "head_dim", None)
    if head_dim is not None:
        return head_dim
    hidden_size = getattr(config, "hidden_size", None)
    num_attention_heads = getattr(config, "num_attention_heads", None)
    if hidden_size is not None and num_attention_heads is not None:
        return hidden_size // num_attention_heads
    raise ValueError(f"head_dim or (hidden_size and num_attention_heads) could not be found in the config:\n{config}")


def exact_div(a: int, b: int) -> int:
    """Divide integer ``a`` by integer ``b`` and raise if there is a remainder."""
    quotient, remainder = divmod(a, b)
    if remainder:
        raise ValueError(f"Division of {a} by {b} is not exact: {remainder = } != 0")
    return quotient


def _parse_numa_node_list(node_list: str) -> set[int]:
    nodes = set()
    for node_range in node_list.split(","):
        first_node, _, last_node = node_range.partition("-")
        nodes.update(range(int(first_node), int(last_node or first_node) + 1))
    return nodes


def _get_allowed_numa_nodes() -> set[int]:
    allowed_sets: list[set[int]] = []
    mems_allowed = None
    try:
        with open("/proc/self/status", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("Mems_allowed_list:"):
                    mems_allowed = line.split(":")[1].strip()
                    break
    except OSError:
        pass
    if mems_allowed is not None:
        allowed_sets.append(_parse_numa_node_list(mems_allowed))

    first_mapping = None
    try:
        with open("/proc/self/numa_maps", encoding="utf-8", errors="replace") as f:
            first_mapping = f.readline()
    except OSError:
        pass
    if first_mapping is not None:
        fields = first_mapping.split()
        policy_match = _NUMA_BIND_POLICY_PATTERN.fullmatch(fields[1]) if len(fields) > 1 else None
        if policy_match is not None:
            allowed_sets.append(_parse_numa_node_list(policy_match.group("nodes")))
    return set.intersection(*allowed_sets) if allowed_sets else set()


def _get_numa_nodes_memory(nodes: set[int]) -> int | None:
    total_memory = 0
    for node in sorted(nodes):
        try:
            with open(f"/sys/devices/system/node/node{node}/meminfo", encoding="utf-8") as f:
                memtotal_match = _NUMA_NODE_MEMTOTAL_PATTERN.match(f.readline())
        except OSError:
            memtotal_match = None
        if memtotal_match is None:
            logger.warning(f"Cannot read the size of NUMA node {node}, ignoring the NUMA restrictions.")
            return None
        total_memory += int(memtotal_match.group("size_kb")) * 1024
    return total_memory


def get_device_and_memory_breakdown() -> tuple[torch.device, int, int, int]:
    """Return the device and memory breakdown for the current device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free_memory, total_memory = torch.cuda.mem_get_info(device)
        reserved_memory = torch.cuda.memory_reserved(device)
        allocated_memory = total_memory - free_memory
    elif is_torch_xpu_available():
        device = torch.device("xpu")
        torch.xpu.empty_cache()
        torch.xpu.synchronize()
        total_memory = torch.xpu.get_device_properties(device).total_memory
        reserved_memory = torch.xpu.memory_reserved(device)
        allocated_memory = torch.xpu.memory_allocated(device)
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
        total_memory = torch.mps.recommended_max_memory()
        allocated_memory = torch.mps.current_allocated_memory()
        reserved_memory = torch.mps.driver_allocated_memory()
    else:
        device = torch.device("cpu")
        try:
            import psutil
        except ImportError:
            psutil = None
        if psutil is not None:
            total_memory = psutil.virtual_memory().total
            allocated_memory = reserved_memory = psutil.Process().memory_info().rss
        else:
            total_memory = allocated_memory = reserved_memory = 0
            logger.error("Cannot get memory breakdown on CPU without psutil: please install psutil.")
        numa_memory = _get_numa_nodes_memory(_get_allowed_numa_nodes())
        if numa_memory is not None and numa_memory > 0:
            total_memory = min(total_memory, numa_memory) if total_memory else numa_memory

    return device, total_memory, reserved_memory, allocated_memory


# ---------------------------------------------------------------------------
# Request state
# ---------------------------------------------------------------------------


class RequestStatus(IntEnum):
    """Status of a generation request through its lifecycle."""

    PENDING = 0
    PREFILLING = 1
    DECODING = 2
    FINISHED = 3
    FAILED = 4


@dataclass
class GenerationOutput:
    """Tracks the output of a generation request."""

    request_id: str
    prompt_ids: list[int] = field(default_factory=list)
    generated_tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    error: str | None = None
    status: RequestStatus = RequestStatus.PENDING
    created_time: float = field(default_factory=time.perf_counter)
    lifespan: tuple[float, float] = (-1, -1)
    timestamps: list[float] | None = None

    def is_finished(self) -> bool:
        return self.status >= RequestStatus.FINISHED


@dataclass
class RequestState:
    """Tracks the state of a generation request through its lifecycle."""

    request_id: str
    initial_tokens: list[int]

    streaming: bool = False
    record_timestamps: bool = False
    max_new_tokens: int | None = 20
    eos_token_id: int | list[int] | None = None
    num_children: int = 0
    logit_processor_kwargs: dict = field(default_factory=dict)

    tokens_to_process: list[int] = field(default_factory=list)
    generated_tokens: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    position_offset: int = 0
    allocated_blocks: int = 0

    _status: RequestStatus = RequestStatus.PENDING
    _eos_token_ids: set[int] = field(default_factory=set)

    created_time: float = field(default_factory=time.perf_counter)
    error: str | None = None
    lifespan: tuple[float, float] = (-1, -1)
    _timestamps: list[float] = field(default_factory=list)
    _true_initial_tokens: int = 0

    _new_tokens_limit: int = 2147483647
    remaining_prefill_tokens: list[int] = field(default_factory=list)  # noqa: RUF012
    is_cpu_offloaded: bool = False

    def __post_init__(self):
        self._new_tokens_limit = 2147483647 if self.max_new_tokens is None else self.max_new_tokens
        self.remaining_prefill_tokens = self.initial_tokens[:]
        if self.eos_token_id is None:
            pass
        elif isinstance(self.eos_token_id, int):
            if self.eos_token_id >= 0:
                self._eos_token_ids.add(self.eos_token_id)
        else:
            for token_id in self.eos_token_id:
                if token_id >= 0:
                    self._eos_token_ids.add(token_id)

    @property
    def status(self) -> RequestStatus:
        return self._status

    @status.setter
    def status(self, value: RequestStatus):
        if self._status == RequestStatus.PENDING:
            self.lifespan = (time.perf_counter(), -1)
        if value >= RequestStatus.FINISHED:
            self.lifespan = (self.lifespan[0], time.perf_counter())
            if logger.isEnabledFor(logging.DEBUG):
                self.log_end_of_request()
        self._status = value

    @property
    def timestamps(self) -> list[float] | None:
        return self._timestamps if self.record_timestamps else None

    def log_end_of_request(self) -> None:
        prefill_len = len(self.initial_tokens)
        decode_len = self.generated_len()
        start_time = self.lifespan[0] - self.created_time
        end_time = self.lifespan[1] - self.created_time
        logger.debug(
            f"Request {self.request_id} finished: {prefill_len = } {decode_len = } {start_time = } {end_time = }"
        )

    def __repr__(self) -> str:
        msg = [
            f"request_id={self.request_id}",
            f"status={self._status}",
            f"out_tokens={self.generated_len()}",
            f"query_length={len(self.tokens_to_process)}",
            f"remaining_tokens={len(self.remaining_prefill_tokens)}",
            f"kv_length={self.position_offset}",
            f"full_prompt_length={len(self.initial_tokens)}",
            f"allocated_blocks={self.allocated_blocks}",
            f"generated_tokens={self.generated_tokens}",
            f"logit_processor_kwargs={self.logit_processor_kwargs}",
        ]
        return "RequestState(\n\t" + ",\n\t".join(msg) + "\n)"

    def current_len(self) -> int:
        """Return the current length of the sequence (prompt + generated tokens)."""
        return self.position_offset

    def generated_len(self) -> int:
        """Return the number of tokens generated so far."""
        return len(self.generated_tokens)

    def update_and_check_completion(self, token_id: int, logprob: float | None) -> bool:
        if self.status != RequestStatus.DECODING:
            return False
        if self.record_timestamps:
            self._timestamps.append(time.perf_counter())
        is_eos = token_id in self._eos_token_ids
        current_len = self.generated_len()
        if is_eos or current_len < self._new_tokens_limit:
            self.generated_tokens.append(token_id)
            self.tokens_to_process = [token_id]
            current_len += 1
            if logprob is not None:
                self.logprobs.append(logprob)
        else:
            logger.warning(f"Request {self.request_id} generated a useless token: {token_id}")
        if is_eos or current_len >= self._new_tokens_limit:
            self.status = RequestStatus.FINISHED
            return True
        return False

    def fork(self, new_request_id: str) -> "RequestState":
        new_request = deepcopy(self)
        new_request.request_id = new_request_id
        new_request.created_time = time.perf_counter()
        new_request.lifespan = (new_request.created_time, -1)
        new_request._timestamps = []
        new_request.remaining_prefill_tokens = self.remaining_prefill_tokens[:]
        return new_request

    def get_request_config(self) -> dict:
        """Return all fields needed to recreate a request with the same configuration."""
        return {
            "streaming": self.streaming,
            "record_timestamps": self.record_timestamps,
            "max_new_tokens": self.max_new_tokens,
            "eos_token_id": self.eos_token_id,
            "num_children": self.num_children,
            "logit_processor_kwargs": deepcopy(self.logit_processor_kwargs),
        }

    def create_equivalent_initial_request(self) -> "RequestState":
        """Recreate the request with generated tokens folded into the initial prompt."""
        request_config = self.get_request_config()
        if self.max_new_tokens is not None:
            request_config["max_new_tokens"] = self.max_new_tokens - len(self.generated_tokens)
        new_state = RequestState(
            request_id=self.request_id,
            initial_tokens=self.initial_tokens + self.generated_tokens,
            logprobs=self.logprobs[:],
            _true_initial_tokens=self._true_initial_tokens + len(self.initial_tokens),
            **request_config,
        )
        if self._true_initial_tokens:
            new_state._true_initial_tokens = self._true_initial_tokens
        else:
            new_state._true_initial_tokens = len(self.initial_tokens)
        return new_state

    def to_generation_output(self) -> GenerationOutput:
        if self._true_initial_tokens:
            generated_tokens = self.initial_tokens[self._true_initial_tokens :] + self.generated_tokens
            prompt_ids = self.initial_tokens[: self._true_initial_tokens]
        else:
            generated_tokens = self.generated_tokens[:]
            prompt_ids = self.initial_tokens
        return GenerationOutput(
            request_id=self.request_id,
            prompt_ids=prompt_ids,
            generated_tokens=generated_tokens,
            logprobs=self.logprobs[:],
            error=self.error,
            status=self.status,
            created_time=self.created_time,
            lifespan=self.lifespan,
            timestamps=self.timestamps[:] if self.timestamps is not None else None,
        )


# ---------------------------------------------------------------------------
# Distributed helper
# ---------------------------------------------------------------------------


def _is_torch_distributed_initialized() -> bool:
    if not is_torch_distributed_available():
        return False
    return torch.distributed.is_initialized()


T = TypeVar("T")


class DistributedHelper:
    """Handle distributed operations without crashing when distributed is off."""

    def __init__(
        self, device_mesh: DeviceMesh | None, cpu_group_timeout: float | None, tp_plan: dict[str, str] | None = None
    ) -> None:
        self.dist_on = _is_torch_distributed_initialized()
        self.device_mesh = device_mesh
        self.tp_plan = tp_plan if tp_plan is not None else {}

        self.check_device_mesh_for_cb(self.device_mesh)
        tp_mesh = self.extract_tp_mesh(self.device_mesh)
        if tp_mesh is not None and not self.dist_on:
            raise ValueError(f"Distributed is off but received {device_mesh = }.")

        dist = torch.distributed
        self.global_rank = dist.get_rank() if self.dist_on else 0
        self.world_size = dist.get_world_size() if self.dist_on else 1

        if tp_mesh is not None:
            self.tp_size = tp_mesh.size()
            self.tp_group = tp_mesh.get_group()
            self.tp_root_global_rank = dist.get_global_rank(self.tp_group, 0)
            self.tp_local_rank = tp_mesh.get_local_rank()
            tp_ranks = dist.get_process_group_ranks(self.tp_group)
            timeout = None if cpu_group_timeout is None else timedelta(seconds=cpu_group_timeout)
            self.cpu_comm_group = dist.new_group(
                ranks=tp_ranks,
                backend="gloo",
                timeout=timeout,
                use_local_synchronization=len(tp_ranks) < self.world_size,
            )
        else:
            self.tp_size = 1
            self.tp_group = None
            self.tp_root_global_rank = 0
            self.tp_local_rank = 0
            self.cpu_comm_group = None

        self.is_tp_driver = self.infer_if_tp_driver()
        self.dp_rank = self.global_rank // self.tp_size
        self.dp_size = self.world_size // self.tp_size
        self._cpu_int_acc = torch.tensor([0, 0, 0], dtype=torch.int64, device="cpu")

    @staticmethod
    def check_device_mesh_for_cb(device_mesh: DeviceMesh | None) -> None:
        if device_mesh is None:
            return None
        if device_mesh.mesh_dim_names is None:
            return None
        if "fsdp" in device_mesh.mesh_dim_names and device_mesh["fsdp"].size() > 1:
            raise ValueError(f"FSDP is not compatible with continuous batching but got {device_mesh = }.")
        return None

    @staticmethod
    def extract_tp_mesh(device_mesh: DeviceMesh | None) -> DeviceMesh | None:
        if device_mesh is None:
            return None
        if device_mesh.mesh_dim_names is None:
            return device_mesh if device_mesh.size() > 1 else None
        if "tp" in device_mesh.mesh_dim_names and device_mesh["tp"].size() > 1:
            return device_mesh["tp"]
        return None

    def infer_if_tp_driver(self) -> bool:
        return self.tp_local_rank == 0

    def destroy_cpu_comm_group(self) -> None:
        if self.cpu_comm_group is not None:
            torch.distributed.destroy_process_group(self.cpu_comm_group)
            self.cpu_comm_group = None

    def tp_broadcast_from_rank_0(self, value: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            torch.distributed.broadcast(value, src=self.tp_root_global_rank, async_op=False, group=self.tp_group)
        return value

    def tp_all_reduce_state(
        self, payload_size: int, stop_status: int, pause_requested: int = 0
    ) -> tuple[int, int, int]:
        if self.tp_size > 1:
            self._cpu_int_acc[0] = payload_size
            self._cpu_int_acc[1] = stop_status
            self._cpu_int_acc[2] = pause_requested
            torch.distributed.all_reduce(
                self._cpu_int_acc,
                op=torch.distributed.ReduceOp.MAX,
                async_op=False,
                group=self.cpu_comm_group,
            )
            payload_size, stop_status, pause_requested = self._cpu_int_acc.tolist()
        return payload_size, stop_status, pause_requested

    def tp_all_reduce_min(self, value: torch.Tensor, on_cpu: bool = False) -> torch.Tensor:
        if self.tp_size > 1:
            group = self.cpu_comm_group if on_cpu else self.tp_group
            torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MIN, group=group)
        return value

    def tp_broadcast_object_from_rank_0(self, obj: T) -> T:
        if self.tp_size <= 1:
            return obj
        holder = [obj] if self.is_tp_driver else [None]
        torch.distributed.broadcast_object_list(
            holder, src=self.tp_root_global_rank, group=self.cpu_comm_group, device=torch.device("cpu")
        )
        return holder[0]

    def maybe_warn_nccl_graph_mixing(self) -> None:
        tp_on = self.tp_size > 1
        graph_mixing_not_disabled = os.environ.get("NCCL_GRAPH_MIXING_SUPPORT") != "0"
        if tp_on and graph_mixing_not_disabled:
            logger.warning(
                "NCCL_GRAPH_MIXING_SUPPORT was not set to '0' before init_process_group: performance will be harmed. "
                "Construct your `ContinuousBatchingConfig(...)` BEFORE calling "
                "`from_pretrained(distributed_config=DistributedConfig(tp_size=...))`, or "
                "set NCCL_GRAPH_MIXING_SUPPORT=0 in the launch environment."
            )

    def set_tp_seed(self, seed: int | None, model_device: torch.device) -> None:
        if seed is None:
            tp_seed_tensor = torch.randint(0, 2**32 - 1, (1,), dtype=torch.int64, device=model_device)
        else:
            tp_seed_tensor = torch.tensor(seed, dtype=torch.int64, device=model_device)
        tp_seed_tensor = self.tp_broadcast_from_rank_0(tp_seed_tensor)
        tp_seed = tp_seed_tensor.item()
        if self.global_rank == 0 and seed is None:
            logger.info(f"Found no user-specified seed in the config. Setting the config seed to: {tp_seed}.")
        torch.manual_seed(tp_seed + self.dp_rank)

    def are_kv_heads_tp_ed(self) -> bool:
        for name in ("k_proj", "v_proj"):
            if not any(plan_key.endswith(f"layers.*.self_attn.{name}") for plan_key in self.tp_plan):
                return False
        return True


# ---------------------------------------------------------------------------
# Cache pool
# ---------------------------------------------------------------------------


class RegularTrees:
    """A set of depth-two trees representing free blocks in a cache pool."""

    def __init__(self, elems_per_tree: int) -> None:
        self.elems_per_tree = elems_per_tree
        self.trees: dict[int, list[int]] = {}
        self._length = 0

    def __len__(self) -> int:
        return self._length

    def add_tree(self, root: int) -> None:
        self.trees[root] = [(root + 1) * self.elems_per_tree - 1 - i for i in range(self.elems_per_tree)]
        self._length += self.elems_per_tree

    def add_leaves(self, leaves: list[int]) -> None:
        self._length += len(leaves)
        for leaf in leaves:
            root = leaf // self.elems_per_tree
            self.trees.setdefault(root, []).append(leaf)

    def pop_leaves(self, num_leaves: int) -> list[int]:
        if num_leaves > self._length:
            raise ValueError(f"Cannot pop {num_leaves} leaves from a tree with {self._length} leaves")
        self._length -= num_leaves
        popped_trees, leaves = [], []
        for root, tree in self.trees.items():
            if num_leaves == 0:
                break
            if len(tree) <= num_leaves:
                popped_trees.append(root)
                popped_leaves = tree
            else:
                self.trees[root], popped_leaves = tree[:-num_leaves], tree[-num_leaves:]
            leaves.extend(popped_leaves)
            num_leaves -= len(popped_leaves)
        for root in popped_trees:
            self.trees.pop(root)
        return leaves

    def delete_full_trees(self) -> list[int]:
        deleted_roots = [root for root, tree in self.trees.items() if len(tree) == self.elems_per_tree]
        self._length -= len(deleted_roots) * self.elems_per_tree
        for root in deleted_roots:
            self.trees.pop(root)
        return deleted_roots


class CachePool:
    """Pool of cache sectors. The first sectors are reserved and never allocated."""

    def __init__(self, num_sectors: int, num_allocators: int, num_reserved_sectors: int = 2) -> None:
        self.num_sectors = num_sectors
        self.num_allocators = num_allocators
        self.num_reserved_sectors = num_reserved_sectors
        self.blocks_per_sector = [0 for _ in range(num_allocators)]
        self.reset()

    def reset(self) -> None:
        self.free_sectors = list(range(self.num_reserved_sectors, self.num_sectors + self.num_reserved_sectors))
        self._free_blocks = [RegularTrees(blocks_per_sector) for blocks_per_sector in self.blocks_per_sector]

    def set_blocks_per_sector(self, index: int, blocks_per_sector: int) -> None:
        self.blocks_per_sector[index] = blocks_per_sector
        self._free_blocks[index] = RegularTrees(blocks_per_sector)

    def allocate_sector(self, index: int) -> None:
        sector_id = self.free_sectors.pop()
        self._free_blocks[index].add_tree(sector_id)

    @property
    def num_free_sectors(self) -> int:
        return len(self.free_sectors)

    def try_to_free_sectors(self) -> None:
        deleted_roots = []
        for _free_blocks in self._free_blocks:
            deleted_roots.extend(_free_blocks.delete_full_trees())
        for root in deleted_roots:
            self.free_sectors.append(root)

    def free_blocks(self, index: int, block_ids: list[int]) -> None:
        self._free_blocks[index].add_leaves(block_ids)

    def get_free_blocks(self, index: int, num_blocks: int) -> list[int]:
        return self._free_blocks[index].pop_leaves(num_blocks)

    def count_free_blocks(self, index: int) -> int:
        return len(self._free_blocks[index])


# ---------------------------------------------------------------------------
# Cache allocators
# ---------------------------------------------------------------------------


def compute_block_hash(parent_hash: int | None, tokens: list[int]) -> int:
    """Compute the hash of a block from its parent's hash and its tokens."""
    h = hashlib.blake2b(digest_size=8)
    if parent_hash is not None:
        h.update(parent_hash.to_bytes(8, "little", signed=False))
    h.update(array("i", tokens).tobytes())
    return int.from_bytes(h.digest(), "little", signed=False)


class BlockLedger:
    """Track reference counts, content hashes and cached blocks for one allocator."""

    def __init__(self) -> None:
        self.shared_ref_counts: dict[int, int] = {}
        self.hash_to_block: dict[int, int] = {}
        self.block_to_hash: dict[int, int] = {}
        self.cached_blocks: dict[int, None] = {}

    def reset(self) -> None:
        self.shared_ref_counts.clear()
        self.hash_to_block.clear()
        self.block_to_hash.clear()
        self.cached_blocks.clear()

    def acquire(self, block_id: int) -> None:
        if block_id in self.cached_blocks:
            self.cached_blocks.pop(block_id)
        else:
            self.shared_ref_counts[block_id] = self.shared_ref_counts.get(block_id, 1) + 1

    def release(self, block_id: int, no_cache: bool = False) -> bool:
        new_ref_count = self.shared_ref_counts.pop(block_id, 1) - 1
        if new_ref_count > 1:
            self.shared_ref_counts[block_id] = new_ref_count
        if new_ref_count > 0:
            return False
        if block_id in self.block_to_hash:
            if no_cache:
                block_hash = self.block_to_hash.pop(block_id)
                self.hash_to_block.pop(block_hash)
            else:
                self.cached_blocks[block_id] = None
                return False
        return True

    def register_new_hash(self, block_id: int, block_hash: int) -> int | None:
        identical_block = self.hash_to_block.get(block_hash)
        if identical_block is None:
            self.hash_to_block[block_hash] = block_id
            self.block_to_hash[block_id] = block_hash
            return None
        return identical_block

    def evict_cached_blocks(self) -> list[int]:
        evicted_blocks = list(self.cached_blocks)
        self.cached_blocks.clear()
        for block_id in evicted_blocks:
            block_hash = self.block_to_hash.pop(block_id)
            self.hash_to_block.pop(block_hash)
        return evicted_blocks


class CacheAllocator(ABC):
    """Base class for per-attention-type cache allocators."""

    supports_block_sharing: bool
    supports_block_table: bool
    rows_per_token: int
    layer_type: str

    def _before_cache_tensor_init(
        self,
        index: int,
        layer_indices: list[int],
        tokens_per_page: int,
        bytes_per_page: int,
        allow_block_sharing: bool,
    ) -> None:
        self.index = index
        self.layer_indices = layer_indices
        self.pages_per_block = len(layer_indices)
        self.tokens_per_page = tokens_per_page
        self.tokens_per_block = tokens_per_page * self.pages_per_block
        self.block_physical_stride = self.rows_per_token * self.tokens_per_block
        self.bytes_per_page = bytes_per_page
        self.bytes_per_block = bytes_per_page * self.pages_per_block
        self.block_table: dict[str, list[int]] = {}
        self.use_block_sharing = allow_block_sharing and self.supports_block_sharing
        self.ledger = BlockLedger()

    @abstractmethod
    def register_cache_tensor(
        self, bytes_per_sector: int, non_trash_bytes: int, cache_tensor: torch.Tensor, pool: CachePool
    ) -> None: ...

    def _after_cache_tensor_init(
        self, non_trash_bytes: int, bytes_per_sector: int, cache_tensor: torch.Tensor, pool: CachePool
    ) -> None:
        self.num_pages = exact_div(non_trash_bytes, self.bytes_per_page)
        self.num_blocks = exact_div(self.num_pages, self.pages_per_block)
        self.blocks_per_sector = exact_div(bytes_per_sector, self.bytes_per_block)
        self.cache_tensor = cache_tensor
        torch._dynamo.mark_static_address(self.cache_tensor)
        self.pool = pool
        self.pool.set_blocks_per_sector(self.index, self.blocks_per_sector)
        self.read_trash_index = 0
        self.sentinel_index = 1
        self.write_trash_index = self.block_physical_stride * self.blocks_per_sector

    def needs_new_sectors(self, request_id: str, past_length: int, query_length: int) -> int:
        num_blocks_needed = self.needs_new_blocks(request_id, past_length, query_length)
        num_free_blocks = self.pool.count_free_blocks(self.index)
        fresh_blocks_needed = num_blocks_needed - num_free_blocks
        if fresh_blocks_needed <= 0:
            return 0
        return (fresh_blocks_needed + self.blocks_per_sector - 1) // self.blocks_per_sector

    @abstractmethod
    def needs_new_blocks(self, request_id: str, past_length: int, query_length: int) -> int: ...

    @abstractmethod
    def allocate_cache_to_request(self, request_id: str, past_length: int, query_length: int) -> None: ...

    def free_blocks(self, request_id: str, no_cache: bool = False) -> None:
        blocks_ids = self.block_table.pop(request_id, [])
        freed_blocks = [block_id for block_id in blocks_ids if self.ledger.release(block_id, no_cache)]
        self.pool.free_blocks(self.index, freed_blocks)

    def count_shareable_blocks(self, source_request_id: str, past_length: int) -> int:
        if not self.use_block_sharing:
            return 0
        return min(past_length // self.tokens_per_page, len(self.block_table[source_request_id]))

    def count_non_shareable_blocks(self, source_request_id: str, past_length: int) -> int:
        num_blocks = len(self.block_table[source_request_id])
        return num_blocks - self.count_shareable_blocks(source_request_id, past_length)

    def fork_blocks(
        self, source_request_id: str, dest_request_id: str, past_length: int
    ) -> tuple[list[int], list[int]]:
        source_table = self.block_table[source_request_id]
        num_shared = self.count_shareable_blocks(source_request_id, past_length)
        shared_blocks, blocks_to_copy = source_table[:num_shared], source_table[num_shared:]
        for block_id in shared_blocks:
            self.ledger.acquire(block_id)
        fresh_blocks = self.pool.get_free_blocks(self.index, len(blocks_to_copy))
        self.block_table[dest_request_id] = shared_blocks + fresh_blocks
        return blocks_to_copy, fresh_blocks

    def match_prefix_blocks(self, prompt_ids: list[int]) -> list[int]:
        matched_blocks = []
        current_hash = None
        for b in range((len(prompt_ids) - 1) // self.tokens_per_page):
            tokens = prompt_ids[b * self.tokens_per_page : (b + 1) * self.tokens_per_page]
            current_hash = compute_block_hash(current_hash, tokens)
            block_id = self.ledger.hash_to_block.get(current_hash)
            if block_id is None:
                break
            matched_blocks.append(block_id)
        return matched_blocks

    def acquire_prefix_blocks(self, request_id: str, prefix_len: int, block_ids: list[int]) -> None:
        kept_blocks = prefix_len // self.tokens_per_page
        shared_blocks = block_ids[:kept_blocks]
        self.block_table[request_id] = shared_blocks
        for block_id in shared_blocks:
            self.ledger.acquire(block_id)

    def mark_complete_blocks(self, request_id: str, token_ids: list[int], new_new_blocks: int) -> None:
        block_table = self.block_table[request_id]
        parent_hash = None
        for i, block_id in enumerate(block_table):
            block_hash = self.ledger.block_to_hash.get(block_id)
            if block_hash is None:
                tokens = token_ids[i * self.tokens_per_page : (i + 1) * self.tokens_per_page]
                if new_new_blocks == 0 or len(tokens) < self.tokens_per_page:
                    break
                block_hash = compute_block_hash(parent_hash, tokens)
                new_new_blocks -= 1
                identical_block = self.ledger.register_new_hash(block_id, block_hash)
                if identical_block is not None:
                    self.ledger.acquire(identical_block)
                    block_table[i] = identical_block
                    if self.ledger.release(block_id):
                        self.pool.free_blocks(self.index, [block_id])
            parent_hash = block_hash

    def copy_blocks(self, source_block_ids: list[int], dest_block_ids: list[int]) -> None:
        device = self._copy_view.device
        chunk_size = 1024 << 20
        source = torch.tensor(source_block_ids, device=device, dtype=torch.long)
        dest = torch.tensor(dest_block_ids, device=device, dtype=torch.long)
        blocks_per_chunk = max(1, chunk_size // self.bytes_per_block)
        for i in range(0, len(source_block_ids), blocks_per_chunk):
            src, dst = source[i : i + blocks_per_chunk], dest[i : i + blocks_per_chunk]
            self._copy_view.index_copy_(0, dst, self._copy_view.index_select(0, src))

    def free_all_requests(self) -> None:
        request_ids = list(self.block_table.keys())
        for request_id in request_ids:
            self.free_blocks(request_id)

    @abstractmethod
    def get_seqlen_k(self, past_length: int, query_length: int) -> int: ...

    @abstractmethod
    def get_read_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]: ...

    @abstractmethod
    def get_write_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]: ...

    @abstractmethod
    def fill_block_table(
        self, request_id: str, past_length: int, query_length: int, block_table: np.ndarray
    ) -> None: ...

    @abstractmethod
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @abstractmethod
    def get_cache_for_block_table(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]: ...


class FullAttentionCacheAllocator(CacheAllocator):
    """Cache allocator for a group of full attention layers."""

    supports_block_sharing = True
    supports_block_table = True
    layer_type = "full_attention"
    rows_per_token = 2

    def __init__(
        self,
        index: int,
        config: PreTrainedConfig,
        num_key_value_heads: int,
        cache_dtype: torch.dtype,
        page_size: int,
        layer_indices: list[int],
        allow_block_sharing: bool,
    ) -> None:
        self.head_dim = find_head_dim(config)
        self.num_key_value_heads = num_key_value_heads
        self.cache_dtype = cache_dtype
        bytes_per_page = self.get_bytes_per_page(num_key_value_heads, self.head_dim, cache_dtype, page_size)
        self._before_cache_tensor_init(
            index=index,
            layer_indices=layer_indices,
            tokens_per_page=page_size,
            bytes_per_page=bytes_per_page,
            allow_block_sharing=allow_block_sharing,
        )

    def register_cache_tensor(
        self, bytes_per_sector: int, non_trash_bytes: int, cache_tensor: torch.Tensor, pool: CachePool
    ) -> None:
        self.bytes_per_sector = bytes_per_sector
        self._copy_view = cache_tensor.view(-1, self.bytes_per_block)

        total_bytes = non_trash_bytes + 2 * bytes_per_sector
        total_tokens = (total_bytes // self.bytes_per_page) * self.tokens_per_page
        cache_shape = (total_tokens, 2, self.num_key_value_heads, self.head_dim)
        numel = torch.Size(cache_shape).numel()

        cache_tensor = cache_tensor.view(self.cache_dtype)
        cache_tensor = cache_tensor[:numel].view(*cache_shape)
        self._after_cache_tensor_init(non_trash_bytes, bytes_per_sector, cache_tensor, pool)

        flattened_view = self.cache_tensor.view(total_tokens * 2, self.num_key_value_heads, self.head_dim)
        self._kv_token_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for i, layer_idx in enumerate(self.layer_indices):
            k_view = flattened_view[(2 * i + 0) * self.tokens_per_page :]
            v_view = flattened_view[(2 * i + 1) * self.tokens_per_page :]
            self._kv_token_views[layer_idx] = (k_view, v_view)

        page_shape = (-1, self.tokens_per_page, self.num_key_value_heads, self.head_dim)
        self._kv_page_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_idx, (k_view, v_view) in self._kv_token_views.items():
            k_pages, v_pages = k_view.view(*page_shape), v_view.view(*page_shape)
            num_pages = min(k_pages.shape[0], v_pages.shape[0])
            self._kv_page_views[layer_idx] = (k_pages[:num_pages], v_pages[:num_pages])

    @classmethod
    def get_bytes_per_page(
        cls, num_key_value_heads: int, head_dim: int, cache_dtype: torch.dtype, page_size: int
    ) -> int:
        return 2 * num_key_value_heads * head_dim * cache_dtype.itemsize * page_size

    def _compute_blocks_needed(self, allocated_blocks: int, past_length: int, query_length: int) -> int:
        total_length = past_length + query_length
        total_blocks = (total_length + self.tokens_per_page - 1) // self.tokens_per_page
        return max(0, total_blocks - allocated_blocks)

    def needs_new_blocks(self, request_id: str, past_length: int, query_length: int) -> int:
        allocated_blocks = len(self.block_table.get(request_id, []))
        return self._compute_blocks_needed(allocated_blocks, past_length, query_length)

    def allocate_cache_to_request(self, request_id: str, past_length: int, query_length: int) -> None:
        if request_id not in self.block_table:
            self.block_table[request_id] = []
        block_table = self.block_table[request_id]
        blocks_needed = self._compute_blocks_needed(len(block_table), past_length, query_length)
        block_table.extend(self.pool.get_free_blocks(self.index, blocks_needed))

    def get_seqlen_k(self, past_length: int, query_length: int) -> int:
        return past_length + query_length

    def get_read_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]:
        block_table = self.block_table.get(request_id)
        if block_table is None:
            raise ValueError(f"No block table found for request {request_id}")
        total_length = past_length + query_length
        num_full_pages = total_length // self.tokens_per_page
        remainder = total_length % self.tokens_per_page
        physical_indices = []
        for b in range(num_full_pages):
            start = block_table[b] * self.block_physical_stride
            physical_indices.extend(range(start, start + self.tokens_per_page))
        if remainder:
            start = block_table[num_full_pages] * self.block_physical_stride
            physical_indices.extend(range(start, start + remainder))
        return physical_indices

    def get_write_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]:
        block_table = self.block_table.get(request_id)
        if block_table is None:
            raise ValueError(f"No block table found for request {request_id}")
        start_page = past_length // self.tokens_per_page
        start_offset = past_length % self.tokens_per_page
        end_pos = past_length + query_length
        end_page = (end_pos - 1) // self.tokens_per_page
        physical_indices = []
        for b in range(start_page, end_page + 1):
            physical_start = block_table[b] * self.block_physical_stride
            local_start = start_offset if b == start_page else 0
            local_end = (end_pos - 1) % self.tokens_per_page + 1 if b == end_page else self.tokens_per_page
            physical_indices.extend(range(physical_start + local_start, physical_start + local_end))
        return physical_indices

    def fill_block_table(
        self, request_id: str, past_length: int, query_length: int, block_table: np.ndarray
    ) -> None:
        block_ids = self.block_table[request_id]
        row = block_table[: len(block_ids)]
        row[:] = block_ids
        row *= self.block_physical_stride // self.tokens_per_page

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_cache, v_cache = self._kv_token_views[layer_idx]
        k_cache.index_copy_(0, write_index, key_states)
        v_cache.index_copy_(0, write_index, value_states)
        if read_index.numel() == 0:
            return key_states, value_states
        key_states_with_cache = torch.index_select(k_cache, 0, read_index)
        value_states_with_cache = torch.index_select(v_cache, 0, read_index)
        return key_states_with_cache, value_states_with_cache

    def get_cache_for_block_table(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._kv_page_views[layer_idx]


class SlidingAttentionCacheAllocator(FullAttentionCacheAllocator):
    """Cache allocator for a group of sliding attention layers."""

    supports_block_sharing = False
    supports_block_table = False
    layer_type = "sliding_attention"

    def __init__(
        self,
        index: int,
        config: PreTrainedConfig,
        num_key_value_heads: int,
        cache_dtype: torch.dtype,
        page_size: int,
        layer_indices: list[int],
        allow_block_sharing: bool,
    ) -> None:
        sliding_window = getattr(config, "sliding_window", None)
        if not isinstance(sliding_window, int) or sliding_window <= 0:
            raise ValueError(f"Sliding window must be a positive integer, but got {sliding_window = }")
        self.sliding_window = sliding_window
        super().__init__(
            index=index,
            config=config,
            num_key_value_heads=num_key_value_heads,
            cache_dtype=cache_dtype,
            page_size=page_size,
            layer_indices=layer_indices,
            allow_block_sharing=allow_block_sharing,
        )

    def _compute_blocks_needed(self, allocated_blocks: int, past_length: int, query_length: int) -> int:
        total_length = min(past_length + query_length, self.sliding_window)
        total_blocks = (total_length + self.tokens_per_page - 1) // self.tokens_per_page
        return max(0, total_blocks - allocated_blocks)

    def get_seqlen_k(self, past_length: int, query_length: int) -> int:
        return query_length + min(past_length, self.sliding_window - 1)

    def _token_indices_to_physical_indices(self, request_id: str, start_index: int, length: int) -> list[int]:
        block_table = self.block_table.get(request_id)
        if block_table is None:
            raise ValueError(f"No block table found for request {request_id}")
        physical_indices = []
        for token_idx in range(start_index, start_index + length):
            ring_idx = token_idx % self.sliding_window
            page_idx, page_offset = divmod(ring_idx, self.tokens_per_page)
            physical_indices.append(block_table[page_idx] * self.block_physical_stride + page_offset)
        return physical_indices

    def get_read_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]:
        if past_length < self.sliding_window:
            start_index = 0
            cache_length = past_length
        else:
            start_index = (past_length + 1) % self.sliding_window
            cache_length = self.sliding_window - 1
        physical_indices = self._token_indices_to_physical_indices(request_id, start_index, cache_length)
        return physical_indices + [self.sentinel_index] * query_length

    def get_write_indices(self, request_id: str, past_length: int, query_length: int) -> list[int]:
        cache_length = min(query_length, self.sliding_window)
        padding_length = query_length - cache_length
        start_index = (past_length + padding_length) % self.sliding_window
        physical_indices = self._token_indices_to_physical_indices(request_id, start_index, cache_length)
        if padding_length > 0:
            physical_indices = [self.write_trash_index] * padding_length + physical_indices
        return physical_indices

    def fill_block_table(
        self, request_id: str, past_length: int, query_length: int, block_table: np.ndarray
    ) -> None:
        raise NotImplementedError("Not implemented for sliding attention cache allocator")

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_cache, v_cache = self._kv_token_views[layer_idx]
        if read_index.numel() == 0:
            k_cache.index_copy_(0, write_index, key_states)
            v_cache.index_copy_(0, write_index, value_states)
            return key_states, value_states

        mask = (read_index == self.sentinel_index).unsqueeze(-1).unsqueeze(-1)
        key_states_with_cache = torch.index_select(k_cache, 0, read_index)
        key_states_with_cache.masked_scatter_(mask, key_states)
        value_states_with_cache = torch.index_select(v_cache, 0, read_index)
        value_states_with_cache.masked_scatter_(mask, value_states)
        k_cache.index_copy_(0, write_index, key_states)
        v_cache.index_copy_(0, write_index, value_states)
        return key_states_with_cache, value_states_with_cache

    def get_cache_for_block_table(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("Not implemented for sliding attention cache allocator")


class MLACacheAllocator(FullAttentionCacheAllocator):
    """Cache allocator for a group of MLA layers."""

    supports_block_table = False
    rows_per_token = 1

    def __init__(
        self,
        index: int,
        config: PreTrainedConfig,
        num_key_value_heads: int,
        cache_dtype: torch.dtype,
        page_size: int,
        layer_indices: list[int],
        allow_block_sharing: bool,
    ) -> None:
        self.kv_lora_rank = config.kv_lora_rank
        self.row_numel = config.kv_lora_rank + config.qk_rope_head_dim
        self.cache_dtype = cache_dtype
        self._before_cache_tensor_init(
            index=index,
            layer_indices=layer_indices,
            tokens_per_page=page_size,
            bytes_per_page=self.row_numel * cache_dtype.itemsize * page_size,
            allow_block_sharing=allow_block_sharing,
        )

    def register_cache_tensor(
        self, bytes_per_sector: int, non_trash_bytes: int, cache_tensor: torch.Tensor, pool: CachePool
    ) -> None:
        self.bytes_per_sector = bytes_per_sector
        self._copy_view = cache_tensor.view(-1, self.bytes_per_block)

        total_bytes = non_trash_bytes + 2 * bytes_per_sector
        total_tokens = (total_bytes // self.bytes_per_page) * self.tokens_per_page
        cache_tensor = cache_tensor.view(self.cache_dtype)
        cache_tensor = cache_tensor[: total_tokens * self.row_numel].view(total_tokens, self.row_numel)
        self._after_cache_tensor_init(non_trash_bytes, bytes_per_sector, cache_tensor, pool)

        self._latent_token_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for i, layer_idx in enumerate(self.layer_indices):
            rows = self.cache_tensor[i * self.tokens_per_page :]
            self._latent_token_views[layer_idx] = (rows[:, : self.kv_lora_rank], rows[:, self.kv_lora_rank :])

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_latent_cache, rotated_key_cache = self._latent_token_views[layer_idx]
        kv_latent_cache.index_copy_(0, write_index, key_states.flatten(1))
        rotated_key_cache.index_copy_(0, write_index, value_states.flatten(1))
        if read_index.numel() == 0:
            return key_states, value_states
        kv_latents = torch.index_select(kv_latent_cache, 0, read_index)
        rotated_keys = torch.index_select(rotated_key_cache, 0, read_index)
        return kv_latents.unsqueeze(1), rotated_keys.unsqueeze(1)

    def get_cache_for_block_table(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("Not implemented for the MLA cache allocator")


# Maps each attention type to the allocator class handling its cache
ATTN_TYPE_TO_ALLOCATOR = {
    FullAttentionCacheAllocator.layer_type: FullAttentionCacheAllocator,
    SlidingAttentionCacheAllocator.layer_type: SlidingAttentionCacheAllocator,
}

FULL_ATTENTION = FullAttentionCacheAllocator.layer_type
SLIDING_ATTENTION = SlidingAttentionCacheAllocator.layer_type


def group_layers_by_attn_type(config: PreTrainedConfig) -> dict[str, list[int]]:
    """Group layer indices by attention type."""
    layer_types = getattr(config, "layer_types", None)
    if layer_types is None:
        sliding_window = getattr(config, "sliding_window", None)
        if sliding_window is not None:
            return {SLIDING_ATTENTION: list(range(config.num_hidden_layers))}
        return {FULL_ATTENTION: list(range(config.num_hidden_layers))}

    layer_counts = {}
    for i, layer_type in enumerate(layer_types):
        if layer_type not in ATTN_TYPE_TO_ALLOCATOR:
            raise ValueError(f"Invalid layer type: {layer_type}")
        layer_counts[layer_type] = layer_counts.get(layer_type, []) + [i]
    return layer_counts


class PagedAttentionCache(metaclass=_PagedAttentionCacheCompatMeta):
    """High-level manager for the cache used by continuous batching."""

    def __init__(
        self,
        config: PreTrainedConfig,
        continuous_batching_config: ContinuousBatchingConfig,
        device: torch.device | str,
        distributed_helper: DistributedHelper,
        dtype: torch.dtype = torch.float16,
        model_supports_logits_to_keep: bool = False,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.device = device
        self.max_blocks_per_request = continuous_batching_config.max_blocks_per_request or 0
        self._block_table_key: str | None = None

        num_key_value_heads = find_num_key_value_heads(config)
        kv_tp_size = 1
        if distributed_helper.tp_size > 1 and distributed_helper.are_kv_heads_tp_ed():
            if num_key_value_heads % distributed_helper.tp_size != 0:
                raise ValueError(
                    f"Number of key value heads {num_key_value_heads} must be divisible by tensor parallel size "
                    f"{distributed_helper.tp_size}."
                )
            kv_tp_size = distributed_helper.tp_size
            num_key_value_heads //= kv_tp_size

        self.cache_allocators: dict[str, CacheAllocator] = {}
        self.layer_to_allocator: dict[int, CacheAllocator] = {}
        for index, (attn_type, layer_indices) in enumerate(group_layers_by_attn_type(config).items()):
            allocator = self._create_allocator(
                continuous_batching_config, attn_type, index, layer_indices, num_key_value_heads
            )
            self.cache_allocators[attn_type] = allocator
            self.layer_to_allocator = self.layer_to_allocator | dict.fromkeys(layer_indices, allocator)

        self.bytes_per_sector = lcm(*(ca.bytes_per_block for ca in self.cache_allocators.values()), 128)
        self.tokens_per_sector = max(
            (self.bytes_per_sector // ca.bytes_per_block) * ca.tokens_per_page for ca in self.cache_allocators.values()
        )
        bytes_per_block = sum(ca.bytes_per_block for ca in self.cache_allocators.values())

        max_batch_tokens, num_sectors = PagedAttentionMemoryHandler(
            config=config,
            cb_config=continuous_batching_config,
            dtype=self.dtype,
            bytes_per_sector=self.bytes_per_sector,
            tokens_per_sector=self.tokens_per_sector,
            bytes_per_block=bytes_per_block,
            attn_types=list(self.cache_allocators.keys()),
            model_supports_logits_to_keep=model_supports_logits_to_keep,
            kv_tp_size=kv_tp_size,
        ).infer_max_batch_tokens_and_num_sectors()

        if distributed_helper.tp_size > 1:
            sync = torch.tensor([max_batch_tokens, num_sectors], device=self.device, dtype=torch.int64)
            distributed_helper.tp_all_reduce_min(sync)
            max_batch_tokens, num_sectors = int(sync[0].item()), int(sync[1].item())

        self.max_batch_tokens, self.num_sectors = max_batch_tokens, num_sectors
        mb_per_sector = self.bytes_per_sector // 1024**2
        logger.info(f"Paged cache initialized: {self.max_batch_tokens = }, {self.num_sectors = }, {mb_per_sector = }")

        non_trash_bytes = self.num_sectors * self.bytes_per_sector
        trash_bytes = 2 * self.bytes_per_sector
        self.cache_tensor = torch.zeros(non_trash_bytes + trash_bytes, dtype=torch.uint8, device=self.device)
        self.pool = CachePool(self.num_sectors, len(self.cache_allocators))
        for allocator in self.cache_allocators.values():
            allocator.register_cache_tensor(self.bytes_per_sector, non_trash_bytes, self.cache_tensor, self.pool)

        self.allow_block_sharing = continuous_batching_config.allow_block_sharing
        allocators_can_share = all(ca.use_block_sharing for ca in self.cache_allocators.values())
        self.use_prefix_sharing = allocators_can_share and self.allow_block_sharing

        self.num_blocks = non_trash_bytes // bytes_per_block
        self.read_cache_limit = self._infer_read_cache_limit()
        self.max_decode_fast_path_length = self._infer_max_decode_fast_path_length()
        self.max_tokens_read = max(ca.tokens_per_page * ca.num_blocks for ca in self.cache_allocators.values())

    def _create_allocator(
        self,
        continuous_batching_config: ContinuousBatchingConfig,
        attn_type: str,
        index: int,
        layer_indices: list[int],
        num_key_value_heads: int,
    ) -> CacheAllocator:
        if attn_type == FULL_ATTENTION and getattr(self.config, "kv_lora_rank", None) is not None:
            allocator_class = MLACacheAllocator
        else:
            allocator_class = ATTN_TYPE_TO_ALLOCATOR[attn_type]

        return allocator_class(
            index=index,
            layer_indices=layer_indices,
            num_key_value_heads=num_key_value_heads,
            config=self.config,
            cache_dtype=self.dtype,
            page_size=continuous_batching_config.page_size,
            allow_block_sharing=continuous_batching_config.allow_block_sharing,
        )

    def _infer_read_cache_limit(self) -> int | None:
        allocators = list(self.cache_allocators.keys())
        if allocators == [SLIDING_ATTENTION]:
            return self.cache_allocators[SLIDING_ATTENTION].sliding_window  # type: ignore
        return None

    def _infer_max_decode_fast_path_length(self) -> int:
        if not all(ca.supports_block_table for ca in self.cache_allocators.values()):
            return 0
        acc = float("inf")
        for allocator in self.cache_allocators.values():
            acc = min(acc, allocator.tokens_per_page * self.max_blocks_per_request)
        return int(acc)

    def can_store_request_tokens(self, state: RequestState, request_len: int, dry_run: bool = False) -> bool:
        sectors_needed = {}
        for name, allocator in self.cache_allocators.items():
            new_sectors = allocator.needs_new_sectors(state.request_id, state.current_len(), request_len)
            if new_sectors > 0:
                sectors_needed[name] = new_sectors

        enough_free_sectors = self.pool.num_free_sectors >= sum(sectors_needed.values())
        if dry_run or not enough_free_sectors:
            return enough_free_sectors

        for name, new_sectors in sectors_needed.items():
            allocator = self.cache_allocators[name]
            for _ in range(new_sectors):
                self.pool.allocate_sector(allocator.index)

        for allocator in self.cache_allocators.values():
            allocator.allocate_cache_to_request(state.request_id, state.current_len(), request_len)
        return True

    def count_storable_requests(self, list_blocks_needed: list[dict[str, int]]) -> int:
        free_sectors = self.pool.num_free_sectors
        free_blocks = {name: self.pool.count_free_blocks(ca.index) for name, ca in self.cache_allocators.items()}
        for num_storable, blocks_needed in enumerate(list_blocks_needed):
            for name, allocator in self.cache_allocators.items():
                missing_blocks = blocks_needed[name] - free_blocks[name]
                if missing_blocks > 0:
                    new_sectors = ceil(missing_blocks / allocator.blocks_per_sector)
                    if new_sectors > free_sectors:
                        return num_storable
                    free_sectors -= new_sectors
                    free_blocks[name] += new_sectors * allocator.blocks_per_sector
                free_blocks[name] -= blocks_needed[name]
        return len(list_blocks_needed)

    def free_blocks(self, request_id: str, no_cache: bool = False) -> None:
        for allocator in self.cache_allocators.values():
            allocator.free_blocks(request_id, no_cache)

    def free_all_requests(self, clear_ledgers: bool = False) -> None:
        for allocator in self.cache_allocators.values():
            allocator.free_all_requests()
            if clear_ledgers:
                allocator.ledger.reset()

    def search_prefix_match(self, request_id: str, prompt_ids: list[int]) -> int:
        if not self.use_prefix_sharing:
            return 0

        prefix_len = 2**32 - 1
        all_matched_blocks = {}
        for name, allocator in self.cache_allocators.items():
            matched_blocks = allocator.match_prefix_blocks(prompt_ids)
            if not matched_blocks:
                prefix_len = 0
                break
            prefix_len = min(prefix_len, len(matched_blocks) * allocator.tokens_per_page)
            all_matched_blocks[name] = matched_blocks

        if prefix_len > 0:
            logger.debug(f"Found a prefix match of {prefix_len} tokens for request {request_id}")
            for name, matched_blocks in all_matched_blocks.items():
                self.cache_allocators[name].acquire_prefix_blocks(request_id, prefix_len, matched_blocks)
        return prefix_len

    def count_new_complete_blocks(self, state: RequestState, request_len: int) -> dict[str, int]:
        if not self.use_prefix_sharing:
            return {}
        complete_blocks = {}
        for name, allocator in self.cache_allocators.items():
            tokens_in_last_block = state.current_len() % allocator.tokens_per_page
            new_complete_blocks = (tokens_in_last_block + request_len) // allocator.tokens_per_page
            if new_complete_blocks:
                complete_blocks[name] = new_complete_blocks
        return complete_blocks

    def mark_complete_blocks(self, state: RequestState, complete_blocks: dict[str, int]) -> None:
        if not self.allow_block_sharing or not complete_blocks or state.status == RequestStatus.FINISHED:
            return
        token_ids = state.initial_tokens + state.generated_tokens
        for name, new_complete_blocks in complete_blocks.items():
            self.cache_allocators[name].mark_complete_blocks(state.request_id, token_ids, new_complete_blocks)

    def evict_cached_blocks(self) -> bool:
        evicted_any = False
        for allocator in self.cache_allocators.values():
            evicted_blocks = allocator.ledger.evict_cached_blocks()
            if evicted_blocks:
                logger.debug(f"Evicting {len(evicted_blocks)} cached blocks from allocator {allocator.index}")
                self.pool.free_blocks(allocator.index, evicted_blocks)
                evicted_any = True
        return evicted_any

    def extend_read_and_write_indices(
        self,
        request_id: str,
        past_length: int,
        query_length: int,
        read_index: list[list[int]] | None,
        write_index: list[list[int]],
    ) -> None:
        for allocator, write_indices in zip(self.cache_allocators.values(), write_index):
            write_indices.extend(allocator.get_write_indices(request_id, past_length, query_length))
        if read_index is not None:
            for allocator, read_indices in zip(self.cache_allocators.values(), read_index):
                read_indices.extend(allocator.get_read_indices(request_id, past_length, query_length))

    @torch.compiler.disable
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        allocator = self.layer_to_allocator[layer_idx]

        kwargs["cu_seq_lens_k"] = kwargs["cu_seq_lens_k"][allocator.layer_type].to(torch.int32)
        kwargs["max_length_k"] = kwargs["max_length_k"][allocator.layer_type]

        block_table = kwargs.get("block_table")
        if block_table is not None:
            k_cache, v_cache = allocator.get_cache_for_block_table(layer_idx)
            kwargs["block_table"] = block_table[allocator.index]
            kwargs["k_cache"] = k_cache
            kwargs["v_cache"] = v_cache
        else:
            read_index = kwargs["read_index"][allocator.index]
            write_index = kwargs["write_index"][allocator.index]
            key_states, value_states = (x.squeeze(0).transpose(0, 1) for x in (key_states, value_states))
            key_states, value_states = allocator.update(key_states, value_states, layer_idx, read_index, write_index)
            key_states, value_states = (x.transpose(0, 1).unsqueeze(0) for x in (key_states, value_states))

        return key_states, value_states

    def reset(self) -> None:
        self.free_all_requests(clear_ledgers=True)
        self.pool.reset()

    def prepare_fork_request(
        self, src_state: RequestState, dst_req_ids: list[str], copy_src_and_dst: dict[str, tuple[list[int], list[int]]]
    ) -> list[str]:
        past_length = src_state.current_len()
        blocks_needed = {
            name: allocator.count_non_shareable_blocks(src_state.request_id, past_length)
            for name, allocator in self.cache_allocators.items()
        }

        forked_ids = []
        for dest_request_id in dst_req_ids:
            sectors_needed = {}
            for name, allocator in self.cache_allocators.items():
                missing_blocks = blocks_needed[name] - self.pool.count_free_blocks(allocator.index)
                if missing_blocks > 0:
                    sectors_needed[name] = ceil(missing_blocks / allocator.blocks_per_sector)
            if self.pool.num_free_sectors < sum(sectors_needed.values()):
                break
            for name, new_sectors in sectors_needed.items():
                for _ in range(new_sectors):
                    self.pool.allocate_sector(self.cache_allocators[name].index)
            for name, allocator in self.cache_allocators.items():
                src_blocks, dst_blocks = allocator.fork_blocks(src_state.request_id, dest_request_id, past_length)
                copy_src_and_dst[name][0].extend(src_blocks)
                copy_src_and_dst[name][1].extend(dst_blocks)
            forked_ids.append(dest_request_id)

        return forked_ids

    def perform_cache_copy(self, copy_src_and_dst: dict[str, tuple[list[int], list[int]]]) -> None:
        for name, (src_blocks, dst_blocks) in copy_src_and_dst.items():
            if src_blocks:
                self.cache_allocators[name].copy_blocks(src_blocks, dst_blocks)

    def compute_free_capacity(self, relative: bool = True) -> int | float:
        free_bytes = len(self.pool.free_sectors) * self.bytes_per_sector
        for allocator in self.cache_allocators.values():
            free_bytes += allocator.pool.count_free_blocks(allocator.index) * allocator.bytes_per_block
        return free_bytes / (self.num_sectors * self.bytes_per_sector if relative else 1)

    def fill_block_table(self, request_id: str, past_length: int, query_length: int, block_table: np.ndarray) -> None:
        for allocator in self.cache_allocators.values():
            allocator.fill_block_table(request_id, past_length, query_length, block_table[allocator.index])

    # DEPRECATED METHODS
    def get_cache_for_block_table(self, layer_idx: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        warnings.warn(
            "The get_cache_for_block_table function is deprecated and will be removed in v5.23 .",
            FutureWarning,
            stacklevel=2,
        )
        allocator = self.layer_to_allocator[layer_idx]
        k_cache, v_cache = allocator.get_cache_for_block_table(layer_idx)
        return allocator.index, k_cache, v_cache

    def get_block_table_key(self, flash_attn_with_kvcache_fn: Any) -> str:
        warnings.warn(
            "The get_block_table_key function is deprecated and will be removed in v5.23 .",
            FutureWarning,
            stacklevel=2,
        )
        if self._block_table_key is None:
            kwarg_names = inspect.signature(flash_attn_with_kvcache_fn).parameters.keys()
            if "block_table" in kwarg_names:
                self._block_table_key = "block_table"
            elif "page_table" in kwarg_names:
                self._block_table_key = "page_table"
            else:
                raise ValueError(
                    f"flash_attn_with_kvcache_fn does not have a block_table or page_table argument: "
                    f"{inspect.signature(flash_attn_with_kvcache_fn)}"
                )
        return self._block_table_key


class PagedAttentionMemoryHandler:
    """Determine max batch tokens and cache sectors from available memory."""

    _default_max_batch_tokens = 8192

    def __init__(
        self,
        config: PreTrainedConfig,
        cb_config: ContinuousBatchingConfig,
        dtype: torch.dtype,
        bytes_per_sector: int,
        tokens_per_sector: int,
        bytes_per_block: int,
        attn_types: list[str],
        model_supports_logits_to_keep: bool = False,
        kv_tp_size: int = 1,
    ) -> None:
        self.config = config
        self.cb_config = cb_config
        self.cache_dtype = dtype
        self.activation_dtype = dtype
        self.model_supports_logits_to_keep = model_supports_logits_to_keep

        self.bytes_per_sector = bytes_per_sector
        self.tokens_per_sector = tokens_per_sector
        self.bytes_per_block = bytes_per_block
        self.trash_bytes = 2 * bytes_per_sector
        self.num_groups = len(attn_types)

        self.num_attention_heads = self.config.num_attention_heads // kv_tp_size
        self.num_key_value_heads = find_num_key_value_heads(self.config) // kv_tp_size
        if is_flash_attention_requested(self.config):
            self.num_attention_masks = 0
            self.kv_heads_at_peak = 2 * self.num_key_value_heads
        else:
            self.num_attention_masks = 2 if SLIDING_ATTENTION in attn_types else 1
            self.kv_heads_at_peak = 2 * self.num_attention_heads + self.num_key_value_heads

        if cb_config.max_blocks_per_request is None:
            self.max_blocks_per_request = cb_config.fallback_max_blocks_per_request
        else:
            self.max_blocks_per_request = cb_config.max_blocks_per_request

        self.num_output_rows = 2 if cb_config.return_logprobs else 1
        self.io_multiplier = 2 if cb_config.use_async_batching else 1
        self.available_memory = self.get_available_memory()

    @property
    def kv_numel_at_peak(self) -> int:
        config = self.config
        if getattr(config, "kv_lora_rank", None) is None:
            return self.kv_heads_at_peak * find_head_dim(config)
        qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        expanded_dim = config.qk_nope_head_dim + config.v_head_dim + qk_head_dim
        if is_flash_attention_requested(config) and config.v_head_dim != qk_head_dim:
            expanded_dim += qk_head_dim
        return config.kv_lora_rank + config.qk_rope_head_dim + config.num_attention_heads * expanded_dim

    @property
    def bytes_per_batch_token(self) -> int:
        i = torch.int32.itemsize
        a = self.activation_dtype.itemsize
        head_dim = find_head_dim(self.config)

        if self.model_supports_logits_to_keep:
            lm_head_peak = 0
        else:
            lm_head_peak = self.config.hidden_size * a + self.config.vocab_size * torch.float32.itemsize
        attention_peak = a * (
            self.config.hidden_size
            + self.num_attention_heads * head_dim
            + 2 * self.num_key_value_heads * head_dim
            + self.kv_numel_at_peak
        )
        io_bytes = self.io_multiplier * (
            7 * i
            + self.num_output_rows * i
            + self.num_groups * self.max_blocks_per_request * i
            + self.num_groups * 8
            + self.num_groups * 8
        )
        return max(lm_head_peak, attention_peak) + io_bytes

    @property
    def bytes_per_cache_token(self) -> int:
        kv_read_bytes = self.kv_numel_at_peak * self.activation_dtype.itemsize
        read_index_bytes = self.io_multiplier * self.num_groups * 8
        return kv_read_bytes + read_index_bytes

    @property
    def bytes_per_cache_sector(self) -> int:
        return self.bytes_per_sector + self.tokens_per_sector * self.bytes_per_cache_token

    @property
    def fixed_overhead_bytes(self) -> int:
        overhead = self.trash_bytes
        if self.model_supports_logits_to_keep:
            a = self.activation_dtype.itemsize
            max_logit_rows = self.cb_config.max_requests_per_batch or 1024
            lm_head_row = self.config.hidden_size * a + self.config.vocab_size * torch.float32.itemsize
            overhead += max_logit_rows * lm_head_row
        return overhead

    def attention_mask_bytes(self, max_batch_tokens: int, num_sectors: int) -> int:
        num_readable_tokens = num_sectors * self.tokens_per_sector
        mask_numel = max_batch_tokens * (num_readable_tokens + max_batch_tokens)
        return self.io_multiplier * self.num_attention_masks * self.activation_dtype.itemsize * mask_numel

    def get_available_memory(self) -> int:
        _, total, reserved, allocated = get_device_and_memory_breakdown()
        available_memory = total - max(allocated, reserved)
        available_memory = int(available_memory * self.cb_config.max_memory_percent)  # type: ignore
        logger.info(f"Memory available for cache allocation: {available_memory // 1024**2} MB")
        return available_memory

    def num_sectors_from_config(self) -> int | None:
        if self.cb_config.num_blocks is None:
            return None
        target_bytes = self.cb_config.num_blocks * self.bytes_per_block
        return max(1, ceil(target_bytes / self.bytes_per_sector))

    def infer_max_batch_tokens_and_num_sectors(self) -> tuple[int, int]:
        max_batch_tokens = self.cb_config.max_batch_tokens
        if max_batch_tokens is None:
            max_batch_tokens = self._default_max_batch_tokens

        num_sectors = self.num_sectors_from_config()
        if num_sectors is None:
            cache_memory = self.available_memory - self.fixed_overhead_bytes
            cache_memory -= max_batch_tokens * self.bytes_per_batch_token
            num_sectors = cache_memory // self.bytes_per_cache_sector
            mask_bytes = self.attention_mask_bytes(max_batch_tokens, num_sectors)
            mask_bytes_per_sector = self.attention_mask_bytes(max_batch_tokens, num_sectors + 1) - mask_bytes
            num_sectors -= ceil(mask_bytes / (self.bytes_per_cache_sector + mask_bytes_per_sector))

        return self._check_footprint(max_batch_tokens, num_sectors)

    def _check_footprint(self, max_batch_tokens: int, num_sectors: int) -> tuple[int, int]:
        memory_footprint = self.compute_memory_footprint(max_batch_tokens, num_sectors)
        if memory_footprint > self.available_memory:
            raise MemoryError(
                f"Memory footprint {memory_footprint} is more than available memory {self.available_memory}"
            )
        if max_batch_tokens <= 0 or num_sectors <= 0:
            raise ValueError(f"Invalid values: {max_batch_tokens = }, {num_sectors = }")
        return max_batch_tokens, num_sectors

    def compute_memory_footprint(self, max_batch_tokens: int, num_sectors: int) -> int:
        return (
            self.fixed_overhead_bytes
            + max_batch_tokens * self.bytes_per_batch_token
            + num_sectors * self.bytes_per_cache_sector
            + self.attention_mask_bytes(max_batch_tokens, num_sectors)
        )


__all__ = [
    "ATTN_TYPE_TO_ALLOCATOR",
    "FULL_ATTENTION",
    "SLIDING_ATTENTION",
    "BlockLedger",
    "CacheAllocator",
    "CachePool",
    "DistributedHelper",
    "FullAttentionCacheAllocator",
    "GenerationOutput",
    "MLACacheAllocator",
    "PagedAttentionCache",
    "PagedAttentionMemoryHandler",
    "RegularTrees",
    "RequestState",
    "RequestStatus",
    "SlidingAttentionCacheAllocator",
    "compute_block_hash",
    "exact_div",
    "find_head_dim",
    "find_num_key_value_heads",
    "get_device_and_memory_breakdown",
    "group_layers_by_attn_type",
]
