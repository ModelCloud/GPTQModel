# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned configuration for native distributed loading.

The framework distributed mixin consumes these fields by attribute access when
it prepares a device mesh and resolves tensor, expert and FSDP plans.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import asdict, dataclass
from typing import Literal

from .import_utils import is_torch_greater_or_equal


def _distributed_rank() -> int:
    try:
        import torch.distributed as dist
    except ImportError:
        return 0
    if not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank()


@dataclass
class DistributedConfig:
    """Parallelism sizes and sharding plans for native distributed loading."""

    tp_size: int | None = None
    tp_plan: dict[str, str] | Literal["auto"] | None = None
    enable_sequence_parallel: bool = False
    enable_expert_parallel: bool = False
    fsdp_size: int | None = None
    dp_replicate_size: int | None = None
    fsdp_plan: dict[str, str] | None = None
    fsdp_cpu_offload: bool = False
    fsdp_mixed_precision: bool = False
    pp_size: int | None = None
    ep_size: int | None = None
    ep_plan: dict[str, str] | None = None
    ep_implementation: str = "auto"

    @property
    def efsdp_size(self) -> int:
        """Ranks that share the same experts and FSDP-shard them."""
        return self.fsdp_size * self.tp_size // self.ep_size

    @property
    def dp_size(self) -> int:
        """Ranks that each see a distinct batch."""
        return self.dp_replicate_size * self.fsdp_size

    def __post_init__(self):
        self._resolve_parallelism()
        self._validate_mesh_config()

    def _resolve_parallelism(self):
        for value in (self.tp_size, self.fsdp_size, self.dp_replicate_size, self.pp_size, self.ep_size):
            if value is not None and value < 1:
                raise ValueError(f"Parallelism sizes must be >= 1, got {value}.")

        if self.fsdp_size is None:
            self.fsdp_size = 1
        if self.dp_replicate_size is None:
            self.dp_replicate_size = 1
        if self.pp_size is None:
            self.pp_size = 1

        if self.tp_size is None and self.tp_plan is not None:
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            other_parallel_size = self.dp_replicate_size * self.fsdp_size * self.pp_size
            if world_size % other_parallel_size != 0:
                raise ValueError(
                    f"WORLD_SIZE ({world_size}) must be divisible by dp_replicate_size * fsdp_size * pp_size "
                    f"({other_parallel_size}) to derive tp_size."
                )
            self.tp_size = world_size // other_parallel_size
        elif self.tp_size is None:
            self.tp_size = 1

        if self.enable_expert_parallel and self.ep_size is None:
            self.ep_size = self.tp_size
            if self.tp_plan is None:
                self.tp_plan = {}
            if _distributed_rank() == 0:
                warnings.warn(
                    f"`enable_expert_parallel` without `ep_size` is deprecated and will be removed in v5.21. "
                    f"Use `ep_size={self.ep_size}, tp_plan={{}}` instead, or drop `tp_plan` to also shard "
                    "the dense modules.",
                    FutureWarning,
                    stacklevel=4,
                )

        if self.ep_size is None:
            self.ep_size = 1
        self.enable_expert_parallel = self.ep_size > 1

    def _validate_mesh_config(self):
        if self.ep_plan is not None and not isinstance(self.ep_plan, dict):
            raise ValueError("`ep_plan` must be a dictionary or None.")
        if self.fsdp_plan is not None and not isinstance(self.fsdp_plan, dict):
            raise ValueError("`fsdp_plan` must be a dictionary or None.")

        if self.ep_size > 1:
            if self.ep_size % self.tp_size:
                raise ValueError("`ep_size` must be a multiple of `tp_size`.")
            if (self.fsdp_size * self.tp_size) % self.ep_size:
                raise ValueError("`ep_size` must divide `fsdp_size * tp_size`.")

        if self.dp_size > 1 and self.pp_size > 1:
            raise ValueError(
                "Combining FSDP with pipeline parallelism is not supported yet. "
                "Use DistributedConfig(tp_size=N, fsdp_size=M), or combine TP and PP."
            )

    def _validate_resolved_ep_plan(self, ep_plan: dict[str, str]):
        if self.ep_size <= 1 or not ep_plan:
            return
        if "ep_dispatch_experts" in ep_plan.values():
            if self.pp_size > 1:
                raise ValueError("Combining token dispatch with pipeline parallelism is not supported/tested yet.")
            if not is_torch_greater_or_equal("2.7"):
                raise OSError("Expert-parallel token dispatch requires `torch>=2.7`.")

    @classmethod
    def from_dict(cls, config_dict: dict, **kwargs) -> "DistributedConfig":
        merged = {**config_dict, **kwargs}
        valid_keys = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: value for key, value in merged.items() if key in valid_keys})

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json_string(self) -> str:
        return json.dumps(self.to_dict(), indent=2) + "\n"

    def to_json_file(self, json_file_path: str | os.PathLike):
        with open(json_file_path, "w", encoding="utf-8") as handle:
            handle.write(self.to_json_string())

    def __repr__(self):
        return f"{self.__class__.__name__} {self.to_json_string()}"


__all__ = ["DistributedConfig"]
