# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned configuration and mesh preparation for native distributed loading.

The configuration, mesh creation and ``prepare_distribute_model`` entry point
are package-owned; the framework parallel modules still apply the resolved
tensor, expert, pipeline and FSDP plans.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Literal

from .import_utils import is_torch_greater_or_equal
from .logging import get_logger


if TYPE_CHECKING:
    import torch


logger = get_logger(__name__)

_DISTRIBUTED_BACKEND_MAP = {
    "cuda": "nccl",
    "cpu": "gloo",
    "xpu": "xccl",
    "hpu": "hccl",
    "neuron": "neuron",
    "tpu": "tpu_dist",
}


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


def get_distributed_backend(device_type: str) -> str:
    """Return the ``torch.distributed`` backend for ``device_type``."""
    try:
        return _DISTRIBUTED_BACKEND_MAP[device_type]
    except KeyError:
        raise ValueError(f"No distributed backend found for device type '{device_type}'") from None


def _current_device_type() -> str:
    import torch

    return torch._C._get_accelerator().type


def _bind_local_device(device_type: str, local_rank: int) -> torch.device:
    """Bind this process to its accelerator and return the device (no binding on CPU)."""
    import torch

    if device_type == "cpu":
        return torch.device(device_type)
    # torch_tpu gives each process a single chip, always at index 0
    device_index = torch.accelerator.current_device_index() if device_type == "tpu" else local_rank
    torch.accelerator.set_device_index(device_index)
    return torch.device(device_type, device_index)


def _ensure_torch_distributed(device_type: str | None = None) -> None:
    """Initialize ``torch.distributed`` if it is not already initialized."""
    import torch

    if torch.distributed.is_initialized():
        return
    if device_type is None:
        device_type = _current_device_type()
    if device_type == "mps":
        logger.warning_once(
            "PyTorch's built-in DeviceMesh/DTensor stack does not support an MPS mesh. Falling back to CPU."
        )
        device_type = "cpu"
    try:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = get_distributed_backend(device_type)

        # Bind the accelerator before init so the process group is created with a
        # device_id, otherwise collectives like barrier() warn (and may spin up an
        # extra NCCL comm) about the missing device binding.
        device = _bind_local_device(device_type, local_rank)
        # Only pass device_id to backends that support communicator splitting, for now we limit
        # it to NCCL: a bound device makes DeviceMesh create its subgroups with `split_group`,
        # which fails on backends without split support (e.g. Neuron).
        device_id = device if backend == "nccl" else None
        torch.distributed.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            device_id=device_id,
            # Sharded loading takes tens of minutes with high rank skew; the default 10-minute watchdog is too short
            timeout=timedelta(hours=2),
        )
    except Exception as e:
        raise OSError(
            "We tried to initialize torch.distributed for you, but it failed. Make "
            "sure you init torch distributed in your script to use distributed training."
        ) from e


class DistributedDeviceMesh:
    """Device meshes for dense and expert parameters.

    Dense layers use ``(pp, dp_replicate, fsdp, tp)`` while experts use
    ``(pp, dp_replicate, efsdp, ep)``. Both views cover the same ranks.
    """

    def __init__(self, dense_mesh, expert_mesh):
        self._dense_mesh = dense_mesh
        self._expert_mesh = expert_mesh
        self._unit_meshes = {}

    def get_mesh(self, dims: str | tuple[str, ...]):
        """Select expert axes for ``ep``/``efsdp``, otherwise dense axes."""
        dims = (dims,) if isinstance(dims, str) else dims
        mesh = self._expert_mesh if "ep" in dims or "efsdp" in dims else self._dense_mesh
        return mesh[dims]

    def get_unit_mesh(self, unit_number: int):
        """Return a 2-D ``(units, replicas)`` view of the ``tp`` mesh."""
        from torch.distributed.device_mesh import DeviceMesh

        tp_mesh = self.get_mesh("tp")
        groups = math.gcd(unit_number, tp_mesh.size())
        if groups not in self._unit_meshes:
            self._unit_meshes[groups] = DeviceMesh(
                device_type=tp_mesh.device_type,
                mesh=tp_mesh.mesh.reshape(groups, tp_mesh.size() // groups),
                mesh_dim_names=["tp", "unit_replicate"],
            )
        return self._unit_meshes[groups]


def initialize_distributed_mesh(
    distributed_config: DistributedConfig,
) -> tuple[torch.device | None, DistributedDeviceMesh | None]:
    """Create a device mesh containing every configured parallel dimension."""
    import torch

    mesh_shape = (
        distributed_config.pp_size,
        distributed_config.dp_replicate_size,
        distributed_config.fsdp_size,
        distributed_config.tp_size,
    )
    if mesh_shape == (1, 1, 1, 1):
        return None, None

    device_type = _current_device_type()
    if distributed_config.tp_size > 1 and device_type == "mps":
        raise RuntimeError("Tensor parallelism is not supported on MPS devices.")

    _ensure_torch_distributed(device_type)
    world_size = torch.distributed.get_world_size()
    expected_world_size = math.prod(mesh_shape)
    if expected_world_size != world_size:
        raise RuntimeError(
            f"The parallel mesh requires {expected_world_size} processes, but world_size is {world_size}."
        )

    device_map = _bind_local_device(device_type, int(os.environ.get("LOCAL_RANK", 0)))

    dense_mesh = torch.distributed.init_device_mesh(
        device_type,
        mesh_shape,
        mesh_dim_names=("pp", "dp_replicate", "fsdp", "tp"),
    )
    expert_mesh = torch.distributed.init_device_mesh(
        device_type,
        (
            distributed_config.pp_size,
            distributed_config.dp_replicate_size,
            distributed_config.efsdp_size,
            distributed_config.ep_size,
        ),
        mesh_dim_names=("pp", "dp_replicate", "efsdp", "ep"),
    )
    return device_map, DistributedDeviceMesh(dense_mesh, expert_mesh)


def prepare_distribute_model(
    distributed_config: DistributedConfig | dict | None,
    device_map=None,
) -> tuple[DistributedConfig | None, object, DistributedDeviceMesh | None]:
    """Validate the distributed config and create its device mesh."""
    if distributed_config is None:
        return None, device_map, None

    if isinstance(distributed_config, dict):
        distributed_config = DistributedConfig.from_dict(distributed_config)

    if distributed_config.tp_size == 1 and distributed_config.dp_size == 1 and distributed_config.pp_size == 1:
        return distributed_config, device_map, None

    if distributed_config.tp_size > 1 and device_map is not None:
        raise ValueError("Tensor parallelism and `device_map` are mutually exclusive.")
    if distributed_config.dp_size > 1 and not is_torch_greater_or_equal("2.8"):
        raise OSError("FSDP2 requires `torch>=2.8` (distributed checkpoint save/load).")

    device_map, mesh_manager = initialize_distributed_mesh(distributed_config)
    return distributed_config, device_map, mesh_manager


__all__ = [
    "DistributedConfig",
    "DistributedDeviceMesh",
    "get_distributed_backend",
    "initialize_distributed_mesh",
    "prepare_distribute_model",
]
