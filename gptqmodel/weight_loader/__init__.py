# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel's explicit weight loading, placement and offload.

This package replaces every use of Accelerate in GPT-QModel. It depends only
on ``torch`` and ``safetensors``.

* :class:`Placement`: explicit module path -> device rules (see ``placement.py``)
* :mod:`.planner`: ``plan_layers`` / ``plan_budget`` explicit placement policies
* :class:`WeightLoader`: streams a checkpoint onto those devices and attaches
  execution hooks
* :mod:`.hooks`: ``AlignDevicesHook`` / ``CpuOffload`` execution hooks
* :mod:`.session` / :mod:`.plan` / :mod:`.translate` / :mod:`.source`: checkpoint-backed
  shell materialization (``CheckpointSource``; import ``.source`` / ``.translate``
  directly, they depend on GPT-QModel model code)
* :mod:`.reader`: targeted, lifetime-bound partial mmaps (never a whole-shard map)
* :mod:`.safety`: strict safetensors / GGUF validation (no pickle)
* :mod:`.store`: on-disk offload store
* :mod:`.tensors`: tensor placement, tie and meta-init primitives
"""

from .device import (
    ACCEL,
    accelerator_count,
    accelerator_device,
    accelerator_free_memory,
    accelerator_type,
    clear_device_cache,
    convert_bytes,
    convert_file_size_to_int,
    find_device,
    normalize_device,
    send_to_device,
)
from .hooks import (
    AlignDevicesHook,
    CpuOffload,
    ModelHook,
    ModuleHook,
    SequentialHook,
    UserCpuOffloadHook,
    add_hook_to_module,
    align_module_device,
    attach_align_device_hook,
    cpu_offload_with_hook,
    disk_offload,
    has_offloaded_params,
    iter_hooks,
    module_hook,
    remove_hook_from_module,
    remove_hook_from_submodules,
)
from .loader import (
    LoadReport,
    WeightLoader,
    checkpoint_files,
    load_into_existing,
    load_state_dict,
    read_checkpoint,
)
from .placement import Placement, PlacementError, Target
from .plan import TensorPlan, execute
from .planner import placement_units, plan_auto, plan_budget, plan_layers
from .reader import CheckpointIndex, SafetensorsHandle, TensorRef, mapped_bytes, read_tensors, safe_open
from .safety import UnsafeCheckpointError, ensure_safe_checkpoint, validate_gguf, validate_safetensors
from .session import CheckpointSession
from .store import (
    OffloadedWeightsLoader,
    PrefixedDataset,
    load_offloaded_weight,
    offload_state_dict,
    offload_weight,
    save_offload_index,
)
from .tensors import (
    find_tied_parameters,
    get_max_layer_size,
    get_non_persistent_buffers,
    init_empty_weights,
    init_on_device,
    named_module_tensors,
    recursive_getattr,
    retie_parameters,
    set_module_tensor_to_device,
)


__all__ = [
    "CheckpointSession",
    "TensorPlan",
    "execute",
    "CheckpointIndex",
    "SafetensorsHandle",
    "safe_open",
    "TensorRef",
    "mapped_bytes",
    "read_checkpoint",
    "read_tensors",
    "ACCEL",
    "accelerator_count",
    "accelerator_device",
    "accelerator_free_memory",
    "accelerator_type",
    "AlignDevicesHook",
    "CpuOffload",
    "LoadReport",
    "ModelHook",
    "ModuleHook",
    "OffloadedWeightsLoader",
    "Placement",
    "PlacementError",
    "PrefixedDataset",
    "SequentialHook",
    "Target",
    "UnsafeCheckpointError",
    "UserCpuOffloadHook",
    "WeightLoader",
    "add_hook_to_module",
    "align_module_device",
    "attach_align_device_hook",
    "checkpoint_files",
    "clear_device_cache",
    "convert_bytes",
    "convert_file_size_to_int",
    "cpu_offload_with_hook",
    "disk_offload",
    "ensure_safe_checkpoint",
    "find_device",
    "find_tied_parameters",
    "get_max_layer_size",
    "get_non_persistent_buffers",
    "has_offloaded_params",
    "init_empty_weights",
    "init_on_device",
    "iter_hooks",
    "load_into_existing",
    "load_offloaded_weight",
    "load_state_dict",
    "module_hook",
    "named_module_tensors",
    "normalize_device",
    "offload_state_dict",
    "offload_weight",
    "placement_units",
    "plan_auto",
    "plan_budget",
    "plan_layers",
    "recursive_getattr",
    "remove_hook_from_module",
    "remove_hook_from_submodules",
    "retie_parameters",
    "save_offload_index",
    "send_to_device",
    "set_module_tensor_to_device",
    "validate_gguf",
    "validate_safetensors",
]
