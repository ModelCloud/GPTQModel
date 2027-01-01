# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import collections
import copy
import hashlib
import itertools
import json
import math
import operator
import os
import secrets
import shutil
import stat
import struct
import sys
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union

import pcre
import torch
import torch.nn as nn
from packaging import version
from torch.nn.modules.conv import _ConvNd

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT
from gptqmodel_torch.conv1d import is_conv1d
from gptqmodel_torch.model_nodes import inherit_module_node
from gptqmodel_torch.projection_bias import ProjectionBias

from ..adapter.adapter import LORA_MERGED_WEIGHT_PATHS, Adapter
from ..exllamav3.trellis import EXL3_CODEBOOK_MARKERS
from ..looper.named_module import NamedModule
from ..models._const import (
    CPU,
    DEVICE,
    EXPERT_INDEX_PLACEHOLDER,
    SUPPORTS_MODULE_TYPES,
)
from ..models.ports.runtime import ConfigBase, Conv1D, build_glob_alternation, id_tensor_storage
from ..nn_modules.qlinear import (
    QZEROS_FORMAT_BUFFER,
    AWQuantLinear,
    BaseQuantLinear,
    GPTQQuantLinear,
    checkpoint_qzeros_layout,
    legacy_qzeros_columns,
    qzeros_bytes_already_v2_under_a_v1_label,
    qzeros_standard_shape,
    qzeros_symmetric_word,
    qzeros_word_for_dtype,
)
from ..nn_modules.qlinear._g_idx import canonical_g_idx, has_group_layout
from ..quantization import FORMAT, QuantizeConfig
from ..quantization.config import (
    FORMAT_FIELD_CHECKPOINT,
    FORMAT_FIELD_CODE,
    META_FIELD_EXPORT_ID,
    META_FIELD_QUANTIZER,
    META_QUANTIZER_GPTQMODEL,
    METHOD,
    GPTQConfig,
    ResolvedModuleConfig,
    _normalize_quant_bits,
    dynamic_get,
    dynamic_matching_pattern,
    quant_bits_width,
    resolve_model_rotation,
    resolve_quant_format,
)
from ..quantization.module_config import resolve_module_constructor_config
from ..weight_loader import (
    AlignDevicesHook,
    CpuOffload,
    Placement,
    PlacementError,
    SequentialHook,
    Target,
    UserCpuOffloadHook,
    WeightLoader,
    add_hook_to_module,
    cpu_offload_with_hook,
    find_tied_parameters,
    has_offloaded_params,
    load_into_existing,
    remove_hook_from_module,
    retie_parameters,
    safe_open,  # targeted mmaps, never a whole shard
)
from .artifact_security import REMAP_SCRATCH_PREFIX
from .backend import BACKEND, normalize_backend
from .checkpoint_paths import assert_auxiliary_copy_allowed
from .ctx import ctx
from .device import get_device
from .host import to_cpu, to_cpu_pinned_staged
from .hub import cached_file, hf_hub_download, model_info
from .importer import is_offload_placement, select_quant_linear, signed_scale_backend, validate_quant_linear
from .kernel import snapshot_kernel_config
from .loading import get_config_dtype, resolve_checkpoint_subfolder
from .logger import log_time_block, setup_logger
from .model_dequant import (
    _correct_gptq_v1_qzeros,
    _correct_legacy_int3_qzeros,
    _revert_gptq_v1_qzeros_correction,
    pack_cols,
)
from .p2p import safe_module_to, safe_move_to
from .packing import (
    _auto_pack_impl,
    _is_accelerator_pack_family,
    _normalize_pack_impl,
    _pack_target_family,
    _requests_auto_pack_impl,
)
from .tensor import tensor_buffer
from .tied_weights import snapshot_materialized_tied_weights, tied_weights_keys
from .torch import HAS_CUDA, as_torch_device, release_pinned_host_cache, torch_empty_cache


log = setup_logger()
_REQUIRES_VERSION_RE = pcre.compile(r"(<=|>=|==|<|>)\s*([\d\.]+)")


_DTYPE_SAFE_MAP = {
    torch.float32: ("F32", 4),
    torch.float16: ("F16", 2),
    torch.float64: ("F64", 8),
    torch.bfloat16: ("BF16", 2),
    torch.int64: ("I64", 8),
    torch.int32: ("I32", 4),
    torch.int16: ("I16", 2),
    torch.int8: ("I8", 1),
    torch.uint8: ("U8", 1),
    torch.bool: ("BOOL", 1),
}

# TODO: keep the float8 entries below in sync with ``_FLOAT8_DTYPE_NAMES``.
#
# Gotcha 1 — the header identifier is NOT ``"F8_" + name.upper()``. The
# safetensors JSON schema uses short names that drop the ``fn`` suffix and the
# ``fnu`` marker: ``torch.float8_e4m3fn`` -> ``F8_E4M3``,
# ``torch.float8_e5m2`` -> ``F8_E5M2``, ``torch.float8_e8m0fnu`` -> ``F8_E8M0``.
# Guessing the identifier (e.g. emitting ``F8_E4M3FN``) makes the reader reject the
# whole file with "unknown variant" while unpacking the header. Verified against
# safetensors 0.8.0. Add new entries by checking the accepted spelling, never by
# transforming the torch dtype name.
#
# Gotcha 2 — every supported float8 dtype needs an entry here as well as in
# ``_FLOAT8_DTYPE_NAMES``. The FNUZ variants use the explicit safetensors IDs
# ``F8_E4M3FNUZ`` and ``F8_E5M2FNUZ``; streaming export and reference offload
# both use this map when writing their headers.
#
# The failure mode when a dtype is missing here is a hard ``NotImplementedError``
# from ``_torch_dtype_to_safetensors`` at export time, not silent byte corruption.
# A widened ``_FLOAT8_DTYPE_NAMES`` does NOT automatically become exportable: the
# two tuples are intentionally separate (sizes vs. serializable identifiers), so
# adding a name in one place without the other silently leaves the dtype
# unexportable. This is a known wart; deriving both from a single
# ``(torch_name, safetensors_id, num_bytes)`` table would remove it.
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_SAFE_MAP[torch.float8_e4m3fn] = ("F8_E4M3", 1)
if hasattr(torch, "float8_e5m2"):
    _DTYPE_SAFE_MAP[torch.float8_e5m2] = ("F8_E5M2", 1)
if hasattr(torch, "float8_e4m3fnuz"):
    _DTYPE_SAFE_MAP[torch.float8_e4m3fnuz] = ("F8_E4M3FNUZ", 1)
if hasattr(torch, "float8_e5m2fnuz"):
    _DTYPE_SAFE_MAP[torch.float8_e5m2fnuz] = ("F8_E5M2FNUZ", 1)
if hasattr(torch, "float8_e8m0fnu"):
    _DTYPE_SAFE_MAP[torch.float8_e8m0fnu] = ("F8_E8M0", 1)

_FLOAT8_DTYPE_NAMES = tuple(
    name
    for name in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    )
    if hasattr(torch, name)
)
_FLOAT4_PACKED_DTYPE_NAMES = tuple(
    name for name in ("float4_e2m1fn_x2",) if hasattr(torch, name)
)

# Byte-size fallbacks keep ancillary metadata math working for torch floatx
# dtypes even when the current safetensors header schema cannot serialize them.
_DTYPE_NUM_BYTES = dict.fromkeys((*[getattr(torch, name) for name in _FLOAT8_DTYPE_NAMES], *[getattr(torch, name) for name in _FLOAT4_PACKED_DTYPE_NAMES]), 1)


_DTYPE_STR_MAP = {
    "float32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "half": torch.float16,
    "float64": torch.float64,
    "double": torch.float64,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "long": torch.int64,
    "int32": torch.int32,
    "int": torch.int32,
    "int16": torch.int16,
    "short": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}

for name in _FLOAT8_DTYPE_NAMES:
    dtype = getattr(torch, name)
    _DTYPE_STR_MAP[name] = dtype
    _DTYPE_STR_MAP[f"f8_{name.removeprefix('float8_')}"] = dtype

if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_STR_MAP["f8_e4m3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _DTYPE_STR_MAP["f8_e5m2"] = torch.float8_e5m2
if hasattr(torch, "float8_e8m0fnu"):
    _DTYPE_STR_MAP["float8_e8m0"] = torch.float8_e8m0fnu
    _DTYPE_STR_MAP["f8_e8m0"] = torch.float8_e8m0fnu

for name in _FLOAT4_PACKED_DTYPE_NAMES:
    dtype = getattr(torch, name)
    _DTYPE_STR_MAP[name] = dtype
    _DTYPE_STR_MAP[f"f4_{name.removeprefix('float4_')}"] = dtype

MoETopKState = List[Tuple[nn.Module, str, int]]

MOE_TOPK_FIELD_NAMES = [
    "top_k",
    "moe_k", # ernie4_5_vl_moe
    # K2 Horizon's MoVA router uses this name instead of ``top_k``.
    "num_experts_per_tok",
]

MOE_NUM_EXPERTS_FIELD_NAMES = [
    "routed_experts",
    "num_experts",
    "moe_num_experts",  # ernie4_5_vl_moe
]


def _torch_dtype_num_bytes(dtype: torch.dtype) -> int:
    if dtype in _DTYPE_SAFE_MAP:
        return _DTYPE_SAFE_MAP[dtype][1]
    if dtype in _DTYPE_NUM_BYTES:
        return _DTYPE_NUM_BYTES[dtype]
    raise NotImplementedError(f"Unsupported dtype for safetensors export: {dtype}")


def _torch_dtype_to_safetensors(dtype: torch.dtype) -> str:
    if dtype not in _DTYPE_SAFE_MAP:
        raise NotImplementedError(f"Unsupported dtype for safetensors export: {dtype}")
    return _DTYPE_SAFE_MAP[dtype][0]


def _dtype_string_to_torch(dtype_str: Optional[str], fallback: torch.dtype) -> torch.dtype:
    if dtype_str is None:
        return fallback
    key = dtype_str.lower()
    return _DTYPE_STR_MAP.get(key, fallback)


@dataclass(frozen=True)
class OffloadTensorRef:
    path: str
    torch_dtype: torch.dtype
    shape: Tuple[int, ...]
    format: str  # 'dat' or 'safetensors'
    weight_name: Optional[str] = None
    data_offsets: Optional[Tuple[int, int]] = None
    sha256: Optional[str] = None

    @property
    def num_bytes(self) -> int:
        return _torch_dtype_num_bytes(self.torch_dtype) * math.prod(self.shape or (1,))


@dataclass
class TensorSource:
    name: str
    torch_dtype: torch.dtype
    shape: Tuple[int, ...]
    source: Union[torch.Tensor, OffloadTensorRef]

    @property
    def num_bytes(self) -> int:
        return _torch_dtype_num_bytes(self.torch_dtype) * math.prod(self.shape or (1,))

_ACCELERATE_HOOK_MODULES = {
    "AlignDevicesHook": "accelerate.hooks",
    "SequentialHook": "accelerate.hooks",
    "CpuOffload": "accelerate.hooks",
    "UserCpuOffloadHook": "accelerate.hooks",
    "PrefixedDataset": "accelerate.utils.offload",
    "OffloadedWeightsLoader": "accelerate.utils.offload",
}


def _hook_types(ours: type) -> tuple:
    """``ours`` plus Accelerate's class of the same name, if Accelerate is loaded.

    GPT-QModel's own loads carry :mod:`gptqmodel.weight_loader` hooks; a plain
    Transformers ``device_map`` load (HF bridge) carries Accelerate's, which
    implement the same protocol. Accelerate is never imported here: a model
    can only carry its hooks once it was imported.
    """

    module = sys.modules.get(_ACCELERATE_HOOK_MODULES.get(ours.__name__, ""))
    theirs = getattr(module, ours.__name__, None) if module is not None else None
    return (ours,) if theirs is None or theirs is ours else (ours, theirs)


def _iter_cpu_offload_hooks(model: nn.Module):
    """Yield every ``CpuOffload`` hook on ``model``, including nested ones."""

    for module in model.modules():
        pending = [module.__dict__.get("_hf_hook")]
        while pending:
            hook = pending.pop()
            if hook is None:
                continue
            if isinstance(hook, _hook_types(SequentialHook)):
                pending.extend(hook.hooks)
            elif isinstance(hook, _hook_types(CpuOffload)):
                yield hook


def _cpu_offload_hook_of(module: nn.Module):
    """Return the ``CpuOffload`` hook attached to ``module``, if any."""

    pending = [module.__dict__.get("_hf_hook")]
    while pending:
        hook = pending.pop()
        if hook is None:
            continue
        if isinstance(hook, _hook_types(SequentialHook)):
            pending.extend(hook.hooks)
        elif isinstance(hook, _hook_types(CpuOffload)):
            return hook
    return None


def _transfer_cpu_offload_hook(
    model: nn.Module,
    old_module: nn.Module,
    new_module: nn.Module,
) -> None:
    """Move an offload hook from a replaced module to its replacement.

    Requantize replaces an offloaded dense endpoint (``lm_head``) with a packed
    module. The old hook's ``UserCpuOffloadHook`` kept the detached dense module
    as ``prev_module_hook.model``, and the first offloaded decoder layer reads
    that model's parameters before every forward, raising ``StopIteration``
    (#6348). The replacement gets a fresh hook with the same execution device
    and predecessor, and every chain link that pointed at the old module is
    repointed at the replacement.
    """

    old_hook = _cpu_offload_hook_of(old_module)
    if old_hook is None:
        return

    execution_device = old_hook.execution_device
    prev_module_hook = old_hook.prev_module_hook
    # ``CpuOffload`` resolves a packed (buffer-only) module's device itself,
    # so the remaining chain links need no conversion.
    # Detach the old stack before publishing the replacement; the detached
    # module must not keep a hook whose chain still points into the live model.
    remove_hook_from_module(old_module)

    new_hook = CpuOffload(
        execution_device=execution_device,
        prev_module_hook=prev_module_hook,
    )
    add_hook_to_module(new_module, new_hook)
    new_user_hook = UserCpuOffloadHook(new_module, new_hook)
    for hook in _iter_cpu_offload_hooks(model):
        prev = hook.prev_module_hook
        if isinstance(prev, _hook_types(UserCpuOffloadHook)) and prev.model is old_module:
            hook.prev_module_hook = new_user_hook


def install_quant_module(
    module_root: nn.Module,
    name: str,
    quant_module: nn.Module,
) -> nn.Module:
    """Publish a fully built and packed quant module with one assignment.

    Finalization used to swap the float projection for an empty kernel
    (``register_buffers=False``) and only then call ``pack_module()``, so a
    Ctrl-C or exception inside packing left a module in the tree that owned no
    ``qweight``/``qzeros``/``scales``/``g_idx``. Every later forward then
    raised ``AttributeError`` (issue #5089). Callers build and pack the module
    off-tree and call this function last, so the tree only ever sees a complete
    module or the untouched float one.
    """

    current_module = get_module(module_root, name)
    if current_module is not None and current_module is not quant_module:
        _transfer_cpu_offload_hook(module_root, current_module, quant_module)
    set_module(module_root, name, quant_module)
    return quant_module


def _module_all_on_device(module: nn.Module, device: torch.device) -> bool:
    """Every parameter and buffer already lives on ``device``."""

    for tensor in itertools.chain(module.parameters(), module.buffers()):
        if tensor.device != device:
            return False
    return True


def _module_has_meta_tensors(module: nn.Module) -> bool:
    for param in module.parameters(recurse=True):
        if getattr(param, "is_meta", False) or param.device.type == "meta":
            return True
    for buf in module.buffers(recurse=True):
        if getattr(buf, "is_meta", False) or buf.device.type == "meta":
            return True
    return False


def move_to(obj: torch.Tensor | nn.Module, device: torch.device, dtype: torch.dtype = None):
    device = as_torch_device(device)
    if isinstance(obj, nn.Module) and _module_has_meta_tensors(obj):
        if not has_offloaded_params(obj):
            raise NotImplementedError(
                "Cannot move a module that still contains meta tensors without offload hooks. "
                "Materialize it first before calling move_to()."
            )

        # Disk-offloaded modules keep meta placeholders until they are
        # explicitly restored, so materialize those leaves before the device move.
        from .offload import undo_offload_to_disk

        return undo_offload_to_disk(obj, device=device, dtype=dtype)

    if isinstance(obj, nn.Module):
        # A module is only fully moved when *every* registered tensor matches.
        # The representative device alone would leave a buffer (or a later
        # parameter) behind when the first parameter already sat on the target (#7818).
        if dtype is not None or not _module_all_on_device(obj, device):
            obj = safe_module_to(obj, device, dtype=dtype)
    elif obj.device != device or dtype is not None:
        # Cross-device moves must be direction-aware: on an asymmetric ROCm
        # topology a direct peer copy segfaults instead of raising.
        obj = safe_move_to(obj, device, dtype=dtype)

    return obj


def move_module_to_cpu_pinned(
    module: nn.Module,
    *,
    pin_min_bytes: int = 0,
    chunk_bytes: int = 64 * 1024 * 1024,
) -> nn.Module:
    """Move a module to CPU through a bounded, reused pinned staging buffer.

    This is the module-level wrapper around :func:`to_cpu_pinned_staged`; it
    shares one pinned buffer and one stream per device across every tensor in
    the module. See that function for the copy contract.
    """

    streams: dict[torch.device, torch.cuda.Stream] = {}
    staging: dict[torch.dtype, torch.Tensor] = {}

    def to_cpu(tensor: torch.Tensor) -> torch.Tensor:
        return to_cpu_pinned_staged(
            tensor,
            pin_min_bytes=pin_min_bytes,
            chunk_bytes=chunk_bytes,
            staging=staging,
            streams=streams,
        )

    moved = module._apply(to_cpu)
    for stream in streams.values():
        stream.synchronize()
    return moved


def nested_move_to(v, device, dtype: torch.dtype = None):
    if isinstance(v, torch.Tensor):
        return move_to(v, device=device, dtype=dtype)

    elif isinstance(v, dict):
        return {
            k: nested_move_to(val, device=device, dtype=dtype)
            for k, val in v.items()
        }

    elif isinstance(v, (list, tuple)):
        return type(v)(
            nested_move_to(e, device=device, dtype=dtype)
            for e in v
        )

    else:
        return v


def find_modules(
    module: nn.Module, layers=None, name: str = "", *, include_external_conv1d: bool = False,
) -> Dict[str, nn.Module]:
    """Find matching leaves by dotted path, optionally accepting the Conv1D layout."""
    if not layers:
        layers = SUPPORTS_MODULE_TYPES

    if isinstance(module, tuple(layers)) or (include_external_conv1d and is_conv1d(module)):
        return {name: module}

    res = {}
    for child_name, child in module.named_children():
        child_path = f"{name}.{child_name}" if name else child_name
        res.update(
            find_modules(
                child, layers=layers, name=child_path, include_external_conv1d=include_external_conv1d,
            )
        )
    return res


def get_module_by_name(module, child_name):
    # get the child module by its name relative to the module
    for name, m in module.named_modules():
        if name == child_name:
            return m
    raise ValueError(f"Cannot find child_name {child_name} in module {module}")


def get_module_by_name_prefix(model, module_name: Union[List[str], str]):
    """Resolve the first path that is exactly ``prefix`` or a dotted descendant.

    A plain ``startswith`` test treats ``mlp_extra`` as ``mlp`` and can silently
    select a sibling instead of the declared module. Prefer an exact path, then
    reject ambiguous descendant matches instead of choosing among them.
    """
    module_name_list = module_name if isinstance(module_name, list) else [module_name]
    modules = dict(model.named_modules())
    for prefix in module_name_list:
        if isinstance(prefix, str) and prefix in modules:
            return modules[prefix], prefix
    for prefix in module_name_list:
        if not isinstance(prefix, str) or not prefix:
            continue
        matches = [
            (name, module)
            for name, module in modules.items()
            if name.startswith(f"{prefix}.")
        ]
        if len(matches) == 1:
            return matches[0][1], prefix
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous module prefix {prefix!r}: matches {[name for name, _ in matches[:8]]}"
            )

    return None, ""


def thinker_text_model(model: nn.Module) -> nn.Module:
    """Return the text decoder owned by a Qwen Omni ``thinker`` submodule.

    transformers 5.22 moved the decoder from ``thinker.model`` to
    ``thinker.model.language_model``; older releases keep ``embed_tokens``,
    ``layers``, ``norm`` and ``rotary_emb`` directly on ``thinker.model``.
    """

    thinker = getattr(model, "thinker", model)
    inner = getattr(thinker, "model", thinker)
    return getattr(inner, "language_model", inner)


def thinker_text_prefix(model: nn.Module) -> str:
    """Return the module path of the Qwen Omni thinker text decoder.

    The path is relative to ``model`` and mirrors what
    :func:`thinker_text_model` resolves, so ``model.get_submodule(path)`` is
    the decoder whether ``model`` is the outer Omni wrapper or a bare thinker.
    An empty string means ``model`` is already the decoder.
    """

    parts = []
    node = model
    if hasattr(node, "thinker"):
        parts.append("thinker")
        node = node.thinker
    if hasattr(node, "model"):
        parts.append("model")
        node = node.model
    if getattr(node, "language_model", None) is not None:
        parts.append("language_model")
    return ".".join(parts)


def thinker_multimodal_model(model: nn.Module) -> nn.Module:
    """Return the module that owns the thinker's visual and audio encoders.

    transformers 5.22 moved them from ``thinker`` to ``thinker.model``.
    """

    thinker = getattr(model, "thinker", model)
    inner = getattr(thinker, "model", thinker)
    return inner if hasattr(inner, "visual") else thinker


def get_layers_with_prefixes(model, module_name: Union[List[str], str]):
    """Resolve one or more layer containers into a flat layer list plus per-layer names.

    Existing model definitions often expose a single `layers` ModuleList, but some
    architectures split the decoder into multiple stacks that still need to be
    quantized as one ordered sequence. This helper flattens every matching layer
    container while preserving the source prefix for each layer.
    """

    module_name_list = module_name if isinstance(module_name, list) else [module_name]

    layers = []
    layer_names = []
    seen_container_ids = set()

    for prefix in module_name_list:
        if not prefix:
            continue
        try:
            module = get_module_by_name(model, prefix)
        except ValueError:
            module = None
        if module is None:
            continue

        container_id = id(module)
        if container_id in seen_container_ids:
            continue
        seen_container_ids.add(container_id)

        if isinstance(module, (nn.ModuleList, list, tuple)):
            for local_index, layer in enumerate(module):
                if isinstance(layer, nn.Module):
                    layers.append(layer)
                    layer_names.append(f"{prefix}.{local_index}")
        elif isinstance(module, nn.Module):
            layers.append(module)
            layer_names.append(prefix)

    if layers:
        return layers, layer_names

    module, prefix = get_module_by_name_prefix(model, module_name_list)
    if module is None:
        return None, []
    if isinstance(module, (nn.ModuleList, list, tuple)):
        return list(module), [f"{prefix}.{index}" for index in range(len(module))]
    return [module], [prefix]


def get_layer_name(layer_names: Union[List[str], str, None], layer_index: int) -> str:
    """Return the concrete full layer path for one flattened layer index."""

    if not layer_names:
        return ""
    if isinstance(layer_names, str):
        return layer_names
    if layer_index < len(layer_names):
        return layer_names[layer_index]
    return layer_names[-1]


def get_module_by_name_suffix(model, module_name: str):
    """Resolve a path suffix at a dotted segment boundary.

    Exact paths win. Multiple suffix matches are an error: returning the first
    one makes device placement and quantization depend on module registration
    order.
    """
    modules = dict(model.named_modules())
    exact = modules.get(module_name)
    if exact is not None:
        return exact
    matches = [
        (name, module)
        for name, module in modules.items()
        if name.endswith(f".{module_name}")
    ]
    if len(matches) == 1:
        return matches[0][1]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous module suffix {module_name!r}: matches {[name for name, _ in matches[:8]]}"
        )
    return None

def get_module(module, key: str, *, strict: bool = False):
    """Resolve dotted ``key`` below ``module`` with one ``getattr`` per segment.

    Numeric segments index ``ModuleList`` children, and the result may be a
    parameter or buffer. A missing segment yields ``None``, or raises
    ``AttributeError`` when ``strict``.
    """
    for name in key.split("."):
        module = getattr(module, name) if strict else getattr(module, name, None)
    return module


def get_module_parent(root: nn.Module, path: str) -> Tuple[nn.Module, str]:
    """Return ``(parent, leaf)`` for dotted ``path``; the parent comes from ``root.get_submodule``."""
    parent_path, _, leaf = path.rpartition(".")
    return root.get_submodule(parent_path), leaf


def set_module(root: nn.Module, path: str, value: Any) -> None:
    """Bind ``value`` (a module, parameter or tensor) at dotted ``path`` below ``root``."""
    parent, leaf = get_module_parent(root, path)
    current = parent._modules.get(leaf)
    if current is not None and isinstance(value, nn.Module):
        inherit_module_node(current, value)
    setattr(parent, leaf, value)


def get_module_name(
    root: nn.Module,
    module: nn.Module,
    path: Optional[str] = None,
    *,
    allow_root: bool = True,
    unwrap_named: bool = False,
) -> str:
    """Return ``module``'s dotted path below ``root``.

    A caller-held ``path`` (``""`` names ``root``) is returned when it resolves
    to ``module``; a stale or missing one falls back to an O(N)
    ``named_modules()`` scan, which skips shared aliases. Per-linear callers
    pass the path they hold so lookup cost does not grow with depth (#5348).
    ``unwrap_named`` compares ``NamedModule`` wrappers by their wrapped module
    and defaults ``path`` to ``full_name``. ``allow_root=False`` rejects a scan
    that finds ``root`` itself.
    """
    target = module
    if unwrap_named and isinstance(module, NamedModule):
        target = module.module
        if path is None:
            path = module.full_name
    if path is not None:
        try:
            resolved = root.get_submodule(path)
        except (AttributeError, IndexError, KeyError):
            resolved = None
        if unwrap_named and isinstance(resolved, NamedModule):
            resolved = resolved.module
        if resolved is target:
            return path
        log.warning(
            "Module path `%s` does not resolve to the target module; "
            "falling back to a full named_modules() lookup.",
            path,
        )
    return _scan_module_name(root, target, allow_root=allow_root)


def _scan_module_name(root: nn.Module, module: nn.Module, *, allow_root: bool = True) -> str:
    for name, candidate in root.named_modules():
        if candidate is module:
            if not name and not allow_root:
                raise ValueError("Provided module is the root; expected a submodule.")
            return name
    raise ValueError("Could not find the given module within the target model.")

def make_quant(
    module,
    qcfg: QuantizeConfig,
    quant_result: Dict[str, Dict[str, Any]],
    backend: BACKEND,
    lm_head_name: str,
    *,
    pack: bool = False,
    device: DEVICE = None,
    dtype: Optional[torch.dtype] = None,
    bias_dtype: Optional[torch.dtype] = None,
    is_sharded: bool = False,
    cpu_offload: bool = False,
) -> Type[BaseQuantLinear]:

    bits = qcfg.runtime_bits
    group_size =qcfg.group_size
    extension = qcfg.adapter
    format = resolve_quant_format(qcfg.format, qcfg.method)
    desc_act = qcfg.desc_act
    sym = qcfg.sym
    dynamic = qcfg.dynamic
    pack_dtype = qcfg.pack_dtype
    init_kwargs = qcfg.quant_linear_init_kwargs()
    if isinstance(qcfg, GPTQConfig):
        init_kwargs.update(qcfg.signed_scale_init_kwargs())
    init_kwargs["kernel"] = snapshot_kernel_config(qcfg)

    export_quant_method = qcfg.export_quant_method()
    backend = normalize_backend(backend, quant_method=export_quant_method)

    if "gptq_signed_scales" in init_kwargs:
        # The re-save shell selects AUTO independently of the initial load.
        backend = signed_scale_backend(backend, device, load_bits=None if pack else bits, dtype=dtype)

    # BitBLAS-native checkpoints can load directly. Other formats need a compatible preload kernel first.
    if not pack and backend in [BACKEND.GPTQ_BITBLAS, BACKEND.AWQ_BITBLAS]:
        if format in (FORMAT.GPTQ, FORMAT.GPTQ_V2):
            backend = BACKEND.GPTQ_TORCH
        elif qcfg.method == METHOD.AWQ and format == FORMAT.GEMM:
            backend = BACKEND.AWQ_TORCH

    # returns multiple validated kernels
    quant_linear_candidates = select_quant_linear(
        bits=bits,
        group_size=group_size,
        desc_act=desc_act,
        sym=sym,
        backend=backend,
        format=format,
        quant_method=export_quant_method,
        pack=pack,
        dynamic=dynamic,
        device=device,
        pack_dtype=pack_dtype,
        dtype=dtype,
        multi_select=True,
        adapter=extension,
        is_sharded=is_sharded,
        cpu_offload=cpu_offload,
    )

    log.info(f"Kernel: candidates -> `[{', '.join(cls.__name__ for cls in quant_linear_candidates)}]`")

    # Per-module kernel selection: each submodule picks the first candidate that
    # validates against its resolved (possibly dynamic-overridden) quant config.
    linear_cls = create_quant_layer(
        linear_candidates=quant_linear_candidates,
        bits=bits,
        desc_act=desc_act,
        dynamic=dynamic,
        group_size=group_size,
        module=module,
        sym=sym,
        device=device,
        quant_result=quant_result,
        lm_head_name=lm_head_name,
        pack_dtype=pack_dtype,
        backend=backend,
        adapter=qcfg.adapter,
        format=format,
        init_kwargs=init_kwargs,
        dtype=dtype,
        bias_dtype=bias_dtype,
    )
    log.info(f"Kernel: selected -> `{linear_cls.__name__}`.")
    return linear_cls

def create_quant_module(
    name: str,
    linear_cls: Type[BaseQuantLinear],
    bits,
    desc_act: bool,
    dynamic,
    group_size: int,
    module: nn.Module,
    submodule: nn.Module,
    sym: bool,
    device: DEVICE,
    lm_head_name: str,
    pack_dtype: torch.dtype,
    format: FORMAT = FORMAT.GPTQ,
    backend: BACKEND = BACKEND.AUTO,
    register_buffers: bool = True,
    adapter: Optional[Adapter] = None,
    init_kwargs: Optional[Dict[str, Any]] = None,
    dtype: Optional[torch.dtype] = None,
    bias_dtype: Optional[torch.dtype] = None,
    resolved_module_config: Optional[ResolvedModuleConfig] = None,
    install: bool = True,

):
    from ..nn_modules.qlinear.torch import TorchQuantEmbeddings

    # An adapter only covers the modules named by its PEFT target list and
    # actually present in its tensor file. Passing it to every quantized module
    # made a standard partial LoRA (q_proj/v_proj only) assert on the modules it
    # does not cover (issue #4210).
    if adapter is not None:
        if not adapter.targets_module(name):
            adapter = None
        elif not adapter.has_weights(name):
            log.warn(
                f"Adapter: no LoRA tensors for targeted module `{name}`; skipping."
            )
            adapter = None

    # unwrap named module
    if isinstance(submodule, NamedModule):
        # print(f"offloading named module: {module.full_name}")
        submodule = submodule.module

    if isinstance(submodule, nn.Embedding):
        linear_cls = TorchQuantEmbeddings

    # submodule may be BaseQuantLinear, and the next QuantLinear is selected because of in_features/out_features
    # mismatch and other reasons.
    # In this case, need to call list_buffer() to get the device.
    if not isinstance(submodule, BaseQuantLinear):
        parameter = next(submodule.parameters(), None)
        if parameter is not None:
            ori_layer_device = parameter.device
        else:
            # Compressed checkpoints (for example MXFP8 routed experts) keep
            # their storage in buffers instead of parameters. The buffers sit
            # on the device the replacement layer must keep.
            ori_layer_device = next(submodule.buffers()).device
    else:
        ori_layer_device = submodule.list_buffers()[0].device

    # Transformers builds quantized models on the meta device before assigning
    # checkpoint tensors, so allow either CPU or meta here and keep the
    # replacement layer on the device the original layer occupied.
    if ori_layer_device.type not in {CPU.type, "meta"}:
        raise AssertionError(
            f"Expected `{name}` to reside on CPU or meta during quant module creation, "
            f"but found tensors on `{ori_layer_device}`."
        )

    if isinstance(submodule, NamedModule):
        in_features = submodule.state.get("in_features")
        out_features = submodule.state.get("out_features")
    elif isinstance(submodule, nn.Linear):
        in_features = submodule.in_features
        out_features = submodule.out_features
    elif isinstance(submodule, nn.Embedding):
        in_features = submodule.num_embeddings
        out_features = submodule.embedding_dim
    elif isinstance(submodule, _ConvNd):
        in_features = submodule.in_channels
        out_features = submodule.out_channels
    elif is_conv1d(submodule):
        in_features = submodule.weight.shape[0]
        out_features = submodule.weight.shape[1]
    elif isinstance(submodule, BaseQuantLinear):
        # if submodule is already a quant layer, we need to get in_features and out_features from the submodule
        in_features = submodule.in_features
        out_features = submodule.out_features
    else:
        raise NotImplementedError(f"Unsupported module {submodule}")

    projection_bias = ProjectionBias.resolve(submodule)
    bias = projection_bias is ProjectionBias.REQUIRED

    if resolved_module_config is not None and resolved_module_config.module_name != name:
        raise ValueError("resolved module config does not match quantized module name")
    if resolved_module_config is not None:
        overrides = (
            False
            if resolved_module_config.excluded
            else resolved_module_config.overrides
        )
    elif dynamic is not None:
        overrides = dynamic_get(dynamic=dynamic, module_name=name)
    else:
        overrides = None

    # One owner resolves the module's effective constructor settings. Packing
    # and checkpoint restore both consume this config instead of reinterpreting
    # dynamic overrides independently.
    module_config = resolve_module_constructor_config(
        bits=_normalize_quant_bits(bits, format_value=format),
        group_size=group_size,
        desc_act=desc_act,
        sym=sym,
        pack_dtype=pack_dtype,
        format=format,
        init_kwargs=init_kwargs,
        overrides=overrides,
    )
    if module_config is None:
        # negative module match, skip this module
        return
    tmp_bits = module_config.bits
    tmp_group_size = module_config.group_size
    tmp_desc_act = module_config.desc_act
    tmp_sym = module_config.sym
    tmp_pack_dtype = module_config.pack_dtype
    tmp_init_kwargs = module_config.options_dict()
    if tmp_init_kwargs.get("gptq_signed_scales") and (
        KERNEL_FEATURE.SIGNED_SCALES not in linear_cls.SUPPORTS or not isinstance(submodule, nn.Linear)
    ):
        raise ValueError(f"{name}: signed scales require a supported GPTQ linear projection.")

    validate_bits = tmp_bits if format == FORMAT.FTQ else quant_bits_width(tmp_bits)
    constructor_bits = tmp_bits if getattr(linear_cls, "QUANT_TYPE", None) == "gguf" else validate_bits

    # GPTQ modules need the checkpoint format to select between the continuous
    # (gptq/gptq_v2) and planar (gptq_p) packed layouts.
    if issubclass(linear_cls, GPTQQuantLinear):
        tmp_init_kwargs.setdefault("format", format)

    # Keep concrete device ordinals through per-module validation.  The shared
    # selector cache validates every target in a multi-GPU selector and lets
    # device-sensitive kernels query the capability of that exact target.
    _, err = validate_quant_linear(
        linear_cls,
        bits=validate_bits,
        group_size=tmp_group_size,
        desc_act=tmp_desc_act,
        sym=tmp_sym,
        pack_dtype=tmp_pack_dtype,
        dtype=dtype,
        in_features=in_features,
        out_features=out_features,
        device=device,
        adapter=adapter, # TODO FIX ME..need to pass Eora if loaded
    )
    if err is not None:
        raise err

    new_layer = linear_cls(
        bits=constructor_bits,
        group_size=tmp_group_size,
        desc_act=tmp_desc_act,
        sym=tmp_sym,
        in_features=in_features,
        out_features=out_features,
        pack_dtype=tmp_pack_dtype,
        bias=bias,
        dtype=dtype,
        #weight_dtype=submodule.qweight.dtype if isinstance(submodule, BaseQuantLinear) else submodule.weight.dtype,
        name=name,
        lm_head_name=lm_head_name,
        backend=backend,
        register_buffers=register_buffers,
        adapter=adapter,
        bias_dtype=bias_dtype,
        **tmp_init_kwargs,
    )
    new_layer.projection_bias = projection_bias
    new_layer.device = ori_layer_device
    if format == FORMAT.VPTQ:
        # Conv1D stores [in, out] in a dense checkpoint. Keep that layout
        # available to the writer after replacing the source projection.
        new_layer.dense_weight_transposed = is_conv1d(submodule) or getattr(
            submodule, "dense_weight_transposed", False
        )
    if isinstance(new_layer, TorchQuantEmbeddings):
        # An embedding returns hidden states, so it must emit the dtype the
        # model computes in, not the checkpoint dtype its scales keep (#5116).
        embedding_dtype = dtype
        if embedding_dtype is None:
            source_weight = getattr(submodule, "weight", None)
            if isinstance(source_weight, torch.Tensor) and source_weight.is_floating_point():
                embedding_dtype = source_weight.dtype
        if embedding_dtype is not None:
            new_layer.set_embedding_output_dtype(embedding_dtype)
    new_layer = new_layer.to(ori_layer_device)
    if install:
        install_quant_module(module, name, new_layer)
    return new_layer

def create_quant_layer(
        linear_candidates: List[Type[BaseQuantLinear]],
        bits,
        desc_act: bool,
        dynamic,
        group_size: int,
        quant_result: Dict[str, Dict[str, Any]],
        module,
        sym: bool,
        device: DEVICE,
        lm_head_name: str,
        pack_dtype: torch.dtype,
        backend: BACKEND,
        adapter: Optional[Adapter] = None,
        format: FORMAT = FORMAT.GPTQ,
        init_kwargs: Optional[Dict[str, Any]] = None,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,

) -> Type[BaseQuantLinear]:
    from ..nn_modules.qlinear.torch import TorchQuantEmbeddings

    if any(isinstance(module, candidate) for candidate in linear_candidates):
        return type(module)

    selected_counts = dict.fromkeys(linear_candidates, 0)
    selected_counts[TorchQuantEmbeddings] = 0
    for name, submodule in module.named_modules():
        # skip non-quantized modules
        if name not in quant_result:
            continue

        candidates = [TorchQuantEmbeddings] if isinstance(submodule, nn.Embedding) else linear_candidates
        last_error = None
        for qlinear_cls in candidates:
            try:
                create_quant_module(
                    name=name,
                    linear_cls=qlinear_cls,
                    bits=bits,
                    desc_act=desc_act,
                    dynamic=dynamic,
                    group_size=group_size,
                    module=module,
                    submodule=submodule,
                    sym=sym,
                    device=device,
                    lm_head_name=lm_head_name,
                    pack_dtype=pack_dtype,
                    format=format,
                    backend=backend,
                    adapter=adapter,
                    init_kwargs=init_kwargs,
                    dtype=dtype,
                    bias_dtype=bias_dtype,
                )
            except NotImplementedError as error:
                last_error = error
                if backend not in [BACKEND.AUTO, BACKEND.AUTO_TRAINABLE]:
                    raise
                continue

            selected_counts[qlinear_cls] = selected_counts.get(qlinear_cls, 0) + 1
            break
        else:
            if last_error is not None:
                raise last_error
            raise ValueError(f"No compatible quant linear was found for module `{name}`.")

    selected_counts = {candidate: count for candidate, count in selected_counts.items() if count}
    if not selected_counts:
        raise ValueError(f"No compatible quant linear was found for this module: {module.__class__.__name__}")

    summary = ", ".join(f"{candidate.__name__}={count}" for candidate, count in selected_counts.items())
    log.info(f"Kernel: per-module selections -> `[{summary}]`")
    non_embedding_counts = {
        candidate: count
        for candidate, count in selected_counts.items()
        if candidate is not TorchQuantEmbeddings
    }
    return max(non_embedding_counts or selected_counts, key=(non_embedding_counts or selected_counts).get)


def _retag_converted_legacy_int3_checkpoint(model: nn.Module) -> None:
    """Replace a pre-7.0 producer tag after canonicalizing INT3 qzeros.

    The HF bridge corrects the loaded words in memory, but Transformers
    serializes ``model.config.quantization_config`` unchanged. Leaving the
    ``gptqmodel:< 7.0`` tag in place would make the next load apply the
    legacy correction to already-canonical words (#6375).
    """

    from ..version import __version__

    quantization_config = getattr(getattr(model, "config", None), "quantization_config", None)
    if isinstance(quantization_config, dict):
        meta = quantization_config.get("meta")
    else:
        meta = getattr(quantization_config, "meta", None)
    if not isinstance(meta, dict):
        return

    values = meta.get(META_FIELD_QUANTIZER)
    if values is None:
        values = []
    elif not isinstance(values, list):
        values = [values]
    # Drop every gptqmodel tag: the in-memory words are now canonical, so the
    # version that wrote them is this one.
    kept = []
    for value in values:
        if isinstance(value, str):
            producer, separator, _ = value.partition(":")
            if separator and producer.strip().lower() == META_QUANTIZER_GPTQMODEL:
                continue
        kept.append(value)
    kept.append(f"{META_QUANTIZER_GPTQMODEL}:{__version__}")
    meta[META_FIELD_QUANTIZER] = kept



def _restore_hf_bridge_canonical_weights(model: nn.Module, meta) -> None:
    """Read canonical GPT-QModel keys into the external HF model's existing slots."""

    if not isinstance(meta, dict):
        return
    producers = meta.get(META_FIELD_QUANTIZER)
    if isinstance(producers, str):
        producers = (producers,)
    if not isinstance(producers, (list, tuple)) or not any(
        isinstance(item, str) and item.split(":", 1)[0].lower() == META_QUANTIZER_GPTQMODEL
        for item in producers
    ):
        return

    external_quantizer = getattr(model, "hf_quantizer", None)
    if external_quantizer is None or not external_quantizer.pre_quantized:
        return

    source = getattr(model, "name_or_path", None)
    if not source:
        return

    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    from ..weight_loader.session import CheckpointSession

    checkpoint = next(
        (
            path for name in ("model.safetensors", "model.safetensors.index.json")
            if (path := cached_file(
                source, name, local_files_only=True,
                _commit_hash=getattr(model.config, "_commit_hash", None),
                _raise_exceptions_for_missing_entries=False,
                _raise_exceptions_for_connection_errors=False,
            )) is not None
        ),
        None,
    )
    export_id = meta.get(META_FIELD_EXPORT_ID)
    if checkpoint is None:
        if export_id is not None:
            raise RuntimeError(
                "The Transformers GPTQ bridge could not identify the selected GPT-QModel export. "
                "Load this checkpoint with GPTQModel.load."
            )
        return
    session = CheckpointSession(src=checkpoint)
    shard_export_ids = {
        shard: (session.metadata(shard) or {}).get(META_FIELD_EXPORT_ID)
        for shard in set(session.weight_map.values())
    }
    if export_id is not None:
        if any(shard_id != export_id for shard_id in shard_export_ids.values()):
            raise RuntimeError(
                "The Transformers GPTQ bridge found a different GPT-QModel export than the loaded config. "
                "Load this checkpoint with GPTQModel.load."
            )
    elif any(shard_id is not None for shard_id in shard_export_ids.values()):
        raise RuntimeError(
            "The Transformers GPTQ bridge found a GPT-QModel export identifier in the checkpoint shards "
            "that is missing from the loaded config. Load this checkpoint with GPTQModel.load."
        )
    live = model.state_dict(keep_vars=True)
    replacements = {}
    for name, tensor in live.items():
        if session.has(name):
            continue
        canonical = canonicalize_checkpoint_key(name)
        if canonical != name and session.has(canonical):
            replacements[canonical] = (name, tensor)
    if not replacements:
        return

    missing_packed = sorted(
        name for name in session.weight_map
        if name.endswith(".qweight") and name not in live and name not in replacements
    )
    if missing_packed:
        raise RuntimeError(
            f"The Transformers GPTQ bridge has no live owner for packed tensors {missing_packed[:4]}. "
            "Load this checkpoint with GPTQModel.load."
        )

    refs = {}
    for canonical, (name, tensor) in replacements.items():
        ref = session.ref(canonical)
        if tensor.is_meta or tuple(tensor.shape) != ref.shape:
            raise RuntimeError(
                f"The Transformers GPTQ bridge cannot restore {canonical!r} into {name!r} "
                f"with shape {tuple(tensor.shape)} on {tensor.device}. "
                "Load this checkpoint with GPTQModel.load."
            )
        refs[canonical] = ref

    # Optimum calls the conversion hook before converting the qzeros words or
    # locking the kernel in post_init. Preserve tied and already placed slots
    # by copying into their existing storage.
    with torch.no_grad():
        for canonical, (_, tensor) in replacements.items():
            tensor.copy_(refs[canonical].load(device=tensor.device))
    log.info("Transformers GPTQ bridge restored %s canonical checkpoint tensors.", len(replacements))


# public/stable api exposed to transformer/optimum
def hf_convert_gptq_v1_to_v2_format(
    model: nn.Module,
    bits: int,
    qlinear_kernel: Type[BaseQuantLinear],
    checkpoint_format: str,
    meta: Optional[Dict[str, any]],
) -> Tuple[nn.Module, bool]:
    try:
        source_format = resolve_quant_format(checkpoint_format, METHOD.GPTQ)
    except (TypeError, ValueError):
        source_format = None
    converted = False
    if source_format in (FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P):
        _restore_hf_bridge_canonical_weights(model, meta)
        # Optimum calls this before `save_pretrained()` can run. Record the
        # on-disk layout here so the state-dict hook emits the checkpoint
        # convention instead of the kernel's runtime one.
        for module in model.modules():
            if not isinstance(module, GPTQQuantLinear):
                continue
            module._checkpoint_format_on_disk = source_format
            if checkpoint_qzeros_layout(source_format) == 2:
                # A v2 or planar gptq_p file already stores logical zero points
                # and the kernel decodes logical words, so no word conversion
                # runs. Mark the runtime layout anyway: without it the module
                # keeps the constructor's v1 placeholder,
                # `checkpoint_layout_qzeros` mistakes the live logical words
                # for v1, and the next save adds one to every zero point
                # (issue #4952). The call also initializes the persistent
                # `qzeros_format` marker, which an HF-loaded module otherwise
                # leaves as uninitialized memory.
                module.qzero_format(format=2)

        if source_format == FORMAT.GPTQ:
            # Skip v1 to v2 conversion when no loaded quant module requires v2.
            if any(
                isinstance(m, BaseQuantLinear) and (KERNEL_TRAIT.REQUIRES_FORMAT_V2 in getattr(m, "TRAITS", ()))
                for m in model.modules()
            ):
                # Carry the checkpoint producer so a pre-7.0 GPT-QModel INT3
                # checkpoint gets the same legacy qzero correction as the
                # native loader (#6375). Optimum passes the checkpoint's
                # `meta`; third-party checkpoints leave `quantizer` unset.
                cfg = QuantizeConfig(bits=bits, meta=dict(meta) if isinstance(meta, dict) else None)
                model = convert_gptq_v1_to_v2_format(model, quantization=cfg)
                converted = True
                if getattr(cfg, "_legacy_int3_qzero_producer", None) is not None and any(
                    isinstance(module, GPTQQuantLinear)
                    and getattr(module, "bits", None) == 3
                    and getattr(module, "pack_dtype", None) == torch.int32
                    for module in model.modules()
                ):
                    _retag_converted_legacy_int3_checkpoint(model)
            # A v1 checkpoint that no kernel converted still holds v1 words.
            # Initialize its marker too; a converted module was marked by the
            # conversion itself.
            for module in model.modules():
                if isinstance(module, GPTQQuantLinear) and not getattr(
                    module, "_qzeros_format_established", False
                ):
                    module.qzero_format(format=module._runtime_qzeros_format())
    return model, converted

def convert_gptq_v1_to_v2_format_module(
    module: BaseQuantLinear,
    *,
    legacy_int3_producer: Optional[str] = None,
    module_name: Optional[str] = None,
) -> nn.Module:
    assert isinstance(module, BaseQuantLinear)
    bits = module.bits
    pack_dtype = module.pack_dtype

    # ``checkpoint_format`` is a trusted label and nothing compares it with the
    # tensors it describes. A publisher that rewrote ``qzeros`` to the v2 words
    # without updating the sidecar produces a file whose label promises
    # ``zero_point - 1`` while the tensor already holds ``zero_point``.
    # Converting it adds one to every zero point, which is small enough to read
    # as ordinary quantization error. Keep the words, record the observation,
    # and let ``_warn_about_qzeros_format_labels`` report the mislabel once for
    # the whole model.
    if legacy_int3_producer is None:
        already_v2 = qzeros_bytes_already_v2_under_a_v1_label(module)
        if already_v2 is not None:
            module._qzeros_v2_word_under_v1_label = already_v2
            if module_name:
                module._qzeros_v2_label_module_name = module_name
            module.qzero_format(format=2)
            return module

    log.info.once("Format: Converting GPTQ v1 to v2")

    # GPT-QModel < 7.0 wrote INT3 v1 qzeros with swapped per-word constants
    # (#2763 fixed the writer in 7.0.0). Restore the canonical v1 words first
    # so the normal field-wise v1->v2 correction below produces the same zero
    # points as the checkpoint's writer intended. Third-party and 7.0+
    # checkpoints leave `legacy_int3_producer` unset and take the canonical
    # path unchanged.
    if bits == 3 and pack_dtype == torch.int32 and legacy_int3_producer is not None:
        log.warn.once(
            f"Format: GPT-QModel {legacy_int3_producer} wrote non-canonical INT3 v1 qzeros; "
            "applying the pre-7.0 word-offset correction on load (#6375)."
        )
        module.qzeros.data.copy_(_correct_legacy_int3_qzeros(module.qzeros.data))

    # v1 stores a per-field (zero_point - 1): a packed-word `+= 1` carries
    # across fields when a stored value is maxed (zp=0 -> stored maxq), so the
    # correction must decode, shift in logical space, and repack.
    if bits in (2, 4, 8) or (bits == 3 and pack_dtype == torch.int32):
        module.qzeros.data.copy_(
            _correct_gptq_v1_qzeros(module.qzeros.data, bits, planar=getattr(module, "planar", False))
        )
    elif bits == 3:
        # Only int32 packing words are used for GPTQ INT3 in actual checkpoints.
        # Keep the legacy constant-offset path for synthetic smaller word sizes.
        # range 0 offset
        if pack_dtype == torch.int64:
            offset = 0b0010010010010010010010010010010000100100100100100100100100100100
        elif pack_dtype == torch.int16:
            offset = 0b0010010010010010
        elif pack_dtype == torch.int8:
            offset = 0b00100100

        module.qzeros.data[:, range(0, module.qzeros.data.shape[1], 3)] += (
            offset
        )

        # range 1 offset
        if pack_dtype == torch.int64:
            offset = 0b1001001001001001001001001001001010010010010010010010010010010010
        elif pack_dtype == torch.int16:
            offset = 0b1001001001001001
        elif pack_dtype == torch.int8:
            offset = 0b10010010

        module.qzeros.data[:, range(1, module.qzeros.data.shape[1], 3)] += (
            offset
        )

        # range 2 offset
        if pack_dtype == torch.int64:
            offset = 0b0100100100100100100100100100100101001001001001001001001001001001
        elif pack_dtype == torch.int16:
            offset = 0b0100100100100100
        elif pack_dtype == torch.int8:
            offset = 0b01001001

        module.qzeros.data[:, range(2, module.qzeros.data.shape[1], 3)] += (
            offset
        )
    elif bits in (5, 6, 7):
        if pack_dtype != torch.int32:
            raise NotImplementedError(
                f"Planar {bits}-bit GPTQ only supports 32-bit packing words, got pack_dtype={pack_dtype}."
            )
        # Planar layouts spread each zero-point across bit planes, so shift the
        # decoded logical values instead of adding a packed-word constant.
        module.qzeros.data.copy_(_correct_gptq_v1_qzeros(module.qzeros.data, bits, planar=True))
    else:
        raise NotImplementedError("Only 2,3,4,5,6,7,8 bits are supported.")

    # change format id
    module.qzero_format(format=2)

# Optionally convert weight from gptq_v1 to v2 format if Kernel is compatible with v2
@torch.inference_mode()
def convert_gptq_v1_to_v2_format(model, *, quantization: QuantizeConfig):
    """Restore logical zero points using each kernel's own packed layout."""
    if not any(isinstance(m, BaseQuantLinear) and (KERNEL_TRAIT.REQUIRES_FORMAT_V2 in m.TRAITS) for m in model.modules()):
        return model

    log.info(
        f"Format: Converting `{FORMAT_FIELD_CODE}` from `{FORMAT.GPTQ}` to internal `{FORMAT.GPTQ_V2}`.")

    legacy_int3_producer = quantization.legacy_int3_qzeros_producer()
    # Remember the source producer for a later re-save: the writer rebuilds its
    # export shell from the raw checkpoint words, which still need the legacy
    # correction (#6375).
    quantization._legacy_int3_qzero_producer = legacy_int3_producer

    for name, submodule in model.named_modules():
        if isinstance(submodule, BaseQuantLinear) and (KERNEL_TRAIT.REQUIRES_FORMAT_V2 in submodule.TRAITS):
            convert_gptq_v1_to_v2_format_module(
                submodule,
                legacy_int3_producer=legacy_int3_producer,
                module_name=name,
            )

    _warn_about_qzeros_format_labels(model)

    return model


def _mark_hf_export_qzeros_v1(model: nn.Module) -> int:
    """Record a v1 checkpoint layout for an HF/Optimum export.

    The state-dict hook converts the kernel's live words to the recorded
    checkpoint layout when it serializes, so an export never needs to rewrite
    the live buffers. A ``REQUIRES_FORMAT_V2`` kernel keeps decoding v2 words
    before and after ``save_pretrained`` (issue #6193).
    """

    marked = 0
    for module in model.modules():
        if isinstance(module, GPTQQuantLinear):
            module._checkpoint_format_on_disk = FORMAT.GPTQ
            marked += 1
    return marked


def _sync_hf_quantization_config_format(model: nn.Module, target_format: FORMAT) -> None:
    """Point the model's HF quantization config at the exported layout.

    Optimum serializes ``config.json`` from ``model.config.quantization_config``
    and ``quantize_config.json`` from its own quantizer. Leaving the former on
    ``gptq_v2`` while the export writes v1 words would make the two sidecars
    disagree with each other and with the payload (issue #6193).
    """

    quantization_config = getattr(getattr(model, "config", None), "quantization_config", None)
    if quantization_config is None:
        return
    if isinstance(quantization_config, dict):
        for field in ("format", FORMAT_FIELD_CHECKPOINT):
            if field in quantization_config:
                quantization_config[field] = target_format.value
        return
    for field in ("format", FORMAT_FIELD_CHECKPOINT):
        if hasattr(quantization_config, field):
            setattr(quantization_config, field, target_format.value)


def hf_convert_gptq_v2_to_v1_format(
    model: nn.Module,
    sym: bool,
    bits: int,
    qlinear_kernel: Type[BaseQuantLinear],
    checkpoint_format: str,
    meta: Optional[Dict[str, any]],
) -> Tuple[nn.Module, bool]:
    # note: sym=False is valid for gptq_v2 for all gptqmodel and gptq(v1) for gptqmodel >= `0.9.0`
    if not (sym and checkpoint_format == "gptq_v2"):
        return model, False

    # Record the v1 export layout instead of converting the live qzeros in
    # place. The state-dict hook writes the same v1 words from a converted
    # copy, while the in-memory model keeps the v2 words its kernel decodes
    # (issue #6193).
    if _mark_hf_export_qzeros_v1(model) == 0:
        return model, False
    _sync_hf_quantization_config_format(model, FORMAT.GPTQ)
    return model, True


def convert_gptq_v2_to_v1_format_module(module: BaseQuantLinear):
    assert isinstance(module, BaseQuantLinear)

    log.info.once("Format: Converting GPTQ v2 to v1")

    bits = module.bits
    pack_dtype = module.pack_dtype
    # v1 stores a per-field (zero_point - 1): a packed-word `-= 1` borrows
    # across fields when a logical zero point is 0, so the correction must
    # decode, shift in logical space, and repack.
    if bits in (2, 4, 8) or (bits == 3 and pack_dtype == torch.int32):
        module.qzeros.data.copy_(
            _revert_gptq_v1_qzeros_correction(module.qzeros.data, bits, planar=getattr(module, "planar", False))
        )
    elif bits == 3:
        module.qzeros.data[:, range(0, module.qzeros.data.shape[1], 3)] -= (
            0b00100100100100100100100100100100
        )
        module.qzeros.data[:, range(1, module.qzeros.data.shape[1], 3)] -= (
            0b10010010010010010010010010010010
        )
        module.qzeros.data[:, range(2, module.qzeros.data.shape[1], 3)] -= (
            0b01001001001001001001001001001001
        )
    elif bits in (5, 6, 7):
        if pack_dtype != torch.int32:
            raise NotImplementedError(
                f"Planar {bits}-bit GPTQ only supports 32-bit packing words, got pack_dtype={pack_dtype}."
            )
        module.qzeros.data.copy_(
            _revert_gptq_v1_qzeros_correction(module.qzeros.data, bits, planar=True)
        )
    else:
        raise NotImplementedError("Only 2,3,4,5,6,7,8 bits are supported.")

    module.qzero_format(format=1)


@torch.inference_mode()
def convert_gptq_v2_to_v1_format(model):
    """Convert logical zero points to v1 words in place on eligible kernels."""
    for module in model.modules():
        if isinstance(module, BaseQuantLinear) and (KERNEL_TRAIT.REQUIRES_FORMAT_V2 in module.TRAITS):
            convert_gptq_v2_to_v1_format_module(module)
    return model


_RESAVE_CONVERTIBLE_GPTQ_FORMATS = (FORMAT.GPTQ, FORMAT.GPTQ_V2)
_RESAVE_LAYOUT_FIELDS = ("bits", "group_size", "sym", "desc_act", "pack_dtype")


def resolve_resave_format_conversion(quantization: QuantizeConfig) -> Optional[Tuple[FORMAT, FORMAT]]:
    """Return ``(on_disk_format, target_format)`` when a re-save converts qzeros.

    ``None`` means the checkpoint layout is unchanged.  A layout change that
    cannot be represented by the v1/v2 qzero shift is rejected here, before a
    writer emits a mislabelled checkpoint.
    """

    # Validate every layout field before the format fast path. A caller that
    # only flips `sym` or `desc_act` keeps the same format, but the packed
    # weights no longer match the new config; the old early return let that
    # write a mislabelled checkpoint (or one its own loader rejects).
    snapshot = getattr(quantization, "_checkpoint_layout_snapshot", None) or {}
    changed = [
        field
        for field in _RESAVE_LAYOUT_FIELDS
        if field in snapshot and getattr(quantization, field, None) != snapshot[field]
    ]
    if changed:
        raise ValueError(
            "Cannot change "
            + ", ".join(changed)
            + " while re-saving a loaded checkpoint: the packed weights would no longer "
            "match the config. Re-quantize from the dense source instead."
        )

    source_format = getattr(quantization, "_checkpoint_format_on_disk", None)
    if source_format is None:
        return None
    target_format = resolve_quant_format(quantization.format, quantization.method)
    if source_format == target_format:
        return None

    if (
        source_format in _RESAVE_CONVERTIBLE_GPTQ_FORMATS
        and target_format in _RESAVE_CONVERTIBLE_GPTQ_FORMATS
    ):
        return source_format, target_format
    raise ValueError(
        "Cannot re-save a loaded checkpoint with a different quantization format "
        f"(`{source_format}` -> `{target_format}`). Only GPTQ v1 <-> GPTQ v2 qzero "
        "conversion is exact; every other layout change requires re-quantization "
        "from the dense source checkpoint."
    )


def convert_loaded_qzeros_for_format_change(
    model: nn.Module,
    source_format: FORMAT,
    target_format: FORMAT,
) -> int:
    """Rewrite loaded GPTQ qzeros from ``source_format`` to ``target_format``.

    The source tensors are read raw from the checkpoint, so this is the only
    place a format change can be applied before the writer copies them.
    """

    if source_format == target_format:
        return 0
    if (
        source_format not in _RESAVE_CONVERTIBLE_GPTQ_FORMATS
        or target_format not in _RESAVE_CONVERTIBLE_GPTQ_FORMATS
    ):
        raise ValueError(
            f"Unsupported qzero format conversion: `{source_format}` -> `{target_format}`."
        )

    converted = 0
    for module in model.modules():
        if not isinstance(module, GPTQQuantLinear):
            continue
        qzeros = getattr(module, "qzeros", None)
        if qzeros is None or qzeros.numel() == 0:
            continue
        bits = getattr(module, "bits", 4)
        planar = bool(getattr(module, "planar", False))
        if target_format == FORMAT.GPTQ_V2:
            qzeros.data.copy_(_correct_gptq_v1_qzeros(qzeros.data, bits, planar=planar))
            module.qzero_format(format=2)
        else:
            qzeros.data.copy_(_revert_gptq_v1_qzeros_correction(qzeros.data, bits, planar=planar))
            module.qzero_format(format=1)
        converted += 1
    return converted


def resolve_pack_device(
    quantization: Optional[QuantizeConfig],
    device: Optional[Union[str, torch.device, DEVICE]] = None,
) -> Optional[torch.device]:
    """Resolve the accelerator a module should be packed on.

    ``QuantizeConfig.device`` is normalized to an index-less ``DEVICE`` enum by
    the loader, so on a multi-GPU host it would silently pin GPU packing to
    ``cuda:0`` even when the module was quantized on another GPU. Callers that
    know the assigned device pass it here; a non-CPU assignment overrides the
    configured family, while a CPU assignment leaves the configured family in
    place.

    The result is the target ``pack_impl="auto"`` honours. An explicit CPU
    ``QuantizeConfig.device`` resolves to ``torch.device("cpu")``, so AUTO
    selects the CPU block packer even when an accelerator is visible (#5761).
    An unspecified target (``None``) keeps AUTO's accelerator preference.
    """

    cfg_device = getattr(getattr(quantization, "placement", None), "device", None)
    if device is not None:
        assigned = device.to_torch_device() if isinstance(device, DEVICE) else torch.device(device)
        if assigned.type != "cpu":
            cfg_device = assigned

    if isinstance(cfg_device, DEVICE):
        return cfg_device.to_torch_device()
    if isinstance(cfg_device, torch.device):
        return cfg_device
    if isinstance(cfg_device, str):
        try:
            return torch.device(cfg_device)
        except (RuntimeError, ValueError):
            log.warning(f"pack_module: unable to parse target device `{cfg_device}`; defaulting to CUDA auto-select.")
            return None
    return None


@torch.inference_mode()
def pack_module(
    module,
    layer,
    *,
    name: str,
    scales,
    zeros,
    g_idx,
    extra_scales=None,
    quantization: Optional[QuantizeConfig] = None,
    device: Optional[Union[str, torch.device]] = None,
    codes: Optional[torch.Tensor] = None,
):
    """Pack a source layer into the selected kernel before publishing it in the model."""
    assert get_device(module) == CPU
    assert get_device(layer) == CPU
    assert get_device(scales) == CPU
    assert get_device(zeros) == CPU
    if g_idx is not None:
        assert get_device(g_idx) == CPU
    if codes is None and getattr(module, "gptq_signed_scales", False):
        from ..nn_modules.qlinear._signed_scales import recover_signed_codes

        codes = recover_signed_codes(layer.weight, scales, midpoint=1 << (module.bits - 1), name=name)
    if codes is not None:
        assert get_device(codes) == CPU, "pack_module: explicit codes must be on CPU"

    pack_impl = "original"
    target_device = None
    if quantization is not None:
        pack_impl = getattr(quantization, "pack_impl", "original") or "original"
        target_device = resolve_pack_device(quantization, device)

    packer_label = None

    module_cls = type(module)

    def _mark_gptq_qzero_format():
        target_format = (
            resolve_quant_format(quantization.format, quantization.method)
            if quantization is not None
            else None
        )
        if (
            quantization is not None
            and quantization.export_quant_method() == METHOD.GPTQ
            and target_format in (FORMAT.GPTQ, FORMAT.GPTQ_V2)
        ):
            with log_time_block(
                "mark_checkpoint_qzero_format",
                logger=log,
                module_name=name,
            ):
                # Packing writes logical (v2) zero points, which is also what a
                # ``REQUIRES_FORMAT_V2`` kernel decodes. Convert only for
                # serialization: leaving the live buffer in the v1 ``zero - 1``
                # layout made every in-process forward read each zero point one
                # step low (issue #4063). ``checkpoint_layout_qzeros`` and the
                # writer emit the converted copy from this marker.
                module.qzero_format(format=2)
                if (KERNEL_TRAIT.REQUIRES_FORMAT_V2 in getattr(module_cls, "TRAITS", ())):
                    module._checkpoint_format_on_disk = target_format

    # A specialized packer that already declares ``codes`` in ``PACK_ARGS``
    # (for example SINQ) owns its explicit-code path. Other kernels must opt
    # into the GPTQ-style explicit-code contract through ``pack_with_codes``.
    specialized_codes = bool(module_cls.PACK_ARGS and "codes" in module_cls.PACK_ARGS)
    pack_with_codes = (
        getattr(module, "pack_with_codes", None)
        if codes is not None and not specialized_codes
        else None
    )
    if callable(pack_with_codes):
        with log_time_block(
            "module.pack_with_codes",
            logger=log,
            module_name=name,
        ):
            pack_with_codes(
                linear=layer,
                scales=scales,
                zeros=zeros,
                g_idx=g_idx,
                codes=codes,
            )
        packer_label = "module.pack_with_codes"
        _mark_gptq_qzero_format()
    elif codes is not None and not specialized_codes:
        raise NotImplementedError(
            f"pack_module: {type(module).__name__} does not implement "
            "`pack_with_codes` for explicit codes."
        )
    elif module_cls.PACK_ARGS:
        s_extra = extra_scales.to(CPU) if extra_scales is not None else None
        tensors = {"scales": scales, "zeros": zeros, "g_idx": g_idx, "s_extra": s_extra, "codes": codes}
        pack_args = {arg: tensors[arg] for arg in module_cls.PACK_ARGS}
        awq_pack_gpu = False
        if isinstance(module, AWQuantLinear) and callable(getattr(module, "pack", None)):
            awq_pack_gpu = _normalize_pack_impl(
                pack_impl=pack_impl,
                module=module,
                linear=layer,
                target=target_device,
            ) == "gpu"
        if awq_pack_gpu:
            try:
                with log_time_block("module.pack_gpu", logger=log, module_name=name):
                    module.pack_gpu(
                        linear=layer,
                        scales=pack_args.get("scales"),
                        zeros=pack_args.get("zeros"),
                        g_idx=pack_args.get("g_idx"),
                        device=target_device,
                    )
                packer_label = "module.pack_gpu"
            except (ValueError, NotImplementedError):
                log.warning(
                    "pack_module: AWQ GPU packing rejected `%s`; falling back to module.pack.",
                    type(module).__name__,
                )
                packer_label = "module.pack"
                with log_time_block(packer_label, logger=log, module_name=name):
                    module.pack(linear=layer, **pack_args)
        else:
            packer_label = "module.pack"
            with log_time_block(packer_label, logger=log, module_name=name):
                module.pack(linear=layer, **pack_args)
    else:
        auto_selected = _requests_auto_pack_impl(pack_impl)
        effective_impl = (pack_impl or "original").strip().lower()

        if effective_impl in {"cpu", "block", "pack_block"}:
            effective_impl = "block"
        elif effective_impl in {"original", "pack_original"}:
            effective_impl = "original"
        elif auto_selected:
            # AUTO must see the resolved target: an explicit CPU target packs
            # on the CPU block packer instead of a GPU branch that rejects it
            # and falls through to the slower original packer (#5761).
            effective_impl = _auto_pack_impl(
                module=module, linear=layer, target=target_device
            )
        elif effective_impl == "gpu":
            if not _is_accelerator_pack_family(_pack_target_family(target_device)):
                # An explicit CPU/XPU/NPU/MPS/XLA target cannot run the GPU
                # packer. Use the CPU block packer when the kernel has one so
                # the explicit target still packs on CPU.
                fallback = "block" if hasattr(module, "pack_block") else "original"
                log.warning(
                    "pack_module: GPU packing requested but the target device `%s` is not a "
                    "CUDA/ROCm accelerator; falling back to %s pack.",
                    target_device,
                    fallback,
                )
                effective_impl = fallback
            elif not HAS_CUDA:
                log.warning("pack_module: GPU packing requested but CUDA is unavailable; falling back to original pack.")
                effective_impl = "original"
            elif not hasattr(module, "pack_gpu"):
                log.warning("pack_module: GPU packing requested but module lacks pack_gpu; falling back to original pack.")
                effective_impl = "original"
        elif effective_impl != "original":
            log.warning(
                "pack_module: Unknown pack_impl `%s`; defaulting to original pack.",
                pack_impl,
            )
            effective_impl = "original"

        # The label names the packer that actually finished, not the one AUTO
        # selected before its fallback chain ran.
        if effective_impl == "gpu":
            try:
                with log_time_block(
                    "module.pack_gpu",
                    logger=log,
                    module_name=name,
                ):
                    module.pack_gpu(
                        linear=layer,
                        scales=scales,
                        zeros=zeros,
                        g_idx=g_idx,
                        device=target_device,
                    )
                packer_label = "module.pack_gpu"
            except (ValueError, NotImplementedError):
                if auto_selected and hasattr(module, "pack_block"):
                    # AUTO chose the GPU packer from device availability, but
                    # this layer's geometry/word width is unsupported there.
                    # The bounded CPU block packer is the next-fastest
                    # implementation; the original packer stays the last resort.
                    log.warning(
                        "pack_module: GPU packing rejected `%s` under AUTO; trying the CPU block packer.",
                        type(module).__name__,
                    )
                    try:
                        with log_time_block(
                            "module.pack_block",
                            logger=log,
                            module_name=name,
                        ):
                            module.pack_block(
                                linear=layer,
                                scales=scales,
                                zeros=zeros,
                                g_idx=g_idx,
                            )
                        packer_label = "module.pack_block"
                    except (ValueError, NotImplementedError):
                        with log_time_block(
                            "module.pack_original",
                            logger=log,
                            module_name=name,
                        ):
                            module.pack_original(
                                linear=layer, scales=scales, zeros=zeros, g_idx=g_idx
                            )
                        packer_label = "module.pack_original"
                else:
                    with log_time_block(
                        "module.pack_original",
                        logger=log,
                        module_name=name,
                    ):
                        module.pack_original(
                            linear=layer, scales=scales, zeros=zeros, g_idx=g_idx
                        )
                    packer_label = "module.pack_original"
        elif effective_impl == "block":
            try:
                with log_time_block(
                    "module.pack_block",
                    logger=log,
                    module_name=name,
                ):
                    module.pack_block(
                        linear=layer,
                        scales=scales,
                        zeros=zeros,
                        g_idx=g_idx,
                    )
                packer_label = "module.pack_block"
            except ValueError:
                with log_time_block(
                    "module.pack_original",
                    logger=log,
                    module_name=name,
                ):
                    module.pack_original(
                        linear=layer, scales=scales, zeros=zeros, g_idx=g_idx
                    )
                packer_label = "module.pack_original"
        else:
            packer_label = "module.pack_original"
            with log_time_block(
                "module.pack_original",
                logger=log,
                module_name=name,
            ):
                module.pack_original(
                    linear=layer, scales=scales, zeros=zeros, g_idx=g_idx
                )

        _mark_gptq_qzero_format()

    return packer_label


def no_placement_module_names(model: nn.Module) -> set[str]:
    """Resolve Transformers no-placement parameter patterns to leaf modules."""

    patterns = getattr(model, "_no_placement_params", ()) or ()
    patterns = tuple(pattern for pattern in patterns if isinstance(pattern, str) and pattern)
    if not patterns:
        return set()

    names = set()
    tensors = (*model.named_parameters(), *model.named_buffers())
    for tensor_name, _ in tensors:
        if any(tensor_name == pattern or tensor_name.endswith(f".{pattern}") for pattern in patterns):
            names.add(tensor_name.rsplit(".", 1)[0])
    return names


def _remove_redundant_children(entries: Dict[str, Target]) -> None:
    """Remove child entries already covered by a same-device parent."""

    for name in sorted(entries, key=lambda item: item.count(".")):
        if name not in entries:
            continue
        prefix = f"{name}." if name else ""
        for child_name in list(entries):
            if child_name != name and child_name.startswith(prefix) and entries[child_name] == entries[name]:
                entries.pop(child_name)


def _split_entries_around_module(
    model: nn.Module,
    entries: Dict[str, Target],
    ancestor_name: str,
    target_name: str,
    ancestor_device: Target,
) -> None:
    """Replace one parent mapping with non-overlapping branches around a target."""

    current_name = ancestor_name
    while current_name != target_name:
        current_module = model if not current_name else model.get_submodule(current_name)
        relative_target = target_name if not current_name else target_name[len(current_name) + 1:]
        path_child = relative_target.split(".", 1)[0]

        # Preserve direct tensors and sibling branches on the parent's device;
        # descend only through the branch containing the excluded module.
        for param_name, _ in (*current_module.named_parameters(recurse=False), *current_module.named_buffers(recurse=False)):
            full_name = f"{current_name}.{param_name}" if current_name else param_name
            entries.setdefault(full_name, ancestor_device)
        for child_name, _ in current_module.named_children():
            full_name = f"{current_name}.{child_name}" if current_name else child_name
            if child_name != path_child:
                entries.setdefault(full_name, ancestor_device)

        current_name = f"{current_name}.{path_child}" if current_name else path_child


def co_locate_shared_module_aliases(model: nn.Module, entries: Dict[str, Target]) -> Dict[str, Target]:
    """Keep shared tensor owners on their first registered owner's placement.

    This completes a generated layer-wise map; explicit user maps are not
    rewritten. No tensors move here, and device families/ordinals stay intact.
    """
    result = dict(entries)
    modules = list(model.named_modules(remove_duplicate=False))
    parents = {id(module): id(module) for _, module in modules}

    def root(identity):
        while parents[identity] != identity:
            parents[identity] = parents[parents[identity]]
            identity = parents[identity]
        return identity

    tensor_owners = {}
    for _, module in modules:
        for tensor in (*module.parameters(recurse=False), *module.buffers(recurse=False)):
            previous = tensor_owners.setdefault(id(tensor), id(module))
            parents[root(id(module))] = root(previous)

    groups = {}
    for name, module in modules:
        # Container aliases are covered by their actual tensor-owning children.
        if not any(True for _ in module.parameters(recurse=False)) and not any(True for _ in module.buffers(recurse=False)):
            continue
        groups.setdefault(root(id(module)), []).append(name)

    def placement(name):
        candidates = [key for key in result if not key or key == name or name.startswith(f'{key}.')]
        if not candidates:
            return None, None
        key = max(candidates, key=len)
        return key, result[key]

    changed = False
    for names in groups.values():
        if len(names) < 2:
            continue
        selected = next((device for name in names if (device := placement(name)[1]) is not None), None)
        if selected is None:
            continue
        for name in names:
            ancestor, previous = placement(name)
            if previous == selected:
                continue
            if ancestor is not None and ancestor != name:
                _split_entries_around_module(model, result, ancestor, name, previous)
                result.pop(ancestor, None)
            result[name] = selected
            changed = True
            log.info(f'Loader: shared owner alias `{name}` follows `{names[0]}` on {selected}.')
    if changed:
        _remove_redundant_children(result)
    return result


def apply_no_placement(model: nn.Module, entries: Dict[str, Target]) -> Dict[str, Target]:
    """Build a non-overlapping load map with excluded leaf modules on CPU."""

    result = dict(entries)
    _remove_redundant_children(result)
    for module_name in no_placement_module_names(model):
        ancestors = [
            name
            for name in result
            if name != module_name and (not name or module_name.startswith(f"{name}."))
        ]
        for ancestor_name in sorted(ancestors, key=lambda item: item.count("."), reverse=True):
            ancestor_device = result.pop(ancestor_name)
            _split_entries_around_module(
                model,
                result,
                ancestor_name,
                module_name,
                ancestor_device,
            )
        # The checkpoint preloader expands parent and child entries independently;
        # keep this map non-overlapping so the same tensor is not read on both devices.
        result[module_name] = Target.parse("cpu")
    _remove_redundant_children(result)
    return result


def _is_offload_device(target) -> bool:
    """Whether a placement target keeps its weights off an accelerator (CPU / disk)."""

    if isinstance(target, Target):
        return target.offloaded or target.execution.type == "cpu"
    if isinstance(target, str):
        return target in ("cpu", "disk")
    return getattr(target, "type", None) == "cpu"


def _module_has_parameters(module: nn.Module) -> bool:
    return any(True for _ in module.parameters())


def _entry_for_parameter(entries, parameter_name: str):
    """Return the device-map key that governs one parameter name."""

    name = parameter_name
    while True:
        if name in entries:
            return name
        if "." not in name:
            return "" if "" in entries else None
        name = name.rsplit(".", 1)[0]


def _parameter_by_name(model: nn.Module, parameter_name: str):
    module = model
    parts = parameter_name.split(".")
    for part in parts[:-1]:
        module = getattr(module, part)
    return getattr(module, parts[-1])


def _declared_tied_weights_keys(model) -> dict[str, str]:
    """Return the ``{target: source}`` pairs the model declares as tied.

    This is the same source ``tie_weights(recompute_mapping=True)`` uses, so
    every pair it may compare is a pair this loader can place.
    """

    getter = getattr(model, "get_expanded_tied_weights_keys", None)
    if callable(getter):
        try:
            keys = getter(all_submodels=True)
        except TypeError:  # pragma: no cover - older signature
            keys = getter()
        if isinstance(keys, dict):
            return dict(keys)
    declared = getattr(model, "all_tied_weights_keys", None)
    if not isinstance(declared, dict):
        declared = getattr(model, "_tied_weights_keys", None)
    return dict(declared) if isinstance(declared, dict) else {}


def _keep_tied_groups_on_one_device(mapping, tied_params) -> None:
    """Give every really-tied parameter group a single placement (``mapping`` is mutated).

    ``retie_parameters`` rebinds a whole tied group to one tensor, so a placement
    that splits the group across devices puts that shared tensor on whichever
    member comes first and leaves the other member's hook moving inputs to a
    device that no longer holds the weight (#4866). Tied groups therefore follow
    the accelerator of their GPU member.
    """

    for group in tied_params:
        entries = {
            entry
            for name in group
            if (entry := _entry_for_parameter(mapping, name)) is not None
        }
        # The root entry describes the whole model; never collapse it onto a member.
        entries.discard("")
        if len(entries) < 2:
            continue
        target = next(
            (
                mapping[entry]
                for entry in sorted(entries)
                if not _is_offload_device(mapping[entry])
            ),
            None,
        )
        if target is None:
            continue
        for entry in entries:
            mapping[entry] = target


def _single_resident_device(model: nn.Module, device: torch.device) -> Optional[torch.device]:
    """Return ``device`` when every tensor of ``model`` is already resident there.

    ``add_hook_to_module`` rebinds ``module.forward`` to ``partial(new_forward, module)``
    and keeps the previous bound method on ``module._old_forward``.  Both point back
    at the module, so a hooked model is a reference cycle: a GPU model keeps its VRAM
    allocated after the last user reference is dropped, until a full ``gc.collect()``
    (#4847).  A placement whose entries all name one resident device needs no hooks,
    so skip them whenever nothing is left to materialise or offload.
    """

    if device.type in ("cpu", "mps"):
        return None
    for parameter in model.parameters():
        if parameter.device.type != device.type:
            return None
        if device.index is not None and parameter.device.index != device.index:
            return None
    # A meta buffer still has to be materialised; a CPU buffer does not block
    # the shortcut, because the caller places the buffers no checkpoint entry
    # covers (``_place_non_persistent_buffers``).
    if any(buffer.device.type == "meta" for buffer in model.buffers()):
        return None
    return device


def _place_non_persistent_buffers(
    model: nn.Module, device: Optional[torch.device], *, excluded_paths=(), explicit_targets=None,
) -> int:
    """Move shell-created buffers that no checkpoint entry can place.

    A non-persistent buffer (rotary ``inv_freq``/``cos_cached``, a Paro
    ``had_K``, ...) is built by the module shell and never appears in the
    checkpoint, so ``load_weights`` cannot move it to the mapped
    device.  ``AlignDevicesHook.init_hook`` normally does, because it walks
    every module tensor; the single-device shortcut skips the hooks, so it has
    to place them itself (#5232).  Without this a remote-code family that
    indexes its cached rotary tables directly crashes on the first forward
    while the rest of its layer is on the accelerator.

    A shared buffer is copied once per target device.
    Explicitly placed subtrees and tensor paths can be excluded from a
    root-rule placement. ``explicit_targets`` maps tensor paths that own a
    concrete placement entry (for example a top-level non-persistent buffer
    named by ``accel:auto``) to their execution device, so they are placed even
    though no module hook covers them.
    """

    excluded = set(excluded_paths)
    explicit = explicit_targets or {}

    def excluded_from_root(path):
        while path:
            if path in excluded:
                return True
            path = path.rpartition(".")[0]
        return False

    moved: Dict[Tuple[int, torch.device], torch.Tensor] = {}
    placed = 0
    for module_path, module in model.named_modules():
        for name in getattr(module, "_non_persistent_buffers_set", ()):
            path = f"{module_path}.{name}" if module_path else name
            if path in explicit:
                target_device = explicit[path]
            elif device is None or (excluded and excluded_from_root(path)):
                continue
            else:
                target_device = device
            buffer = module._buffers.get(name)
            if not isinstance(buffer, torch.Tensor) or buffer.device == target_device:
                continue
            cache_key = (id(buffer), target_device)
            replacement = moved.get(cache_key)
            if replacement is None:
                replacement = buffer.to(target_device)
                moved[cache_key] = replacement
            module._buffers[name] = replacement
            placed += 1
    return placed


def has_cpu_offload_hooks(model: nn.Module) -> bool:
    """Whether ``model`` carries a dispatch hook that moves tensors per forward.

    ``simple_dispatch_model`` attaches ``CpuOffload`` to every ``cpu`` map entry;
    transformers' own dispatch attaches ``AlignDevicesHook(offload=True)``. Both
    call ``Module._apply`` on every forward, so they materialize parameters and
    buffers each time. Inside ``torch.inference_mode`` those materialized
    tensors are inference tensors without a version counter (#4572); dynamo
    reads version counters when it traces the forward installed by
    ``optimize()``, so the first compiled ``generate()`` failed (#5099).

    A hook may be wrapped in ``SequentialHook``; only a hook that actually
    offloads counts, because a resident ``AlignDevicesHook`` does not move the
    tensors back and forth.
    """

    if not isinstance(model, nn.Module):
        return False

    for module in model.modules():
        pending = [getattr(module, "_hf_hook", None)]
        while pending:
            hook = pending.pop()
            if hook is None:
                continue
            if isinstance(hook, _hook_types(SequentialHook)):
                pending.extend(hook.hooks)
            elif isinstance(hook, _hook_types(CpuOffload)):
                return True
            elif isinstance(hook, _hook_types(AlignDevicesHook)) and hook.offload:
                return True
    return False


def _owns_direct_tensors(module: nn.Module) -> bool:
    """Whether ``module`` registers a parameter or buffer itself (not via a child)."""

    return any(True for _ in module.parameters(recurse=False)) or any(True for _ in module.buffers(recurse=False))


def placement_entries(model: nn.Module, placement: "Placement") -> Dict[str, "Target"]:
    """Concrete ``path -> Target`` rules of a placement bound to ``model``.

    A rule on a pure container (``nn.ModuleList`` / ``nn.ModuleDict``, whose
    ``forward`` is never called) is expanded to one entry per child: an
    execution hook on the container itself would never run. A list that owns
    tensors itself is not a pure container and keeps its rule: torch's
    ``ParametrizationList`` (``weight_norm``) holds ``original0``/``original1``
    directly, and expanding it would leave them uncovered (#6510).
    """

    if not placement.is_bound:
        placement = placement.bind(model)
    entries = dict(placement.concrete_rules(model))
    modules = dict(model.named_modules())
    changed = True
    while changed:
        changed = False
        for name, target in list(entries.items()):
            module = modules.get(name)
            if name and isinstance(module, (nn.ModuleList, nn.ModuleDict)) and not _owns_direct_tensors(module):
                del entries[name]
                for child_name, _child in module.named_children():
                    entries.setdefault(f"{name}.{child_name}", target)
                changed = True
    return entries


def _split_cpu_offload_entries(model: nn.Module, entries: Dict[str, "Target"]) -> List[Tuple[str, "Target"]]:
    """Split a ``cpu>`` entry that spans decoder blocks into its placement units.

    ``CpuOffload`` moves its whole module to the execution device and keeps it
    there until the *next* module of the chain runs. A whole-model
    ``cpu>accel:0`` is a one-entry chain, so after the first forward the full
    model stayed on the accelerator, contradicting "weights stay on CPU"
    (#6592). Each block (and each non-block unit) of such an entry becomes its
    own chain member, so at most one unit is resident at a time. Returns the
    ``(parent name, target)`` pairs that were split; the parent keeps only a
    device boundary hook. An entry that owns tensors directly is left whole.
    """

    from ..weight_loader.planner import placement_units

    candidates = [
        (name, target)
        for name, target in entries.items()
        if target.offloaded and not target.on_disk
    ]
    if not candidates:
        return []
    modules = dict(model.named_modules())
    units = placement_units(model)
    split = []
    for name, target in candidates:
        module = modules.get(name)
        if module is None or _owns_direct_tensors(module):
            continue
        prefix = f"{name}." if name else ""
        inside = [(unit, is_block) for unit, is_block in units if unit.startswith(prefix) and unit != name]
        if not any(is_block for _unit, is_block in inside):
            continue
        del entries[name]
        for unit, _is_block in inside:
            # A more specific rule already present keeps its own target.
            if not any(unit == other or unit.startswith(f"{other}.") for other in entries if other.startswith(prefix)):
                entries[unit] = target
        split.append((name, target))
    return split


def _store_resident_disk_buffers(disk_entries, module_names, offload_dir: str) -> None:
    """Write persistent buffers a ``disk>`` placement must serve from disk.

    Packed quantized weights are buffers, so the parameter-only offload the
    checkpoint loader used to perform left them resident. A module can also
    register a persistent buffer that is not in the checkpoint (for example
    ``qzeros_format``); the hook materializes every persistent buffer from the
    store, so those construction-time buffers need an entry too.
    """

    import json

    from ..weight_loader import offload_weight, save_offload_index

    index_path = os.path.join(offload_dir, "index.json")
    stored = set()
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as handle:
            stored = set(json.load(handle))

    pending = {}
    for name, _target in disk_entries:
        module = module_names.get(name)
        if module is None:
            continue
        for sub_name, submodule in module.named_modules():
            prefix = f"{name}.{sub_name}" if name and sub_name else (name or sub_name)
            for buffer_name, buffer in submodule.named_buffers(recurse=False):
                if buffer is None or buffer.is_meta:
                    continue
                if buffer_name in submodule._non_persistent_buffers_set:
                    continue
                full = f"{prefix}.{buffer_name}" if prefix else buffer_name
                if full in stored or full in pending:
                    continue
                pending[full] = buffer
    if not pending:
        return

    os.makedirs(offload_dir, exist_ok=True)
    index = {}
    for full, buffer in pending.items():
        offload_weight(buffer, full, offload_dir, index=index)
    save_offload_index(index, offload_dir)


def _supports_disk_buffer_offload(module) -> bool:
    """Whether every packed kernel under ``module`` can reload from the store.

    A kernel that rewrites its packed tensors in ``post_init`` (for example the
    CPU ATen/AVX512 kernels) cannot have them replaced by an older on-disk
    snapshot, so its buffers must stay resident. Kernels that declare
    ``KERNEL_FEATURE.CPU_OFFLOAD`` materialize, run ``post_init`` and return to meta
    without changing the stored words.
    """

    from ..nn_modules.qlinear import BaseQuantLinear

    packed = [sub for sub in module.modules() if isinstance(sub, BaseQuantLinear)]
    return all((KERNEL_FEATURE.CPU_OFFLOAD in getattr(type(sub), "SUPPORTS", ())) for sub in packed)


def simple_dispatch_model(model, placement, *, offload_dir: Optional[str] = None):
    """Attach the execution hooks a concrete :class:`Placement` asks for.

    * one resident target for the whole model: move (CPU/MPS) or keep the
      tensors where the loader put them -- no hooks (#4847, #5713);
    * ``cpu>dev`` entries: a ``CpuOffload`` chain executing on ``dev``;
    * ``disk>dev`` entries: per-module offload hooks reading ``offload_dir``;
    * resident entries: an ``AlignDevicesHook`` on their device;
    * no-placement modules (their own CPU lookup) stay resident without hooks;
    * a parameterless structural module never carries an offload hook (#4866).
    """

    from ..weight_loader import OffloadedWeightsLoader, attach_align_device_hook

    entries = placement_entries(model, placement)

    def publish():
        return {name: str(target.storage) for name, target in entries.items()}

    if entries and all(not target.offloaded for target in entries.values()):
        devices = {target.execution for target in entries.values()}
        if len(devices) == 1:
            device = next(iter(devices))
            if device.type in ("cpu", "mps") or set(entries) == {""}:
                model = model.to(device)
                model.hf_device_map = publish()
                return model
            resident = _single_resident_device(model, device)
            if resident is not None:
                # The hooks would have placed every module tensor, buffers included.
                # Skipping them must not leave a shell-created rotary cache on the CPU.
                _place_non_persistent_buffers(model, resident)
                model.hf_device_map = publish()
                return model

    split_cpu_offload = _split_cpu_offload_entries(model, entries)

    tied_params = find_tied_parameters(model)
    # A tied group must not be split across devices: `retie_parameters` below
    # collapses it onto one member's tensor, and the other member's hook would
    # then move its inputs to a device that no longer holds the weight (#4866).
    _keep_tied_groups_on_one_device(entries, tied_params)
    tied_params_map = {}
    for group in tied_params:
        for name in group:
            parameter = _parameter_by_name(model, name)
            if parameter.device.type != "meta":
                tied_params_map[parameter.data_ptr()] = {}

    # These modules perform their own CPU lookup and must remain resident;
    # an offload hook would move their full weights back to the accelerator.
    resident_cpu_modules = no_placement_module_names(model)
    module_names = dict(model.named_modules())

    root_target = entries.get("")
    root_device = root_target.execution if root_target is not None and not root_target.offloaded else None
    # Tensor rules and the root rule have no execution hook under mixed placement.
    explicit_targets = {
        name: target.execution
        for name, target in entries.items()
        if name not in module_names and not target.offloaded
    }
    if root_device is not None or explicit_targets:
        _place_non_persistent_buffers(
            model, root_device,
            excluded_paths=(entries.keys() - {""}) | resident_cpu_modules,
            explicit_targets=explicit_targets,
        )

    disk_entries = [(name, target) for name, target in entries.items() if target.on_disk]
    if disk_entries:
        if offload_dir is None:
            raise PlacementError("A `disk>` placement needs the `offload_dir` the checkpoint was offloaded to.")
        buffer_offload = {
            name: module_names.get(name) is not None
            and _supports_disk_buffer_offload(module_names.get(name))
            for name, _target in disk_entries
        }
        _store_resident_disk_buffers(
            [(name, target) for name, target in disk_entries if buffer_offload[name]],
            module_names,
            offload_dir,
        )
        weights_map = None
        if any(buffer_offload.values()) or os.path.isfile(
            os.path.join(offload_dir, "index.json")
        ):
            weights_map = OffloadedWeightsLoader(
                save_folder=offload_dir, tied_groups=tied_params
            )
        for name, target in disk_entries:
            module = module_names.get(name)
            if module is not None:
                attach_align_device_hook(
                    module, execution_device=target.execution, offload=True,
                    weights_map=weights_map, offload_buffers=buffer_offload[name],
                    module_name=name, io_same_device=True,
                )

    # `CpuOffload` drives whole modules; a parameterless structural module
    # (rotary embeddings) stays on the accelerator instead (#4866).
    cpu_offload_group = [
        (name, target)
        for name, target in entries.items()
        if target.offloaded
        and not target.on_disk
        and name not in resident_cpu_modules
        and name in module_names
        and _module_has_parameters(module_names[name])
    ]
    prev_hook = None
    for name, target in cpu_offload_group:
        module = get_module_by_name_suffix(model, name)
        # Return outputs to the caller's device like the resident entries below:
        # modules under the root rule carry no hook to pull them back (#6558).
        _, prev_hook = cpu_offload_with_hook(
            module, execution_device=target.execution, prev_module_hook=prev_hook, io_same_device=True,
        )
    # The first CPU-offloaded module offloads the last one before it runs.
    if len(cpu_offload_group) > 1:
        get_module_by_name_suffix(model, cpu_offload_group[0][0])._hf_hook.prev_module_hook = prev_hook

    # A tensor placement moves the weight but cannot align forward inputs.
    # Give a fully resident linear its own execution hook when its weight
    # rule differs from the enclosing module. Keep the published tensor map.
    execution_entries = entries.copy()
    for path, target in entries.items():
        if target.offloaded or not path.endswith(".weight"):
            continue
        owner = path.removesuffix(".weight")
        module = module_names.get(owner)
        if type(module) is not nn.Linear or owner in resident_cpu_modules:
            continue
        parent = entries.get(_entry_for_parameter(entries, owner))
        if parent is not None and (parent.offloaded or parent == target):
            continue
        if module.bias is not None and entries.get(_entry_for_parameter(entries, f"{owner}.bias")) != target:
            continue
        execution_entries[owner] = target

    for name, target in execution_entries.items():
        if name == "" or target.on_disk:
            continue
        module = module_names.get(name)
        if module is None:
            # Fine-grained placements can name tensors directly.
            continue
        if target.offloaded and (_module_has_parameters(module) or name in resident_cpu_modules):
            continue
        # Resident entries run on their device; a parameterless structural
        # module under an offload target runs where its layer executes.
        device = target.execution
        if device.type == "cpu" and name in resident_cpu_modules:
            continue
        has_other_device_child = any(
            child_name.startswith(f"{name}.") and child_target != target
            for child_name, child_target in entries.items()
        )
        # A mixed-device child means the parent hook may move inputs, but not descendants.
        add_hook_to_module(
            module,
            AlignDevicesHook(
                device,
                io_same_device=True,
                place_submodules=not has_other_device_child,
                tied_params_map=tied_params_map or None,
            ),
        )
    from ..weight_loader.hooks import CpuOffloadChainTail

    for name, target in split_cpu_offload:
        # The split parent owns no tensors; it only keeps activations on the
        # execution device between its units, returns the output to the
        # caller's device as the whole-module `CpuOffload` did, and sends the
        # chain's last unit back to CPU so nothing stays resident (#6592).
        module = module_names[name]
        add_hook_to_module(
            module,
            AlignDevicesHook(target.execution, io_same_device=True, place_submodules=False),
            append=True,
        )
        if prev_hook is not None:
            add_hook_to_module(module, CpuOffloadChainTail(prev_hook), append=True)
    retie_parameters(model, tied_params)
    model.hf_device_map = publish()
    return model


# public/stable api exposed to transformer/optimum
def _attach_checkpoint_serialization_save_guard(model) -> None:
    """Run this model instance's ``save_pretrained`` as a checkpoint write.

    The HF bridge loads GPT-QModel checkpoints through Transformers, whose
    ``PreTrainedModel.save_pretrained`` collects ``state_dict()`` itself.
    Marlin and ExLlamaV2 replace their packed tensors with a private runtime
    layout that has no inverse, so that writer would publish words no loader
    can read. The kernels refuse from ``_save_to_state_dict`` only inside
    ``checkpoint_serialization()`` (PEFT's read-only ``state_dict()`` must keep
    working), so the bridge marks this instance's writer instead of patching
    ``PreTrainedModel``.

    The same scope drops the ``qzeros_format`` runtime marker (#4155), so a
    checkpoint-layout kernel writes an ordinary GPTQ payload.
    """

    from functools import wraps

    original = getattr(model, "save_pretrained", None)
    if not callable(original):
        return
    if getattr(original, "_gptqmodel_checkpoint_serialization_guard", False):
        return

    from .checkpoint_state import checkpoint_serialization

    @wraps(original)
    def save_pretrained_with_checkpoint_serialization(*args, **kwargs):
        with checkpoint_serialization():
            return original(*args, **kwargs)

    save_pretrained_with_checkpoint_serialization._gptqmodel_checkpoint_serialization_guard = True
    model.save_pretrained = save_pretrained_with_checkpoint_serialization


def _repair_bridge_missing_g_idx(model, use_act_order: bool) -> None:
    """Derive ``g_idx`` for bridge-loaded GPTQ layers whose checkpoint omitted it.

    Transformers builds a quantized model on ``meta`` and materializes every
    buffer the checkpoint does not contain with ``torch.empty_like``
    (``PreTrainedModel._move_missing_keys_from_meta_to_device``). That storage
    is uninitialized: all zeros on CUDA and random ``int32`` on CPU. A
    ``desc_act=False`` checkpoint may legitimately omit ``g_idx`` (AutoRound's
    ``auto_gptq`` export does), and ``GPTQModel.load`` keeps the packed layer's
    canonical ``arange(in_features) // group_size`` placeholder for it. The
    bridge must install the same mapping before any kernel reads the buffer.

    A real index is left untouched. A third-party writer may store a block
    permutation while declaring ``desc_act=False``, and Marlin treats that
    index as authoritative, so only a value that is not a valid group
    assignment is treated as uninitialized storage. ``desc_act=True`` cannot
    rebuild its index, so an invalid one fails the load instead of decoding
    garbage.
    """

    repaired = []
    for name, module in model.named_modules():
        if not isinstance(module, GPTQQuantLinear):
            continue
        g_idx = getattr(module, "g_idx", None)
        if not isinstance(g_idx, torch.Tensor):
            continue
        is_parameter = "g_idx" in getattr(module, "_parameters", {})
        # A kernel that already consumed the index leaves an empty placeholder;
        # a disk-offloaded layer only holds a meta placeholder until
        # `_post_init_offloaded` materializes it. Neither is a missing
        # checkpoint buffer this repair owns.
        if g_idx.is_meta or g_idx.numel() != module.in_features:
            continue
        group_size = getattr(module, "group_size", -1)
        if has_group_layout(g_idx, module.in_features, group_size):
            continue

        if use_act_order or getattr(module, "desc_act", False):
            group = int(group_size) if group_size and int(group_size) > 0 else module.in_features
            num_groups = (module.in_features + group - 1) // group
            raise ValueError(
                f"`{name}` is a GPTQ layer with `desc_act=True`, but its checkpoint "
                "supplied no usable `g_idx` (the loaded buffer is not a permutation "
                f"of {num_groups} group(s) over {module.in_features} input rows). "
                "Activation-order GPTQ cannot be reconstructed "
                "without the checkpoint's group index. Reload a checkpoint that "
                "contains `g_idx`, or convert it to `desc_act=False` if the "
                "quantization really is plain contiguous."
            )

        replacement = canonical_g_idx(
            module.in_features,
            group_size,
            device=g_idx.device,
            dtype=g_idx.dtype,
        )
        if is_parameter:
            replacement = torch.nn.Parameter(replacement, requires_grad=g_idx.requires_grad)
        setattr(module, "g_idx", replacement)
        repaired.append(name)

    if repaired:
        preview = ", ".join(repaired[:3])
        if len(repaired) > 3:
            preview += f", ... ({len(repaired) - 3} more)"
        log.warn.once(
            "HF bridge: checkpoint omitted `g_idx` for "
            f"{len(repaired)} `desc_act=False` GPTQ layer(s) ({preview}); "
            "derived the canonical `arange(in_features) // group_size` mapping."
        )


def _materialize_hf_sym_qzeros(model) -> None:
    """Regenerate deferred symmetric GPTQ ``qzeros`` after the HF load.

    ``_hf_legacy_qzeros_quant_linear`` omits a symmetric checkpoint's
    ``qzeros`` from the expected state dict, so Transformers' core loader does
    not compare its legacy floor width with the current buffer. The zero point
    is constant, so the buffer is rebuilt in the runtime layout here before
    ``gptqmodel_post_init`` reads it.
    """

    for module in model.modules():
        if not getattr(module, "_HF_DEFER_SYM_QZEROS", False):
            continue
        if not isinstance(module, GPTQQuantLinear):
            module._HF_DEFER_SYM_QZEROS = False
            continue
        qweight = getattr(module, "qweight", None)
        qzeros = getattr(module, "qzeros", None)
        if not isinstance(qweight, torch.Tensor) or not isinstance(qzeros, torch.Tensor):
            raise RuntimeError(
                f"{type(module).__name__}: cannot materialize deferred symmetric GPTQ "
                "qzeros without qweight/qzeros buffers."
            )
        # Some kernels keep their own zero-point representation instead of a
        # GPTQ ``qzeros`` buffer: Marlin carries a symmetric checkpoint's zero
        # point in the scalar type and stores an empty placeholder parameter,
        # so it never reads the words. Rebuilding the buffer there would replace
        # kernel state with a layout it does not use, and ``register_buffer``
        # raises because the name is already owned by the parameter. The
        # deferral only hides the legacy width from the core loader, so a kernel
        # that does not own the buffer has nothing left to repair.
        if "qzeros" not in getattr(module, "_buffers", {}):
            # A class swap leaves the source kernel's ``qzeros`` parameter on
            # the replacement, which *does* read the words. Rebuild that
            # placeholder instead of discarding it, or the portable kernel
            # decodes an empty/undefined zero point.
            from ..nn_modules.qlinear.marlin import MarlinLinear
            from ..nn_modules.qlinear.marlin_awq import AwqMarlinLinear

            if not isinstance(module, (MarlinLinear, AwqMarlinLinear)):
                if qweight.device.type == "meta":
                    # The only remedy is a resident placement: where a layer
                    # lives comes from the GPT-QModel ``Placement`` (a
                    # ``cpu>`` / ``disk>`` target offloads it through the
                    # weight_loader hooks), not from any load-time staging
                    # option.
                    raise RuntimeError(
                        f"{type(module).__name__}: a legacy floor-width symmetric GPTQ "
                        "checkpoint cannot be materialized on a CPU/disk-offloaded layer. "
                        "Load it on a resident device map: this layer must not be offloaded."
                    )
                runtime_format = module._load_target_qzeros_format()
                word = qzeros_symmetric_word(
                    module.bits,
                    module.pack_dtype_bits,
                    stored=runtime_format == 1,
                )
                signed_word = qzeros_word_for_dtype(word, qweight.dtype)
                # ``_reselect_offloaded_marlin_kernels`` swaps the class in
                # place, so the replacement still owns Marlin's tile-layout
                # ``qzeros`` Parameter. Drop it and rebuild the words in the
                # packed width this kernel actually decodes; Marlin's tile
                # shape is not the portable packed shape (#6383).
                module._parameters.pop("qzeros", None)
                group_size = getattr(module, "group_size", -1)
                rebuilt = torch.full(
                    qzeros_standard_shape(
                        module.in_features,
                        module.out_features,
                        group_size
                        if isinstance(group_size, int) and group_size > 0
                        else module.in_features,
                        module.bits,
                        module.pack_dtype_bits,
                    ),
                    signed_word,
                    dtype=qweight.dtype,
                    device=qweight.device,
                )
                module.register_buffer("qzeros", rebuilt)
                module.qzero_format(format=runtime_format)
                module._HF_DEFER_SYM_QZEROS = False
                continue
            # A symmetric Marlin layer never reads the words, but the deferral
            # still left the constructor's meta placeholder behind. A meta
            # payload makes the post-init pass treat a resident layer as
            # offloaded, so replace it with the empty parameter the kernel's
            # own runtime state would install.
            if qweight.device.type == "meta":
                # The legacy width is only repairable while the layer is
                # resident: an offloaded layer's buffers live in the offload
                # hook's weights map, and this kernel owns its zero point in a parameter that
                # is never rewritten. Say so instead of letting the kernel fail
                # later with a device error.
                raise RuntimeError(
                    f"{type(module).__name__}: a legacy floor-width symmetric GPTQ "
                    "checkpoint cannot be materialized on a CPU/disk-offloaded layer. "
                    "Load it on a resident device map: this layer must not be offloaded."
                )
            if (
                isinstance(qzeros, torch.Tensor)
                and qzeros.device.type == "meta"
                and qweight.device.type != "meta"
            ):
                module.qzeros = torch.nn.Parameter(
                    torch.empty(0, dtype=torch.int32, device=qweight.device),
                    requires_grad=False,
                )
            module._HF_DEFER_SYM_QZEROS = False
            continue
        if qweight.device.type == "meta":
            raise RuntimeError(
                f"{type(module).__name__}: cannot materialize deferred symmetric GPTQ "
                "qzeros on a meta/offloaded layer. Load it on a resident device map: "
                "this layer must not be offloaded."
            )
        # A ``REQUIRES_FORMAT_V2`` kernel decodes logical zero points even
        # while its constructor placeholder still says v1, and the planar
        # ``gptq_p`` layout is always logical. Regenerate the words in the
        # layout this kernel will actually read.
        runtime_format = module._load_target_qzeros_format()
        if module.bits == 3:
            # INT3 packs 32 lanes into three words (10-1-10-1-10), so there is
            # no single constant word to fill. Pack the constant symmetric
            # zero point with the same layout the kernel decodes.
            zero = 1 << (module.bits - 1)
            if runtime_format == 1:
                zero -= 1
            zeros = torch.full(
                (qzeros.shape[0], module.out_features),
                zero,
                dtype=torch.int32,
                device=qweight.device,
            )
            materialized = pack_cols(
                zeros,
                module.bits,
                pack_dtype=qweight.dtype,
                planar=bool(getattr(module, "planar", False)),
            )
            if tuple(materialized.shape) != tuple(qzeros.shape):
                raise ValueError(
                    f"{type(module).__name__}: cannot materialize 3-bit symmetric "
                    f"qzeros of shape {tuple(qzeros.shape)} for out_features="
                    f"{module.out_features}."
                )
        else:
            word = qzeros_symmetric_word(
                module.bits,
                module.pack_dtype_bits,
                stored=runtime_format == 1,
            )
            signed_word = qzeros_word_for_dtype(word, qweight.dtype)
            materialized = torch.full(
                tuple(qzeros.shape),
                signed_word,
                dtype=qweight.dtype,
                device=qweight.device,
            )
        module.register_buffer("qzeros", materialized)
        module.qzero_format(format=runtime_format)
        module._HF_DEFER_SYM_QZEROS = False


def hf_gptqmodel_post_init(model, use_act_order: bool, quantization: QuantizeConfig = None,
                        max_input_length: Optional[int] = None):
    # Kernel selection runs before placement is applied, so AUTO can still
    # hold a Marlin layer that GPT-QModel's placement offloads (a `cpu>` /
    # `disk>` target executed by weight_loader hooks) or leaves resident on
    # CPU. Reinterpret those layers before the shared post-init loop
    # initializes them.
    _reselect_offloaded_marlin_kernels(model)
    # Rebuild the canonical `g_idx` after any class swap above, so the repair
    # reads the `desc_act` the final module was actually built with.
    _repair_bridge_missing_g_idx(model, use_act_order)
    _materialize_hf_sym_qzeros(model)
    model = gptqmodel_post_init(model, quantization=quantization, max_input_length=max_input_length)
    # Transformers' quantizers call this bridge after the packed weights are
    # loaded. Attach the guard here so only bridge-loaded instances are marked:
    # GPT-QModel's own loader keeps ``model.save_pretrained`` untouched for
    # ``torch.save(model)`` and its writer owns the export path.
    _attach_checkpoint_serialization_save_guard(model)
    return model


def _cpu_offload_writable_storage(weights_map):
    """Return ``(storage, prefix, disk_index)`` for a CPU-offloaded weights map.

    The offload hook keeps offloaded tensors in a plain dict, in an
    ``OffloadedWeightsLoader`` (in-memory ``state_dict`` plus an optional
    disk-backed ``index``), or in a ``PrefixedDataset`` wrapping either. Only an
    in-memory entry can be rewritten, so the loader's ``state_dict`` is the
    writable storage and its ``index`` names the entries that are not.
    """

    from ..weight_loader import OffloadedWeightsLoader, PrefixedDataset

    prefix = ""
    dataset = weights_map
    if isinstance(dataset, _hook_types(PrefixedDataset)):
        prefix = dataset.prefix
        dataset = dataset.dataset
    if isinstance(dataset, dict):
        return dataset, prefix, None
    if isinstance(dataset, _hook_types(OffloadedWeightsLoader)):
        return dataset.state_dict, prefix, dataset.index
    raise RuntimeError(
        "CPU-offloaded Marlin requires a writable in-memory weights map."
    )


def _layer_offload_hook(module):
    """Return the single layer-level offload hook that owns `module`."""

    # An offload hook may be wrapped by other hooks, but it must own this layer.
    attached = getattr(module, "_hf_hook", None)
    hooks = attached.hooks if isinstance(attached, _hook_types(SequentialHook)) else (attached,)
    offload_hooks = [
        hook for hook in hooks if isinstance(hook, _hook_types(AlignDevicesHook)) and hook.offload
    ]
    if len(offload_hooks) != 1 or offload_hooks[0].place_submodules:
        raise RuntimeError(
            "An offloaded quantized layer requires a layer-level Accelerate "
            "offload hook."
        )
    return offload_hooks[0]


def _post_init_offloaded(module) -> None:
    """Run `post_init` for a CPU- or disk-offloaded layer.

    A CPU-mapped layer normally holds real CPU tensors, so the plain call works.
    A disk-mapped layer is a meta placeholder whose tensors are re-read from the
    offload map on every forward: materialize it for the call and let the hook
    return it to meta. Only kernels that declare `KERNEL_FEATURE.CPU_OFFLOAD` qualify,
    because their `post_init` does not rewrite the persistent tensors and the
    offload map therefore stays authoritative (#5194).

    Whether the layer is a meta placeholder is the kernel's declaration
    (`checkpoint_payload_is_meta`), not the GPTQ-specific `qweight` attribute:
    NF12, QQQ, VPTQ, FP8, BitsAndBytes and the W4A kernels name their payload
    differently or keep no `qweight` at all (#5261).
    """
    if not module.checkpoint_payload_is_meta():
        module.post_init()
        return
    if KERNEL_FEATURE.CPU_OFFLOAD not in getattr(type(module), "SUPPORTS", ()):
        raise RuntimeError(
            f"`{type(module).__name__}` was dispatched to a disk-offloaded layer, "
            "but its `post_init` needs resident tensors and it does not declare "
            "`KERNEL_FEATURE.CPU_OFFLOAD`. Load it on a resident device map, or "
            "select a backend whose kernel declares `KERNEL_FEATURE.CPU_OFFLOAD`."
        )
    hook = _layer_offload_hook(module)
    hook.pre_forward(module)
    try:
        module.post_init()
    finally:
        # `AlignDevicesHook.post_forward` only returns the tensors to meta; it
        # does not write the offload map, so the disk copy stays authoritative.
        hook.post_forward(module, None)


def _post_init_cpu_offloaded_marlin(module) -> None:
    """Refresh the writable CPU snapshot after Marlin changes its packed layout.

    Shared by the GPTQ (`MarlinLinear`) and AWQ (`AwqMarlinLinear`) kernels: both
    repack their checkpoint tensors into the Marlin layout during `post_init`,
    so the CPU-offload snapshot the offload hook will replay must be rewritten with the
    packed tensors (#5022).

    The layer-level hook, not `checkpoint_payload_is_meta()`, decides
    whether a snapshot exists. The loader can leave an offloaded layer with its
    payload already materialized on the execution device (a stale snapshot)
    while the hook still owns the map. The meta probe is false then, and the
    old early return called `post_init()` on those resident tensors without
    repacking the map. Marlin rejects a CPU payload outright, and a GPU payload
    silently left the map with the pre-repack layout.
    """
    try:
        hook = _layer_offload_hook(module)
    except RuntimeError:
        # Resident weights have no offload snapshot to refresh. A meta
        # payload without a layer-level hook cannot be initialized here, so let
        # `_layer_offload_hook` report why instead of running `post_init` on
        # placeholders.
        if module.checkpoint_payload_is_meta():
            raise
        module.post_init()
        return

    # CPU offload can keep layer entries in a shared dictionary under a prefix.
    # Transformers' `dispatch_model` attaches
    # `PrefixedDataset(OffloadedWeightsLoader(...))`, whose in-memory
    # `state_dict` is writable (#5022).
    storage, prefix, disk_index = _cpu_offload_writable_storage(hook.weights_map)

    # Save the names before post_init changes tensor layouts. Every persistent
    # tensor already in the map must be repacked, including one the loader
    # materialized before this bridge ran; only the tensors absent from the map
    # are skipped (a kernel-private buffer that is not checkpoint state).
    names = _persistent_module_tensor_names(module)
    refresh = []
    missing = []
    disk_backed = []
    for name in names:
        key = f"{prefix}{name}"
        tensor = getattr(module, name, None)
        if key in storage:
            refresh.append(name)
        elif disk_index is not None and key in disk_index:
            disk_backed.append(name)
        elif isinstance(tensor, torch.Tensor) and tensor.is_meta:
            missing.append(name)
    if disk_backed:
        raise RuntimeError(
            "CPU-offloaded Marlin requires a writable in-memory weights map: "
            f"{disk_backed} are disk-backed entries that `post_init` cannot "
            "rewrite. Load it on a resident device map, or select a "
            "backend whose kernel declares `KERNEL_FEATURE.CPU_OFFLOAD`."
        )
    if missing:
        raise RuntimeError(
            f"CPU-offloaded Marlin is missing weights map entries: {missing}."
        )

    # Materialize the saved tensors, repack them, then return the layer to meta.
    updated = {}
    hook.pre_forward(module)
    try:
        module.post_init()
        for name in refresh:
            tensor = getattr(module, name, None)
            if tensor is None or tensor.is_meta:
                raise RuntimeError(
                    f"Marlin did not materialize offloaded tensor `{name}`."
                )
            updated[f"{prefix}{name}"] = to_cpu(tensor.detach()).clone()
    finally:
        hook.post_forward(module, None)
    # Publish the packed snapshot only after post_forward has offloaded the layer.
    storage.update(updated)


def _resolved_device_map_placement(device_map, module_name: str):
    """Return the placement a resolved ``hf_device_map`` gives a module.

    Device maps place whole blocks, so a quantized projection inherits the
    entry of its nearest named ancestor.
    """

    name = module_name
    while True:
        if name in device_map:
            return device_map[name]
        if not name:
            return None
        name = name.rpartition(".")[0]


def _offloaded_module_tensor_names(module) -> List[str]:
    """Persistent tensors an offload weights map must replay for `module`."""

    names = [
        name
        for name, tensor in module.named_parameters(recurse=False)
        if tensor.is_meta
    ]
    names.extend(
        name
        for name, tensor in module.named_buffers(recurse=False)
        if tensor.is_meta and name not in module._non_persistent_buffers_set
    )
    return names


def _persistent_module_tensor_names(module) -> List[str]:
    """Persistent parameter and buffer names an offload map replays.

    Unlike ``_offloaded_module_tensor_names`` this does not filter on
    ``is_meta``. The HF bridge can run after the loader materialized a layer's
    payload onto its execution device, and those tensors still have to be
    repacked into the snapshot.
    """

    names = [
        name
        for name, tensor in module.named_parameters(recurse=False)
        if tensor is not None
    ]
    names.extend(
        name
        for name, tensor in module.named_buffers(recurse=False)
        if tensor is not None
        and name not in module._non_persistent_buffers_set
        # The zero-point layout marker is derived from `_qzeros_format` when
        # the state dict is emitted; it is not checkpoint payload and must not
        # turn a disk-backed map into a repack refusal.
        and name != QZEROS_FORMAT_BUFFER
    )
    return names


def _marlin_offload_needs_reselection(module) -> bool:
    """Whether an offloaded Marlin layer cannot refresh its CPU snapshot.

    ``_post_init_cpu_offloaded_marlin`` repacks a CPU-offloaded layer from the
    writable in-memory map the offload hook attaches (#5022). A disk-backed entry
    cannot be rewritten, and a layer without a layer-level hook cannot be
    materialized, so those layers need an offload-safe kernel instead.
    """

    try:
        hook = _layer_offload_hook(module)
    except RuntimeError:
        # Leave the existing post-init error in place for a map the bridge
        # does not own; the kernel swap would not make it loadable.
        return False
    try:
        storage, prefix, disk_index = _cpu_offload_writable_storage(hook.weights_map)
    except RuntimeError:
        return True
    if disk_index is None:
        return False
    missing = [
        name
        for name in _offloaded_module_tensor_names(module)
        if f"{prefix}{name}" not in storage
    ]
    return any(f"{prefix}{name}" in disk_index for name in missing)


def _convert_offloaded_marlin_qzeros(module) -> None:
    """Apply the v1->v2 zero-point conversion the meta no-op skipped.

    Optimum calls ``hf_convert_gptq_v1_to_v2_format`` before this bridge, but
    an offloaded Marlin layer is a meta placeholder then: the in-place
    ``qzeros.data.copy_`` is a no-op, so its offload map still holds v1 words.
    A replacement Torch kernel decodes v2 words, so convert the
    materialized tensor and publish it back into the map. A disk-backed entry
    moves into the loader's writable in-memory state; the disk file itself is
    never rewritten.
    """

    if getattr(module, "_checkpoint_format_on_disk", None) != FORMAT.GPTQ:
        return
    if not module.checkpoint_payload_is_meta():
        return
    try:
        hook = _layer_offload_hook(module)
        storage, prefix, disk_index = _cpu_offload_writable_storage(hook.weights_map)
    except RuntimeError:
        return
    key = f"{prefix}qzeros"
    if key not in storage and (disk_index is None or key not in disk_index):
        return

    hook.pre_forward(module)
    try:
        convert_gptq_v1_to_v2_format_module(module)
        converted = to_cpu(module.qzeros.detach()).clone()
    finally:
        hook.post_forward(module, None)

    storage[key] = converted
    if disk_index is not None:
        disk_index.pop(key, None)


def _marlin_needs_offload_kernel(model, name: str, module) -> bool:
    """Whether a Marlin layer's resolved placement cannot initialize it."""

    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict) and device_map:
        placement = _resolved_device_map_placement(device_map, name)
        if placement is not None and not is_offload_placement(placement):
            return False
    if module.checkpoint_payload_is_meta():
        if _marlin_offload_needs_reselection(module):
            return True
    # A deferred symmetric `qzeros` placeholder is meta on an otherwise
    # resident layer, so `checkpoint_payload_is_meta()` alone does not mean the
    # payload lives in an offload map. `runtime_device()` follows the primary
    # packed weight: meta for an offloaded layer, CPU for an all-CPU resident
    # model. A single-device placement attaches no weight_loader hook, so the
    # latter has no hook and `post_init` would reach Marlin's CUDA-tensor
    # check.
    device = module.runtime_device()
    return device is not None and device.type == "cpu"


def _is_cpu_execution_device(device) -> bool:
    if device == DEVICE.CPU:
        return True
    if isinstance(device, int):
        return False
    try:
        return torch.device(device).type == "cpu"
    except (RuntimeError, ValueError):
        return False


def _offload_execution_device(module, device_map):
    """The device the offload hook will materialize `module` on for a forward."""

    try:
        hook = _layer_offload_hook(module)
    except RuntimeError:
        hook = None
    if hook is not None and hook.execution_device is not None:
        return hook.execution_device
    if isinstance(device_map, dict):
        for value in device_map.values():
            if value is None:
                continue
            if isinstance(value, int):
                return value
            try:
                device = torch.device(value)
            except (RuntimeError, ValueError):
                continue
            if device.type != "cpu":
                return device
    return DEVICE.CPU


def _offload_replacement_class(module, execution_device):
    """Select a layout-compatible kernel that can initialize offloaded."""

    if type(module).OFFLOAD_REPLACEMENT is None:
        return None
    method, format_code, source_formats, cpu_backend, allowed = type(module).OFFLOAD_REPLACEMENT
    if getattr(module, "format", None) not in source_formats:
        return None

    dtype = getattr(module, "compute_dtype", None)
    if not isinstance(dtype, torch.dtype):
        scales = getattr(module, "scales", None)
        dtype = scales.dtype if isinstance(scales, torch.Tensor) else None
    backend = cpu_backend if _is_cpu_execution_device(execution_device) else BACKEND.AUTO
    try:
        candidates = select_quant_linear(
            bits=module.bits,
            group_size=getattr(module, "requested_group_size", module.group_size),
            desc_act=module.desc_act,
            sym=module.sym,
            device=execution_device,
            backend=backend,
            format=format_code,
            quant_method=method,
            pack=False,
            pack_dtype=getattr(module, "pack_dtype", torch.int32),
            dtype=dtype,
            multi_select=True,
            cpu_offload=True,
            in_features=module.in_features,
            out_features=module.out_features,
        )
    except Exception as exc:
        log.warn(
            f"HF bridge: no offload-safe kernel for `{type(module).__name__}`: {exc}"
        )
        return None
    if not isinstance(candidates, (list, tuple)):
        candidates = [candidates]
    for candidate in candidates:
        if candidate in allowed:
            return candidate
    return None


def _reselect_offloaded_marlin_kernels(model) -> int:
    """Reinterpret CPU/disk-offloaded Marlin layers with offload-safe kernels.

    Kernel selection runs before placement is applied, so AUTO keeps
    ``MarlinLinear`` / ``AwqMarlinLinear`` even when GPT-QModel's placement
    offloads a layer to a ``cpu>`` / ``disk>`` target through the
    :mod:`gptqmodel.weight_loader` offload hooks (#5194/#5262/#5395/#5579).
    Accelerate-dispatched models never reach this point (the bridge post-init
    refuses them first). Marlin needs resident CUDA tensors and a writable
    in-memory snapshot in ``post_init``, so such a load failed again once the
    Transformers bridge replaced the old reselection hook (#4620).

    Only layers that cannot initialize are swapped: an all-GPU load and the
    writable CPU-offload snapshot path (#5022) stay on Marlin. The class swap
    keeps the packed checkpoint layout, metadata and dispatch hooks; the
    shared post-init loop initializes the replacement exactly once.
    """

    from ..models.base import _switch_quant_linear_class

    device_map = getattr(model, "hf_device_map", None)
    replaced = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, BaseQuantLinear) or type(module).OFFLOAD_REPLACEMENT is None:
            continue
        _convert_offloaded_marlin_qzeros(module)
        if not _marlin_needs_offload_kernel(model, name, module):
            continue
        target = _offload_replacement_class(
            module, _offload_execution_device(module, device_map)
        )
        if target is None:
            continue
        _switch_quant_linear_class(module, target, post_init=False)
        replaced += 1
    if replaced:
        log.info(
            "HF bridge: reselected `%s` CPU/disk-offloaded Marlin layer(s) with "
            "an offload-safe kernel.",
            replaced,
        )
    return replaced


def _dense_adapter_forward_hook(adapter: Adapter):
    """Return a forward hook that adds the adapter update to a dense module."""

    def hook(module, args, output):
        if not args or not isinstance(output, torch.Tensor):
            return output
        return adapter.apply(x=args[0], out=output)

    return hook


def apply_dense_module_adapters(model, adapter: Optional[Adapter]) -> int:
    """Attach a LoRA adapter to targeted modules that stayed dense.

    Quantized modules carry their adapter inside the kernel, but a module the
    checkpoint does not quantize (an unquantized ``lm_head``, a dynamic
    exclusion) stayed a plain ``nn.Linear`` and its adapter weights were
    silently dropped (issue #4210). Attach one forward hook per targeted dense
    module so the adapter contribution is added to the base output.

    Returns the number of modules that received an adapter.
    """

    if adapter is None:
        return 0
    if not getattr(adapter, "path", None) or adapter.path in LORA_MERGED_WEIGHT_PATHS:
        # Merged/EoRA adapters have no separate weights to apply here.
        return 0

    applied = 0
    for name, module in model.named_modules():
        if isinstance(module, BaseQuantLinear):
            continue
        if not isinstance(module, (nn.Linear, Conv1D)):
            continue
        if getattr(module, "_gptqmodel_dense_adapter", None) is not None:
            continue
        if not adapter.targets_module(name):
            continue
        if not adapter.has_weights(name):
            log.warn(
                f"Adapter: no LoRA tensors for targeted dense module `{name}`; skipping."
            )
            continue
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.device.type == "meta":
            continue
        dense_adapter = copy.deepcopy(adapter)
        dense_adapter.post_init(weight_key=name, device=weight.device, dtype=weight.dtype)
        module._gptqmodel_dense_adapter = dense_adapter
        module.register_forward_hook(_dense_adapter_forward_hook(dense_adapter))
        applied += 1

    if applied:
        log.info(f"Adapter: applied to `{applied}` dense module(s).")
    return applied


def _normalize_sym_qzeros_to_midpoint(model, *, check_scale_sign=False) -> None:
    """Rewrite a symmetric GPTQ module's stored zero points to the midpoint.

    ``sym=True`` fixes the GPTQ zero point at ``2 ** (bits - 1)`` for every
    group, so a symmetric checkpoint's packed ``qzeros`` are redundant: Marlin's
    symmetric scalar types ignore them and apply that implicit midpoint, while
    the portable kernels (``TorchLinear``, the CPU AVX512
    kernels, ...) decode them. When a checkpoint's symmetric words hold some
    other constant the two families disagree, and the portable kernels shift
    every weight by ``(midpoint - stored) * scale`` -- silently, because the
    word is still a well-formed packed integer (#6157).

    The published trigger is a v2->v1 re-serialization that subtracted the
    4-bit ``0x11111111`` constant from 8-bit words: ``0x80808080`` became
    ``0x6F6F6F6F`` (zero point 111 instead of 127/128), which decoded the
    affected layers into garbage on CPU while CUDA AUTO stayed correct.

    ``sym=True`` makes the midpoint authoritative, so the stored table is
    redundant whatever it holds. A data-dependent table under ``sym=True``
    would otherwise decode differently on the symmetric Marlin scalar types
    (which ignore ``qzeros``) and on the portable kernels (which read it), so
    the whole packed buffer is normalized. A checkpoint that really stores
    per-group zero points must declare ``sym=False``.
    """

    repaired = []
    cuda_sign_checks = collections.defaultdict(list)
    for name, module in model.named_modules():
        if not isinstance(module, GPTQQuantLinear):
            continue
        if not getattr(module, "sym", False) or getattr(module, "gptq_signed_scales", False):
            # Signed modules check the stored midpoint in post_init. Never repair it silently.
            continue
        bits = getattr(module, "bits", None)
        if check_scale_sign and bits in (3, 4) and module.group_size == 128:
            # If both JSON declarations were stripped, AUTO may select a different
            # kernel. Check the original table before backend conversion, with
            # a single host synchronization per CUDA device.
            scales = getattr(module, "scales", None)
            if isinstance(scales, torch.Tensor):
                if scales.is_cuda:
                    cuda_sign_checks[scales.device].append((name, (scales < 0).any()))
                elif scales.device.type == "cpu" and bool((scales < 0).any()):
                    raise ValueError(f"{name}: undeclared negative GPTQ scales. Check meta.gptq_signed_scales.")
        # ``qzeros_symmetric_word`` is only defined for the continuous 2/4/8-bit
        # layouts; the 3/5/6/7-bit words interleave lanes, so they have no
        # single constant word to compare against.
        if bits not in (2, 4, 8):
            continue
        qzeros = getattr(module, "qzeros", None)
        if not isinstance(qzeros, torch.Tensor) or qzeros.numel() == 0:
            continue
        # A kernel that keeps its zero point outside a ``qzeros`` buffer
        # (Marlin's symmetric scalar types) never reads the words, so there is
        # nothing to normalize and no buffer to rewrite.
        if "qzeros" not in getattr(module, "_buffers", {}):
            continue
        # Some kernels replace the packed checkpoint words with their own
        # representation in a floating dtype: ``TorchAtenLinear`` and
        # ``TorchFusedLinear`` rebind ``qzeros`` to the affine offsets of their
        # int4pack layout, which are exactly ``0`` for a symmetric checkpoint.
        # Filling such a buffer with a packed word would store ~2e9 in every
        # offset, so only a packed integer buffer can hold checkpoint words.
        if qzeros.dtype.is_floating_point or qzeros.dtype.is_complex or qzeros.dtype == torch.bool:
            continue
        # ``_qzeros_format`` starts as a constructor placeholder (v1) and only
        # records the real layout once packing, loading or an explicit
        # conversion resolves it. A ``REQUIRES_FORMAT_V2`` kernel decodes v2
        # while that placeholder still says v1 (issue #4377), so guessing the
        # layout here would rewrite a *correct* v2 word to the v1 word and
        # corrupt a clean checkpoint. Leave an unresolved layout to the
        # existing conversion path, exactly as ``_materialize_hf_sym_qzeros``
        # does with ``_load_target_qzeros_format()``.
        if not getattr(module, "_qzeros_format_established", False):
            continue
        if qzeros.device.type == "meta":
            continue
        # A kernel may rebind ``qzeros`` to its own runtime layout once the
        # first forward runs. ``TorchCpuAvx512Linear`` replaces the packed
        # checkpoint words with a per-field zero-point byte table: ``uint8``,
        # one entry per (group, output) pair, every value the midpoint ``8``.
        # That is correct kernel state, but its values are uniform and it is
        # an integer buffer, so without this guard the midpoint heuristic
        # treats it as a corrupt packed word and ``fill_`` overflows the byte
        # dtype ("value cannot be converted to type uint8_t without overflow").
        # Only a buffer in the packed checkpoint shape can hold a packed word;
        # this is the same test ``_translate_legacy_qzeros`` uses to recognise
        # a kernel-private layout.
        group_size = getattr(module, "group_size", -1)
        if not isinstance(group_size, int) or group_size <= 0:
            group_size = module.in_features
        if tuple(qzeros.shape) != qzeros_standard_shape(
            module.in_features,
            module.out_features,
            group_size,
            module.bits,
            module.pack_dtype_bits,
        ):
            continue

        runtime_format = module._load_target_qzeros_format()
        expected = qzeros_symmetric_word(bits, module.pack_dtype_bits, stored=runtime_format == 1)
        expected &= 0xFFFFFFFF
        words = qzeros.detach().to(torch.int64) & 0xFFFFFFFF
        # ``sym=True`` makes the midpoint the only valid zero point, so a
        # stored table whose *real* lanes differ from it -- in any group -- is
        # normalized to one uniform midpoint word. Deciding this from the
        # first distinct word would leave a data-dependent table untouched,
        # and the symmetric Marlin scalar types would then ignore it while the
        # portable kernels applied it, giving different outputs for the same
        # checkpoint. The padding lanes of the last word are not read, so a
        # clean word whose padding is zero is left byte-identical.
        tail_lanes = module.out_features % (module.pack_dtype_bits // bits)
        if tail_lanes:
            lane_mask = (1 << (bits * tail_lanes)) - 1
            real_words = words[:, :-1]
            clean = bool((real_words == expected).all()) and bool(
                ((words[:, -1] & lane_mask) == (expected & lane_mask)).all()
            )
        else:
            clean = bool((words == expected).all())
        if clean:
            continue

        distinct = torch.unique(words)

        with torch.no_grad():
            qzeros.data.fill_(qzeros_word_for_dtype(expected, qzeros.dtype))
        if distinct.numel() == 1:
            detail = f"{int(distinct[0]):#010x} -> {expected:#010x}"
        else:
            detail = f"{int(distinct.numel())} distinct words -> {expected:#010x}"
        repaired.append(f"{name} ({bits}-bit: {detail})")

    for checks in cuda_sign_checks.values():
        flags = torch.stack([flag for _, flag in checks]).tolist()
        if any(flags):
            name = checks[flags.index(True)][0]
            raise ValueError(f"{name}: undeclared negative GPTQ scales. Check meta.gptq_signed_scales.")

    if repaired:
        preview = ", ".join(repaired[:3])
        suffix = "" if len(repaired) <= 3 else f" (+{len(repaired) - 3} more)"
        log.warn.once(
            f"GPTQ: {len(repaired)} symmetric layer(s) stored a non-midpoint `qzeros`; "
            "normalized to the symmetric zero point so every kernel decodes the same "
            "weights. Marlin already ignored these words, so a CUDA AUTO load is "
            f"unchanged while the portable/CPU kernels now match it (#6157). {preview}{suffix}"
        )


def gptqmodel_post_init(
    model,
    *,
    quantization: Optional[QuantizeConfig] = None,
    max_input_length: Optional[int] = None,
    awq_batch_size: Optional[int] = None,
):
    """
    Initialize model-persistent backend scratch buffers after quantized weights are loaded.

    ``awq_batch_size`` sizes the AWQ ExLlamaV2 scratch. It is an explicit
    argument rather than the ``AWQ_BATCH_SIZE`` environment variable, which a
    concurrent ``quantize()`` used to overwrite for every later load in the
    process (issue #4129).
    """
    # A symmetric checkpoint's zero points are redundant by definition, so a
    # stored word that disagrees with the midpoint decodes differently per
    # kernel. Fix the words before any kernel caches them (#6157).
    _normalize_sym_qzeros_to_midpoint(
        model,
        check_scale_sign=(
            isinstance(quantization, GPTQConfig)
            and quantization.method == METHOD.GPTQ
            and quantization.format == FORMAT.GPTQ_V2
        ),
    )

    fixed_bytes = {}
    for _, submodule in model.named_modules():
        if not isinstance(submodule, BaseQuantLinear) or not type(submodule).POST_INIT_SCRATCH_SPACE:
            continue
        # The load limits size only the AWQ kernel's scratch; the GPTQ kernel
        # keeps its `scratch_space_fixed()` defaults.
        if METHOD.AWQ in type(submodule).CONSTRAINTS.methods:
            scratch_fixed = submodule.scratch_space_fixed(
                max_input_len=max_input_length or 2048,
                max_batch_size=awq_batch_size if awq_batch_size is not None else 1,
            )
        else:
            scratch_fixed = submodule.scratch_space_fixed()
        device = submodule.qweight.device
        fixed_bytes[device] = max(scratch_fixed, fixed_bytes.get(device, 0))

    if fixed_bytes:
        from ..utils.exllamav2 import ScratchSpace

        # we allocate a model-persistent scratch space for each device
        device_tensors = {}
        for device, scratch_bytes in fixed_bytes.items():
            device_tensors[device] = ScratchSpace(scratch_bytes=scratch_bytes, dev=device)

        # have persistent buffers, otherwise we will get OOM
        model.device_tensors = device_tensors

    # The continuous and planar (gptq_p) 3-bit word layouts are not
    # interchangeable, and a 3-bit module is only planar when its constructor
    # received `format=gptq_p`. Fail loudly if any construction site dropped
    # the format instead of silently decoding the wrong layout.
    if quantization is not None:
        expect_planar3 = resolve_quant_format(quantization.format, quantization.method) == FORMAT.GPTQ_P
        for name, submodule in model.named_modules():
            if (
                isinstance(submodule, GPTQQuantLinear)
                and submodule.bits == 3
                and submodule.planar != expect_planar3
            ):
                raise ValueError(
                    f"`{name}`: 3-bit quant module was constructed with planar={submodule.planar} "
                    f"but the checkpoint format is `{quantization.format}`; the continuous and "
                    f"planar 3-bit layouts are not interchangeable. Pass `format=` when "
                    "constructing the module."
                )

    # The buffers need to have been initialized first before calling make_q4.
    for _, submodule in model.named_modules():
        if not isinstance(submodule, BaseQuantLinear):
            continue
        if type(submodule).POST_INIT_SCRATCH_SPACE:
            submodule.post_init(scratch_space=model.device_tensors[submodule.qweight.device])
        elif type(submodule).POST_INIT_REFRESHES_OFFLOAD_SNAPSHOT:
            _post_init_cpu_offloaded_marlin(submodule)
        else:
            _post_init_offloaded(submodule)

    if quantization is not None and quantization.activation_mode in {"w4afp8", "w4a_nvfp4"}:
        from ..nn_modules.qlinear.w4a_llama_stream import install_w4a_llama_stream

        install_w4a_llama_stream(
            model, quantization.activation_mode, quantization.activation_recipe,
            global_scales=quantization.activation_global_scales,
            attention_mode=quantization.activation_attn_mode,
            attention_recipe=quantization.activation_attn_recipe,
            mlp_fp8_layers=quantization.activation_mlp_fp8_layers,
            fused_norms=bool(resolve_model_rotation(quantization)),
        )

    if quantization is not None:
        apply_dense_module_adapters(model, getattr(quantization, "adapter", None))

    torch_empty_cache()

    _warn_about_qzeros_format_labels(model)

    return model


def _warn_about_qzeros_format_labels(model) -> None:
    """Report modules whose declared ``checkpoint_format`` contradicts their words.

    ``convert_gptq_v1_to_v2_format_module`` keeps a v2 word that a v1 label
    would otherwise convert a second time, and records the observation on each
    module. One warning for the whole model keeps a 196-layer checkpoint from
    emitting 196 near-identical copies of it.
    """

    offenders = []
    observed = None
    for name, module in model.named_modules():
        word = getattr(module, "_qzeros_v2_word_under_v1_label", None)
        if word is None:
            continue
        offenders.append(getattr(module, "_qzeros_v2_label_module_name", None) or name)
        observed = word
    if not offenders:
        return

    preview = ", ".join(offenders[:3])
    if len(offenders) > 3:
        preview += f", ... ({len(offenders)} modules)"
    log.warn.once(
        "Format: this checkpoint declares the v1 `qzeros` convention "
        f"(`checkpoint_format: gptq`) but stores v2/logical words "
        f"(`0x{observed:08X}`, the symmetric midpoint). Applying the v1->v2 "
        "correction would add one to every zero point, so the words were kept "
        "and the layout recorded as v2. The checkpoint metadata is wrong: set "
        "`quantize_config.json: checkpoint_format` to `gptq_v2` at the source. "
        f"Affected: {preview}."
    )


def get_checkpoints(src: str, extensions: List[str], possible_model_basenames: List[str], **cached_file_kwargs):
    """
    Retrives (and if necessary downloads from Hugging Face Hub) the model checkpoint. Sharding is supported. All the `possible_model_basenames` (e.g. `["model", "model-4bit-gptq"]`) will be explored over all `extensions` (e.g. `[".bin", ".safetensors"]`).
    """
    searched_files = []
    resolved_archive_file = None
    true_model_basename = None

    if os.path.isdir(src):
        # A downloaded snapshot is a local directory, so the Hub branch below
        # never sees `subfolder`. Apply it here or a nested checkpoint would be
        # searched at the repository root.
        src = resolve_checkpoint_subfolder(
            src, cached_file_kwargs.get("subfolder")
        )
        for ext in extensions:
            for possible_model_basename in possible_model_basenames:
                shard_index_name = possible_model_basename + ext + ".index.json"
                searched_files.append(shard_index_name)
                possible_index_file = os.path.join(src, shard_index_name)
                if os.path.isfile(possible_index_file):
                    # The model is sharded over several checkpoints.
                    possible_model_basename = possible_index_file.replace(ext + ".index.json", "")
                    return True, possible_index_file, possible_model_basename
                else:
                    model_save_name = os.path.join(src, possible_model_basename)
                    searched_files.append(possible_model_basename + ext)
                    if os.path.isfile(model_save_name + ext):
                        resolved_archive_file = model_save_name + ext
                        return False, resolved_archive_file, possible_model_basename
    else:
        temp = None
        for ext in extensions:
            for possible_model_basename in possible_model_basenames:
                shard_index_name = possible_model_basename + ext + ".index.json"
                shard_index = cached_file(
                    src,
                    shard_index_name,
                    **cached_file_kwargs,
                )
                searched_files.append(shard_index_name)
                if shard_index is not None:
                    # The model is sharded over several checkpoints.
                    with open(str(shard_index)) as f:
                        index_json = json.load(f)
                        # Download the shards from the index.json.
                        shards = list(set(index_json["weight_map"].values()))
                        for shard in shards:
                            resolved_archive_file = cached_file(
                                src,
                                shard,
                                **cached_file_kwargs,
                            )
                        return True, shard_index, possible_model_basename
                else:
                    resolved_archive_file = cached_file(
                        src,
                        possible_model_basename + ext,
                        **cached_file_kwargs,
                    )
                    if resolved_archive_file is None:
                        resolved_archive_file = temp
                    searched_files.append(possible_model_basename + ext)
                    if resolved_archive_file is not None:
                        temp = resolved_archive_file
                        return False, resolved_archive_file, possible_model_basename

    if resolved_archive_file is None:
        raise FileNotFoundError(
            f"Could not find a model in {src} with a name in {', '.join(searched_files)}. Please specify the argument model_basename to use a custom file name."
        )

    return False, resolved_archive_file, true_model_basename


def auto_dtype(config: ConfigBase, device: DEVICE) -> torch.dtype:
    """Choose the compute dtype from the device and model configuration."""
    assert isinstance(device, DEVICE)

    # TODO: both MPS and XPU are locked to float16
    # XPU stack is missing bfloat16 (hardware supports it)
    # MPS stack has bfloat16 bugs in pytorch
    if device in [DEVICE.MPS, DEVICE.XPU]:
        log.info("Loader: Auto dtype (MPS or XPU): `torch.float16`")
        return torch.float16

    if device == DEVICE.XLA:
        # Tenstorrent PJRT currently rounds float16 transfers to bfloat16.
        # Select the native representation instead of silently losing bits.
        log.info("Loader: Auto dtype (XLA/Tenstorrent): `torch.bfloat16`")
        return torch.bfloat16

    # TODO: need to verify this
    # Torch 2.8 fused kernel for CPU is optimized for bfloat16
    if device in [DEVICE.CPU]:
        log.info("Loader: Auto dtype (CPU + Torch Fused): `torch.bfloat16`")
        return torch.bfloat16

    dtype = get_config_dtype(config)
    if dtype and not isinstance(dtype, torch.dtype):
        raise ValueError(f"dtype in config must be a torch.dtype, but got {dtype}")

    if dtype in [torch.float32, torch.float64]:
        log.info("Loader: Auto dtype (float32 down-cast): `torch.bfloat16`")
        return torch.bfloat16
    elif dtype == torch.float16:
        log.info("Loader: Auto dtype (native float16): `torch.float16`")
        return torch.float16
    elif dtype == torch.bfloat16:
        log.info("Loader: Auto dtype (native bfloat16): `torch.bfloat16`")
        return torch.bfloat16
    else:
        # TODO: extract weights from model file to check their original type, instead of forcing bfloat16
        # up/down-cast everything else to bfloat16 if not already in bfloat16
        log.info(f"Loader: Auto dtype (native = `{dtype}`): `torch.bfloat16`")
        return torch.bfloat16


# generate layer modules for moe models with experts
def get_moe_layer_modules(layer_modules: List, num_experts: int) -> List:
    new_inside_layer_modules = []
    for names in layer_modules:
        new_inside_layer_modules.append([])
        for n in names:
            if EXPERT_INDEX_PLACEHOLDER in n:
                for index in range(num_experts):
                    new_inside_layer_modules[-1].append(n.replace(EXPERT_INDEX_PLACEHOLDER, str(index)))
            else:
                new_inside_layer_modules[-1].append(n)

    return new_inside_layer_modules


# Marker separating the routed-expert container from the expert index, e.g.
# `model.layers.0.mlp.experts.3.down_proj`. Shared experts (`shared_experts`)
# are not part of the fused group and do not contain this marker.
FUSED_EXPERT_GROUP_MARKER = ".experts."

# Dense projections that inference engines merge into one module: fused module
# suffix -> the GPT-QModel module suffixes it is built from.
FUSED_PROJECTION_UNITS = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
}

# `dynamic` fields that inference engines read when they resolve the single
# config of a fused module. Every other field only affects GPT-QModel's
# quantization step and is baked into the saved weights, so it may legitimately
# differ between the modules of one fused module.
FUSED_UNIT_ENGINE_FIELDS = ("bits", "group_size", "desc_act", "sym")


def fused_expert_group_name(module_name: str) -> Optional[str]:
    """Return the fused routed-expert group that `module_name` belongs to.

    Inference engines (vLLM, SGLang) fuse every routed expert of one layer into
    a single module (`<prefix>.experts`) with one precision and one
    quantization config, so `<prefix>.experts.<expert_id>.<projection>` modules
    must be quantized as a unit. Returns `None` for modules outside such a
    group, including shared experts and already fused expert containers.
    """

    if not module_name:
        return None

    marker_index = module_name.find(FUSED_EXPERT_GROUP_MARKER)
    if marker_index <= 0:
        return None

    expert_id, separator, _ = module_name[marker_index + len(FUSED_EXPERT_GROUP_MARKER):].partition(".")
    if not expert_id or not separator:
        return None

    return module_name[:marker_index + len(FUSED_EXPERT_GROUP_MARKER) - 1]


def fused_expert_group_members(module_names) -> Dict[str, List[str]]:
    """Group `module_names` by the fused routed-expert group they belong to."""

    groups: Dict[str, List[str]] = {}
    for module_name in module_names:
        group = fused_expert_group_name(module_name)
        if group is not None:
            groups.setdefault(group, []).append(module_name)
    return groups


def fused_unit_members(module_names) -> Dict[str, List[str]]:
    """Map every engine-fused module to the GPT-QModel modules it merges.

    Inference engines (vLLM, SGLang) merge the routed experts of one decoder
    layer into one module (`<prefix>.experts`) and the dense `gate_proj`/`up_proj`
    and `q_proj`/`k_proj`/`v_proj` shards into `gate_up_proj`/`qkv_proj`. They
    resolve one `dynamic` override per merged module from the *fused* name, so
    the modules that are merged must resolve the same engine-visible config.
    Modules without a fused partner are not reported.
    """

    names = set(module_names)
    units: Dict[str, List[str]] = {}
    for group, members in fused_expert_group_members(module_names).items():
        units[group] = list(members)

    for module_name in module_names:
        if fused_expert_group_name(module_name) is not None:
            # Routed experts are covered by their fused group above.
            continue
        prefix, separator, suffix = module_name.rpartition(".")
        if not separator:
            continue
        for fused_suffix, shard_suffixes in FUSED_PROJECTION_UNITS.items():
            if suffix not in shard_suffixes:
                continue
            members = [
                f"{prefix}.{shard_suffix}"
                for shard_suffix in shard_suffixes
                if f"{prefix}.{shard_suffix}" in names
            ]
            if len(members) > 1:
                units.setdefault(f"{prefix}.{fused_suffix}", members)
    return units


def fused_unit_engine_config(override, qcfg) -> tuple:
    """Return the config an inference engine resolves for one fused module.

    Engines read `bits`, `group_size`, `desc_act` and `sym` from the `dynamic`
    override and honor `-:` exclusions; the remaining fields only affect
    GPT-QModel's quantization step and are baked into the saved weights.
    """

    if override is False:
        return ("excluded",)
    if not isinstance(override, dict):
        override = {}
    return tuple(
        (field, override.get(field, getattr(qcfg, field, None)))
        for field in FUSED_UNIT_ENGINE_FIELDS
    )


@dataclass(frozen=True)
class FusedUnitDynamicConflict:
    """One fused module whose `dynamic` config the inference engines cannot honor."""

    unit: str
    engine_config: tuple
    member_configs: Tuple[Tuple[str, tuple], ...]

    def suggested_pattern(self) -> str:
        """Return a `dynamic` pattern that covers the fused module and its shards.

        The engines match the fused module name while GPT-QModel matches the
        unfused shards, so a rule must cover both. Routed experts live below
        their container, so one prefix pattern is enough; dense shards are
        siblings of the fused module and need an alternation.
        """

        nested = all(member.startswith(f"{self.unit}.") for member, _ in self.member_configs)
        if nested:
            return rf"{pcre.escape(self.unit)}(\.|$)"

        prefix, separator, fused_suffix = self.unit.rpartition(".")
        shards = [member.rsplit(".", 1)[-1] for member, _ in self.member_configs]
        alternation = "|".join(pcre.escape(name) for name in [*shards, fused_suffix])
        if not separator:
            return f"({alternation})$"
        return rf"{pcre.escape(prefix)}\.({alternation})$"


def fused_unit_dynamic_conflicts(module_names, qcfg) -> List[FusedUnitDynamicConflict]:
    """Report fused modules whose `dynamic` config the engines cannot honor.

    Inference engines resolve one `dynamic` override per fused module from the
    fused module name only, so a rule that matches just part of a fused module
    makes the engine disagree with the checkpoint GPT-QModel saves: the engine
    loads float shards into a quantized module (or quantized shards into a
    float module) and the model fails to load (issue #1455).
    """

    if qcfg is None or not getattr(qcfg, "dynamic", None):
        return []

    conflicts = []
    for unit, members in sorted(fused_unit_members(module_names).items()):
        engine_config = fused_unit_engine_config(qcfg.dynamic_get(unit, default=None), qcfg)
        member_configs = tuple(
            (member, fused_unit_engine_config(qcfg.dynamic_get(member, default=None), qcfg))
            for member in members
        )
        if all(config == engine_config for _, config in member_configs):
            continue
        conflicts.append(
            FusedUnitDynamicConflict(
                unit=unit,
                engine_config=engine_config,
                member_configs=member_configs,
            )
        )
    return conflicts


def _blamed_dynamic_patterns(dynamic, conflicts) -> List[str]:
    """Return the `dynamic` rules responsible for the fused-module conflicts."""

    blamed = set()
    for conflict in conflicts:
        member_names = [member for member, _ in conflict.member_configs]
        unit_pattern = dynamic_matching_pattern(dynamic, conflict.unit)
        for member, config in conflict.member_configs:
            if config == conflict.engine_config:
                continue
            pattern = dynamic_matching_pattern(dynamic, member)
            if pattern is not None:
                blamed.add(pattern)
        if unit_pattern is not None:
            # A rule on the fused name only matters when it does not cover every
            # shard of the fused module.
            raw = unit_pattern[2:] if unit_pattern.startswith(("-:", "+:")) else unit_pattern
            compiled = pcre.compile(raw)
            if not all(compiled.match(member) for member in member_names):
                blamed.add(unit_pattern)

    order = {pattern: index for index, pattern in enumerate(dynamic.keys())}
    return sorted(blamed, key=lambda pattern: order.get(pattern, len(order)))


def warn_fused_unit_dynamic_conflicts(
    module_names,
    qcfg,
    *,
    max_rules: int = 3,
) -> List[FusedUnitDynamicConflict]:
    """Warn when `dynamic` gives fused modules a config the engines cannot honor.

    Returns the detected conflicts so callers and tests can inspect them.
    """

    conflicts = fused_unit_dynamic_conflicts(module_names, qcfg)
    if not conflicts:
        return conflicts

    dynamic = qcfg.dynamic
    blamed = _blamed_dynamic_patterns(dynamic, conflicts)
    if blamed:
        rules = ", ".join(f"`{pattern}`" for pattern in blamed[:max_rules])
        if len(blamed) > max_rules:
            rules += f" (+{len(blamed) - max_rules} more)"
    else:
        rules = "a per-module `dynamic` rule"

    example = conflicts[0]

    log.warn(
        f"Dynamic: {rules} may prevent the saved checkpoint from loading in vLLM/SGLang: "
        f"fused modules such as `{example.unit}` resolve a different config than their shards, and those "
        "engines read `dynamic` from the fused name only. Match the fused name too, e.g. "
        f"`+:{example.suggested_pattern()}` or `-:` to skip it."
    )
    return conflicts


def fused_unit_check_module_names(model, layers_node) -> List[str]:
    """Return the module names to check for fused-module `dynamic` conflicts.

    Only the decoder layers are quantized, so modules outside them (vision
    towers, projectors, ...) cannot make the saved checkpoint disagree with the
    fused inference engines. Module names are read without materializing or
    type-filtering them, so the check also works on loaded quantized models.
    """

    names = [name for name, _ in model.named_modules() if name]
    _, layer_names = get_layers_with_prefixes(model, layers_node)
    prefixes = tuple(f"{layer_name}." for layer_name in layer_names if layer_name)
    if not prefixes:
        return names
    return [name for name in names if name.startswith(prefixes)]


def check_to_quantized(config):
    if isinstance(config, dict):
        if config["bits"] > 8 or "fp" in config["data_type"] or "float" in config["data_type"]:
            return False
        return True
    else:
        if config.bits > 8 or "fp" in config.data_type or "float" in config.data_type:
            return False
        return True


def copy_py_files(src, dst, file_extension=".py"):
    os.makedirs(dst, exist_ok=True)

    if os.path.isdir(src):
        py_files = [f for f in os.listdir(src) if f.endswith('.py')]
        for file in py_files:
            source_path = os.path.join(src, file)
            # `copy2` follows symlinks; a cloned repository must not smuggle a
            # file from outside its own tree into an output directory.
            assert_auxiliary_copy_allowed(src, source_path, kind="custom Python file")
            shutil.copy2(source_path, dst)
    else:
        remote_model_info = model_info(src)
        for file in remote_model_info.siblings:
            if file.rfilename.endswith(file_extension):
                _ = hf_hub_download(
                    repo_id=src,
                    filename=file.rfilename,
                    local_dir=dst,
                )


def get_model_files_size(pre_quantized_model_path, file_extension=['.bin', '.safetensors', '.pth', '.pt', '.ckpt', '.h5', '.pb', '.onnx']):
    if os.path.isdir(pre_quantized_model_path):
        pre_quantized_size_bytes = sum(
            os.path.getsize(os.path.join(pre_quantized_model_path, f))
            for f in os.listdir(pre_quantized_model_path)
            if os.path.isfile(os.path.join(pre_quantized_model_path, f)) and os.path.splitext(f)[
                1] in file_extension
        )
    else:
        remote_model_info = model_info(pre_quantized_model_path, files_metadata=True)
        pre_quantized_size_bytes = sum(
            (file_data.size or 0)
            for file_data in remote_model_info.siblings
            if any(file_data.rfilename.endswith(ext) for ext in file_extension)
        )
    pre_quantized_size_mb = pre_quantized_size_bytes / (1024 * 1024)
    return pre_quantized_size_mb

def check_requires_version(requires_version, current_version):
    OPERATOR_MAP = {
        "<=": operator.le,
        ">=": operator.ge,
        "==": operator.eq,
        "<": operator.lt,
        ">": operator.gt,
    }
    match = _REQUIRES_VERSION_RE.match(requires_version)
    if match:
        op_symbol, required_version = match.groups()
        current_version = version.parse(current_version)
        required_version = version.parse(required_version)
        return OPERATOR_MAP[op_symbol](current_version, required_version)
    else:
        return None


class MODALITY(str, Enum):
    TEXT = "text"
    MASKED_VIDEO_MODELING = "masked_video_modeling"
    VIDEO_CLASSIFICATION = "video_classification"
    IMAGE_CLASSIFICATION = "image_classification"
    IMAGE_SUPER_RESOLUTION = "image_super_resolution"
    MASKED_IMAGE_MODELING = "masked_image_modeling"
    INSTANCE_SEGMENTATION = "instance_segmentation"
    SEMANTIC_SEGMENTATION = "semantic_segmentation"
    KEYPOINT_MATCHING = "keypoint_matching"
    IMAGE_TO_DEPTH = "image_to_depth"
    IMAGE_MATTING = "image_matting"
    POSE_ESTIMATION = "pose_estimation"
    IMAGE_TO_TEXT = "image_to_text"
    VIDEO_TO_TEXT = "video_to_text"
    # TEXT_TO_IMAGE = "text_to_image"


def _split_parameter_path(full_name: str) -> Tuple[str, str]:
    if "." in full_name:
        module_path, leaf = full_name.rsplit(".", 1)
    else:
        module_path, leaf = "", full_name
    return module_path, leaf


def _generate_offload_search_paths(offload_root, module_path):
    """
    Generate fallback paths:
    'a.b.c' -> ['gptqmodel_offload/a.b.c', 'gptqmodel_offload/a.b', 'gptqmodel_offload/a', 'gptqmodel_offload/']
    """
    if not module_path:
        return [offload_root]

    parts = module_path.split(".")
    paths = []

    for i in range(len(parts), 0, -1):
        sub = ".".join(parts[:i])
        paths.append(os.path.join(offload_root, sub))

    paths.append(os.path.join(offload_root, ""))

    return paths


def _generate_entry_keys(
    module_path: str, leaf: str, index_dir: str, offload_root: str
) -> tuple[str, ...]:
    """Use the selected index's scope, then allow a fully qualified key."""
    full_name = f"{module_path}.{leaf}" if module_path else leaf
    index_scope = os.path.relpath(index_dir, offload_root)
    if index_scope == ".":
        return (full_name,)
    index_scope = index_scope.replace(os.sep, ".")
    if module_path != index_scope and not module_path.startswith(f"{index_scope}."):
        raise ValueError(f"Offload index scope '{index_scope}' does not contain '{full_name}'")
    relative_name = full_name[len(index_scope) + 1:]
    return (relative_name, full_name) if relative_name != full_name else (relative_name,)


def _resolve_offload_entry(
    offload_root: str,
    module_path: str,
    leaf: str,
    dtype: torch.dtype,
    shape_hint: Tuple[int, ...],
    index_cache: Dict[str, Optional[Dict]],
) -> Optional[OffloadTensorRef]:
    if not offload_root:
        return None

    search_paths = _generate_offload_search_paths(offload_root, module_path)
    index = None
    for module_dir in search_paths:
        index = index_cache.get(module_dir)
        if index is not None:
            break

        index_path = os.path.join(module_dir, "index.json")
        if not os.path.isfile(index_path):
            index_cache[module_dir] = None
            continue

        # load index.json
        with open(index_path, "r", encoding="utf-8") as fh:
            index = json.load(fh)

        index_cache[module_dir] = index
        break

    if not index:
        return None

    keys = _generate_entry_keys(module_path, leaf, module_dir, offload_root)
    matches = []
    for key in keys:
        entry = index.get(key)
        if entry is not None:
            matches.append((key, entry))
    if not matches:
        return None
    if len(matches) > 1 and matches[0][1] != matches[1][1]:
        name = f"{module_path}.{leaf}" if module_path else leaf
        raise ValueError(
            f"Ambiguous offload index entries for tensor '{name}' in "
            f"'{os.path.join(module_dir, 'index.json')}': "
            f"'{matches[0][0]}' and '{matches[1][0]}' differ."
        )
    entry = matches[0][1]

    resolved_dtype = _dtype_string_to_torch(entry.get("dtype"), dtype)
    if "shape" in entry:
        shape = tuple(entry["shape"])
    else:
        shape = shape_hint

    if resolved_dtype != dtype or shape != shape_hint:
        name = f"{module_path}.{leaf}" if module_path else leaf
        index_path = os.path.join(module_dir, "index.json")
        raise ValueError(
            f"Offload metadata mismatch for tensor '{name}' in '{index_path}': "
            f"expected dtype {dtype} and shape {shape_hint}, "
            f"found dtype {resolved_dtype} and shape {shape}."
        )

    safetensors_file = entry.get("safetensors_file")
    if safetensors_file:
        path = safetensors_file
        if not os.path.isabs(path):
            path = os.path.join(module_dir, path)
        offsets = entry.get("data_offsets")
        if offsets is not None:
            offsets = tuple(int(x) for x in offsets)
        return OffloadTensorRef(
            path=os.path.abspath(path),
            torch_dtype=resolved_dtype,
            shape=shape,
            format="safetensors",
            weight_name=entry.get("weight_name", leaf),
            data_offsets=offsets,
            sha256=entry.get("sha256"),
        )

    filename = entry.get("filename")
    if filename:
        path = filename if os.path.isabs(filename) else os.path.join(module_dir, filename)
        start = int(entry.get("offset", 0))
        end = start + (_torch_dtype_num_bytes(resolved_dtype) * math.prod(shape or (1,)))
        return OffloadTensorRef(
            path=os.path.abspath(path),
            torch_dtype=resolved_dtype,
            shape=shape,
            format="dat",
            weight_name=None,
            data_offsets=(start, end),
        )

    data_path = os.path.join(module_dir, f"{leaf}.dat")
    if not os.path.isfile(data_path):
        return None

    return OffloadTensorRef(
        path=os.path.abspath(data_path),
        torch_dtype=resolved_dtype,
        shape=shape,
        format="dat",
        weight_name=None,
        data_offsets=None,
    )


def _collect_state_dict_with_offload(
    model: nn.Module,
    offload_root: str,
    include_prefixes: Optional[Tuple[str, ...]] = None,
    include_names: Optional[set[str]] = None,
) -> Dict[str, TensorSource]:
    state_dict: Dict[str, TensorSource] = collections.OrderedDict()
    index_cache: Dict[str, Optional[Dict]] = {}

    for name, param in model.named_parameters():
        if include_prefixes is not None and not name.startswith(include_prefixes):
            continue
        if include_names is not None and name not in include_names:
            continue
        module_path, leaf = _split_parameter_path(name)
        source = None
        if getattr(param, "is_meta", False) or param.device.type == "meta":
            source = _resolve_offload_entry(
                offload_root,
                module_path,
                leaf,
                param.dtype,
                tuple(param.shape),
                index_cache,
            )
            if source is None:
                raise FileNotFoundError(
                    f"Offloaded tensor '{name}' not found in offload directory '{offload_root}'."
                )
        else:
            source = param
        state_dict[name] = TensorSource(name=name, torch_dtype=param.dtype, shape=tuple(param.shape), source=source)

    # Collect persistent buffers in a single module-tree walk: each module owns
    # its own buffers via `named_buffers(recurse=False)`, and non-persistent ones
    # are skipped inline against `_non_persistent_buffers_set`.
    for module_name, module in model.named_modules():
        non_persistent = getattr(module, "_non_persistent_buffers_set", ())
        for buffer_name, buf in module.named_buffers(recurse=False):
            if buffer_name in non_persistent:
                continue
            if buffer_name == QZEROS_FORMAT_BUFFER:
                # State-dict transport metadata, not a checkpoint payload: the
                # writer resolves the qzero convention from `config.json`, so
                # emitting a second, possibly stale, label here could only
                # disagree with the words it writes.
                continue
            name = f"{module_name}.{buffer_name}" if module_name else buffer_name
            if include_prefixes is not None and not name.startswith(include_prefixes):
                continue
            if include_names is not None and name not in include_names:
                continue
            if name in state_dict:
                continue
            module_path, leaf = _split_parameter_path(name)
            if getattr(buf, "is_meta", False) or buf.device.type == "meta":
                source = _resolve_offload_entry(
                    offload_root,
                    module_path,
                    leaf,
                    buf.dtype,
                    tuple(buf.shape),
                    index_cache,
                )
                if source is None:
                    raise FileNotFoundError(
                        f"Offloaded buffer '{name}' not found in offload directory '{offload_root}'."
                    )
            else:
                source = _checkpoint_layout_buffer(module, buffer_name, buf)
            state_dict[name] = TensorSource(name=name, torch_dtype=buf.dtype, shape=tuple(buf.shape), source=source)

    return state_dict


def _restore_checkpoint_layout_for_export(model: nn.Module) -> int:
    """Return in-place transformed CPU layers to their checkpoint layout.

    The snapshot is restored explicitly here; ``clear_weight_cache`` only drops
    derived metadata and must keep the live packed buffers authoritative for
    moves and explicit clears. Modules without a snapshot (never transformed,
    or non-CPU backends) are untouched.
    """

    from ..nn_modules.qlinear._fused_train_state import restore_fused_train_state

    restored = 0
    for module in model.modules():
        # A kernel that dropped its checkpoint buffers for a derived cache has
        # to publish them again: `named_buffers` skips `None`, so the manifest
        # would silently omit the quantized weights (#5010).
        materialize = getattr(module, "materialize_checkpoint_layout_for_export", None)
        if callable(materialize) and materialize():
            restored += 1
        if getattr(module, "_fused_train_state", None) is None:
            continue
        if restore_fused_train_state(module):
            clear = getattr(module, "clear_weight_cache", None)
            if callable(clear):
                clear()
            restored += 1
    return restored


def _checkpoint_layout_buffer(
    module: nn.Module,
    buffer_name: str,
    buffer: torch.Tensor,
) -> torch.Tensor:
    """Return the checkpoint-layout payload for one live quantized buffer.

    A kernel that requires the v2 qzero layout keeps logical zero points in
    memory while the checkpoint stores the v1 ``zero - 1`` words. The module
    owns the conversion so every serialization surface (this writer and
    ``state_dict()``) emits the same bytes without mutating the live buffer.
    """

    if buffer_name != "qzeros":
        return buffer
    converter = getattr(module, "checkpoint_layout_qzeros", None)
    if not callable(converter):
        return buffer
    converted = converter(buffer)
    return buffer if converted is None else converted


def get_state_dict_for_save(
    model: nn.Module,
    offload_root: Optional[str] = None,
    include_prefixes: Optional[Tuple[str, ...]] = None,
    include_names: Optional[set[str]] = None,
) -> Dict[str, TensorSource]:
    """
    Filter weight-sharing tensors.
    Referenced from transformers.modeling_utils.PreTrainedModel.save_pretrained.

    See https://github.com/huggingface/transformers/blob/v4.38.2/src/transformers/modeling_utils.py#L2369
    """
    # CPU kernels rewrite ``qweight``/``qzeros``/``scales`` (and widen
    # ``bias``) into their int4pack runtime layout *in place* on the first
    # inference forward. Serializing that layout writes checkpoint-incompatible
    # shapes under the original keys, so every transformed module is first put
    # back to the layout its checkpoint snapshot describes. This mutates only
    # packed runtime views, never a dense weight; the next forward re-runs the
    # same transform.
    _restore_checkpoint_layout_for_export(model)
    if offload_root:
        state_dict = _collect_state_dict_with_offload(
            model,
            offload_root,
            include_prefixes=include_prefixes,
            include_names=include_names,
        )
    else:
        state_dict = collections.OrderedDict()
        for name, param in model.named_parameters():
            if include_prefixes is not None and not name.startswith(include_prefixes):
                continue
            if include_names is not None and name not in include_names:
                continue
            state_dict[name] = TensorSource(name=name, torch_dtype=param.dtype, shape=tuple(param.shape), source=param)
        # Collect persistent buffers in a single module-tree walk, skipping
        # non-persistent buffers inline via `_non_persistent_buffers_set`.
        for module_name, module in model.named_modules():
            non_persistent = getattr(module, "_non_persistent_buffers_set", ())
            for buffer_name, buf in module.named_buffers(recurse=False):
                if buffer_name in non_persistent:
                    continue
                if buffer_name == QZEROS_FORMAT_BUFFER:
                    # See `get_state_dict_for_save`.
                    continue
                name = f"{module_name}.{buffer_name}" if module_name else buffer_name
                if include_prefixes is not None and not name.startswith(include_prefixes):
                    continue
                if include_names is not None and name not in include_names:
                    continue
                if name in state_dict:
                    continue
                state_dict[name] = TensorSource(
                    name=name,
                    torch_dtype=buf.dtype,
                    shape=tuple(buf.shape),
                    source=_checkpoint_layout_buffer(module, buffer_name, buf),
                )

    ptrs = collections.defaultdict(list)
    for name, entry in state_dict.items():
        source = entry.source
        if isinstance(source, OffloadTensorRef):
            key = (
                "offload",
                source.path,
                source.weight_name or name,
                source.data_offsets,
                source.sha256,
            )
        elif isinstance(source, torch.Tensor):
            tensor = source
            if getattr(tensor, "is_meta", False) or tensor.device.type == "meta":
                key = ("meta", id(tensor))
            elif tensor.numel() == 0:
                # Every zero-element tensor reports storage pointer 0, so
                # storage identity cannot distinguish one empty buffer from
                # another. They carry no data to share; keep each named entry
                # so a required empty buffer (e.g. a per-channel QQQ
                # `s_group`) is written instead of being removed as a
                # duplicate (#5126).
                key = ("empty", name)
            else:
                try:
                    # Distinct checkpoint weights may be views into one fused
                    # allocation. Only identical views are duplicate keys.
                    key = ("storage", id_tensor_storage(tensor), tensor.dtype, tensor.storage_offset(),
                           tuple(tensor.shape), tuple(tensor.stride()))
                except Exception:
                    key = ("tensor", id(tensor))
        else:
            key = ("other", id(source))
        ptrs[key].append(name)

    # Only a pair the checkpoint really ties may be collapsed to one tensor.
    # `_tied_weights_keys` is derived from the model config alone, and a
    # composite wrapper can leave its top-level `tie_word_embeddings` at the
    # default `True` while the checkpoint stores a distinct `lm_head` (#4799).
    # The stamped snapshot records what the checkpoint really ties.
    snapshot = tied_weights_keys(model)
    tied_targets = set(snapshot) if snapshot is not None else None

    shared_ptrs = {ptr: names for ptr, names in ptrs.items() if len(names) > 1}
    warn_names = set()
    separated_names = set()
    for names in shared_ptrs.values():
        # Removing the keys which are declared as known duplicates on
        # load. This allows to make sure the name which is kept is consistent.
        if tied_targets is not None:
            found = 0
            for name in sorted(names):
                if name in tied_targets and name in state_dict:
                    found += 1
                    if found < len(names):
                        del state_dict[name]
        elif model._tied_weights_keys is not None:
            found = 0
            for name in sorted(names):
                matches_pattern = any(pcre.compile(pat).search(name) for pat in model._tied_weights_keys)
                if matches_pattern and name in state_dict:
                    found += 1
                    if found < len(names):
                        del state_dict[name]

        # When not all duplicates have been cleaned, still remove those keys, but put a clear warning.
        # If the link between tensors was done at runtime then `from_pretrained` will not get
        # the key back leading to random tensor. A proper warning will be shown
        # during reload (if applicable), but since the file is not necessarily compatible with
        # the config, better show a proper warning.
        found = 0
        for name in names:
            if name in state_dict:
                found += 1
                if found > 1:
                    entry = state_dict[name]
                    if (
                        tied_targets is not None
                        and name not in tied_targets
                        and isinstance(entry.source, torch.Tensor)
                    ):
                        # The checkpoint does not tie this tensor, so it must
                        # not be dropped: give it its own storage and keep it.
                        state_dict[name] = replace(
                            entry, source=entry.source.clone()
                        )
                        separated_names.add(name)
                        continue
                    del state_dict[name]
                    warn_names.add(name)
    if len(warn_names) > 0:
        log.warn.once(
            f"Removed shared tensor {warn_names} while saving. This should be OK, but check by verifying that you don't receive any warning while reloading",
        )
    if len(separated_names) > 0:
        log.warn.once(
            f"Separated shared storage for {separated_names} while saving: the checkpoint does "
            "not tie these tensors, so both are written.",
        )
    return state_dict


def _checkpoint_tensor_keys(
    checkpoint: str | os.PathLike, *, verify_shards: bool = False,
) -> Optional[set[str]]:
    # The checkpoint loader does not return the checkpoint key
    # set. Read only metadata/index keys here so tie_weights() can distinguish
    # tensors that were truly absent from tensors that were loaded separately.
    checkpoint = os.fspath(checkpoint)

    if os.path.isfile(checkpoint):
        if checkpoint.endswith(".json"):
            with open(checkpoint, encoding="utf-8") as f:
                index = json.load(f)
            weight_map = index.get("weight_map", index)
            if isinstance(weight_map, dict):
                if verify_shards:
                    keys = set()
                    for shard in set(weight_map.values()):
                        shard_keys = _checkpoint_tensor_keys(
                            os.path.join(os.path.dirname(checkpoint), shard),
                        )
                        if shard_keys is None:
                            return None
                        keys.update(shard_keys)
                    return keys
                return set(weight_map)
            return None

        if checkpoint.endswith(".safetensors"):
            with safe_open(checkpoint, framework="pt", device="cpu") as handler:
                return set(handler.keys())

        return None

    if not os.path.isdir(checkpoint):
        return None

    safetensors_path = os.path.join(checkpoint, "model.safetensors")
    if os.path.isfile(safetensors_path):
        with safe_open(safetensors_path, framework="pt", device="cpu") as handler:
            return set(handler.keys())

    index_files = [name for name in os.listdir(checkpoint) if name.endswith(".index.json")]
    if len(index_files) != 1:
        return None

    return _checkpoint_tensor_keys(
        os.path.join(checkpoint, index_files[0]), verify_shards=verify_shards,
    )


def _checkpoint_suffix_tensor(module: nn.Module, suffix: str) -> Optional[torch.Tensor]:
    """Resolve one declared checkpoint suffix on a live module.

    A suffix is a dotted path because some kernels keep their payload in a
    submodule (VPTQ's codebooks are ``nn.Embedding`` weights, so
    ``centroids.weight``). ``None`` means this module instance does not own the
    tensor at all: the kernel is conditionally configured without it (an
    AllSpark layer has no ``qzeros``, a VPTQ layer without residuals has no
    ``res_centroids``, a BnB checkpoint without compressed statistics has no
    ``weight_nested_absmax``), so there is nothing for the checkpoint to
    restore and the suffix must not be required.
    """

    target: Any = module
    for part in suffix.split("."):
        if not isinstance(target, nn.Module):
            return None
        child = target._modules.get(part)
        target = child if child is not None else getattr(target, part, None)
        if target is None:
            return None
    return target if isinstance(target, torch.Tensor) else None


def validate_checkpoint_qweights(
    model: nn.Module, checkpoint: str | os.PathLike, format: FORMAT, key_converter=None,
) -> None:
    """Validate required quantized payloads against the checkpoint keys.

    Every quantized kernel declares the checkpoint tensors it cannot rebuild
    (``CHECKPOINT_REQUIRED_BUFFERS``): the packed ``qweight``/``scales``/
    ``qzeros`` for the GPTQ/AWQ/Marlin/BitBLAS/Paro family, ``B``/``s_group``/
    ``s_channel`` for QQQ, ``weight``/``weight_scale_inv`` for FP8,
    ``nf12_packed``/``nf12_escapes``/``nf12_exp_base`` for NF12, ``qweight``
    for GGUF, the quant-state buffers for BitsAndBytes, ``indices`` plus the
    codebooks for VPTQ, ``W_packed``/``W_scales`` for MACaQ, and
    ``trellis``/``suh``/``svh`` plus a codebook for EXL3.

    Without this, a module whose checkpoint tensor was never loaded kept its
    zero-filled placeholder and produced silent NaN output, wrong logits, a
    BnB CUDA illegal-memory-access that poisoned the context, or a device
    mismatch at the first forward. A truncated checkpoint must raise, not
    corrupt the context (#5010, #5218).

    Only a suffix the live module actually owns is required. Kernels declare
    the union of the payload they may store, and conditionally disabled
    buffers (``None`` or absent) are skipped: AllSpark has no ``qzeros``, a
    plain MXFP4 MACaQ layer has no ``BH``/``pre_scale``, a VPTQ layer without
    residuals has no ``res_centroids``. This keeps a kernel from refusing a
    checkpoint that never contained the tensor by design.

    A suffix listed in ``CHECKPOINT_OPTIONAL_EMPTY_BUFFERS`` is not required
    when the live module's buffer is empty: there is no data to restore, and
    per-channel QQQ derives its empty ``s_group`` from ``s_channel`` (#5126),
    NF12 derives an empty escape table, and a symmetric BitBLAS layer has no
    zero points. A non-empty buffer of the same name stays required.

    EXL3 codebook markers must also be declared by the module shell created
    from ``tensor_storage``. A packed tile can have the correct width for a
    different codebook, so losing an undeclared marker can change its decoder.
    """

    checkpoint_keys = _checkpoint_tensor_keys(checkpoint, verify_shards=True)
    if checkpoint_keys is None:
        return
    if callable(key_converter):
        checkpoint_keys = {name for key in checkpoint_keys for name in _converted_safetensors_names(key, key_converter)}

    # A shared quantized module can be saved under any one of its aliases.
    module_keys = collections.defaultdict(set)
    for name, module in model.named_modules(remove_duplicate=False):
        # A kernel may make the payload conditional on its configuration
        # (GPTQ `desc_act` needs `g_idx`), so ask the instance first.
        resolve = getattr(module, "checkpoint_required_buffers", None)
        required = resolve() if callable(resolve) else getattr(module, "CHECKPOINT_REQUIRED_BUFFERS", ())
        if not required:
            continue
        optional_empty = getattr(module, "CHECKPOINT_OPTIONAL_EMPTY_BUFFERS", ())
        for suffix in required:
            # Conditional payload this kernel instance does not own (#5218); the
            # checkpoint keys were already converted to runtime names above.
            tensor = _checkpoint_suffix_tensor(module, suffix)
            if tensor is None:
                continue
            if suffix in optional_empty and tensor.numel() == 0:
                continue
            module_keys[(id(module), suffix)].add(f"{name}.{suffix}" if name else suffix)
    missing = sorted(
        min(keys) for keys in module_keys.values() if not keys & checkpoint_keys
    )
    if missing:
        raise ValueError(
            f"Missing required quantized weights in checkpoint {os.fspath(checkpoint)!r}: "
            + ", ".join(missing)
        )

    if format == FORMAT.EXL3:
        declared_markers = {
            key
            for (_, suffix), keys in module_keys.items()
            if suffix in EXL3_CODEBOOK_MARKERS
            for key in keys
        }
        undeclared_markers = sorted(
            key for key in checkpoint_keys
            if key.rpartition(".")[-1] in EXL3_CODEBOOK_MARKERS and key not in declared_markers
        )
        if undeclared_markers:
            raise ValueError(
                f"EXL3 codebook markers in checkpoint {os.fspath(checkpoint)!r} missing from tensor_storage: "
                + ", ".join(undeclared_markers)
            )


def _matches_ignore_pattern(name: str, pattern) -> bool:
    try:
        return pcre.search(pattern, name) is not None
    except (TypeError, pcre.error):
        return False


def _unmaterialized_checkpoint_parameters(
    model: nn.Module, checkpoint: str | os.PathLike | None,
    key_converter=None,
) -> List[str]:
    """Non-quantized parameters that no checkpoint tensor was loaded into.

    A quantized checkpoint only stores the non-quantized tensors as plain
    dense entries. When a key cannot be mapped back onto the runtime module the
    parameter keeps the ``torch.empty`` storage allocated while the initializers
    were suspended: random values, sometimes NaN/inf, with no warning. Compare
    the checkpoint key set against the live parameters so such a load fails
    loudly instead of returning a model that runs on garbage.
    """

    if checkpoint is None:
        return []
    checkpoint_keys = _checkpoint_tensor_keys(checkpoint, verify_shards=True)
    if checkpoint_keys is None:
        # Pickle checkpoints cannot be inspected without loading them; leave
        # that path to the checkpoint loader's own reporting.
        return []
    if callable(key_converter):
        checkpoint_keys = {name for key in checkpoint_keys for name in _converted_safetensors_names(key, key_converter)}

    loaded_parameter_ids = {
        id(parameter)
        for name, parameter in model.named_parameters(remove_duplicate=False)
        if name in checkpoint_keys
    }

    quantized_prefixes: List[str] = []
    for name, module in model.named_modules():
        if getattr(module, "QUANT_TYPE", None) is not None:
            quantized_prefixes.append(f"{name}." if name else "")

    ignored_patterns = getattr(model, "_keys_to_ignore_on_load_missing", None) or ()

    missing: List[str] = []
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if name in checkpoint_keys:
            continue
        if parameter.is_meta:
            # Meta parameters belong to a lazy shell; its own checks cover them.
            continue
        if id(parameter) in loaded_parameter_ids:
            # Tied to a parameter the checkpoint did populate.
            continue
        if any(name.startswith(prefix) for prefix in quantized_prefixes):
            continue
        if any(_matches_ignore_pattern(name, pattern) for pattern in ignored_patterns):
            continue
        missing.append(name)
    return missing


def _raise_on_unmaterialized_checkpoint_parameters(
    model: nn.Module, checkpoint: str | os.PathLike | None,
    key_converter=None,
) -> None:
    """Raise when a load leaves non-quantized parameters uninitialized."""

    missing = _unmaterialized_checkpoint_parameters(
        model, checkpoint, key_converter=key_converter,
    )
    if not missing:
        return
    preview = ", ".join(missing[:8]) + (", ..." if len(missing) > 8 else "")
    raise RuntimeError(
        "Loader: the checkpoint "
        f"{os.fspath(checkpoint)!r} does not provide tensors for {len(missing)} "
        f"non-quantized parameter(s): {preview}. They would keep the "
        "`torch.empty` storage allocated while weight initialization was "
        "suspended, so inference would run on random (sometimes NaN/inf) "
        "values. This usually means the checkpoint was written in a module "
        "layout the loader cannot map back onto the runtime model; save it in "
        "the source HF layout or load a checkpoint that matches this model."
    )


def _tie_weights_after_checkpoint_load(
    model,
    checkpoint: str | os.PathLike | None,
    *,
    extra_keys: set[str] | frozenset[str] | None = None,
    key_converter=None,
) -> None:
    # Match transformers.from_pretrained(): when both sides of a tied-weight
    # pair are present in the checkpoint, tie_weights(missing_keys=...) checks
    # whether their loaded values are equal and skips tying if they differ.
    # This preserves checkpoints whose config incorrectly advertises tied
    # embeddings while storing a distinct lm_head.
    missing_keys = None
    if checkpoint is not None:
        checkpoint_keys = _checkpoint_tensor_keys(checkpoint)
        if checkpoint_keys is not None:
            if callable(key_converter):
                checkpoint_keys = {name for key in checkpoint_keys for name in _converted_safetensors_names(key, key_converter)}
            if extra_keys:
                # The checkpoint loader may have received a temporary checkpoint without
                # some tensors the loader restored itself; they were present
                # in the source checkpoint, so do not treat them as missing.
                checkpoint_keys |= set(extra_keys)
            missing_keys = set(model.state_dict().keys()) - checkpoint_keys

    # transformers replaces ``PreTrainedModel.tie_weights`` class-wide while
    # another thread is inside its construction window; a tie that runs then is
    # silently skipped and the model keeps a separate, never-populated
    # ``lm_head`` (#5421). The writer excludes every construction window, so
    # the call below always reaches the real method.
    from .torch import model_global_state_lock

    with model_global_state_lock():
        if missing_keys is None:
            model.tie_weights()
            return

        try:
            model.tie_weights(missing_keys=missing_keys)
        except TypeError:
            model.tie_weights()


def _converted_safetensors_names(name: str, key_converter) -> tuple[str, ...]:
    converted = key_converter(name) if callable(key_converter) else name
    return (converted,) if isinstance(converted, str) else converted


# Loader scratch written next to a checkpoint by the copy fallback. Never
# checkpoint content, and never left behind by a clean load (#5584).
_REMAP_TEMP_PREFIX = REMAP_SCRATCH_PREFIX


def _write_safetensors_with_converted_header(
    source_path: str, target_path: str, key_converter, exclude_names=frozenset(),
) -> bool:
    """Copy a safetensors file, rewriting its header keys.

    ``exclude_names`` drops converted tensors from the copy. A safetensors
    data section must be contiguous, so an exclusion rewrites the remaining
    payload with fresh offsets; without one the data section is copied
    verbatim. Returns whether the file changed.
    """
    from datashoal import SafeTensors

    layout = SafeTensors.wire.layout(source_path)
    changed = False
    tensors = {}
    for name, (_, shape, _, _) in layout.wire.tensors.items():
        names = _converted_safetensors_names(name, key_converter)
        changed |= names != (name,)
        if len(names) > 1 and (not shape or shape[0] % len(names)):
            raise ValueError(f"Checkpoint tensor {name!r} cannot be split into {len(names)} equal row groups")
        for i, target in enumerate(names):
            if target in exclude_names:
                changed = True
                continue
            if target in tensors:
                raise ValueError(f"Checkpoint key conversion produced duplicate tensor name: {target}")
            rows = None
            if len(names) > 1:
                step = shape[0] // len(names)
                rows = i * step, (i + 1) * step
            tensors[target] = layout.select(name, rows=rows)
    if changed:
        SafeTensors.save(target_path, tensors, metadata=dict(layout.wire.metadata) if layout.wire.metadata is not None else None)
    return changed


def _remap_safetensors_index(
    checkpoint: str, key_converter, exclude_names=frozenset(), scratch_dir=None,
) -> Optional[str]:
    """Rewrite a sharded safetensors index and its shard headers into a temporary directory."""
    with open(checkpoint, encoding="utf-8") as handle:
        index = json.load(handle)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return None

    checkpoint_dir = os.path.dirname(checkpoint)
    shard_names = sorted(set(weight_map.values()))
    shard_paths = {name: os.path.join(checkpoint_dir, name) for name in shard_names}
    if not all(
        os.path.isfile(path) and path.endswith(".safetensors")
        for path in shard_paths.values()
    ):
        # A non-safetensors shard cannot be rewritten in place; leave the
        # checkpoint untouched so the caller keeps the previous behaviour.
        return None

    converted_weight_map = {}
    changed = False
    for name, shard in weight_map.items():
        names = _converted_safetensors_names(name, key_converter)
        changed |= names != (name,)
        for converted_name in names:
            if converted_name in exclude_names:
                changed = True
                continue
            if converted_name in converted_weight_map:
                raise ValueError(f"Checkpoint key conversion produced duplicate tensor name: {converted_name}")
            converted_weight_map[converted_name] = shard
    if not changed:
        return None

    try:
        remap_dir = tempfile.mkdtemp(
            prefix=_REMAP_TEMP_PREFIX, dir=_remap_temp_dir(checkpoint, scratch_dir)
        )
    except OSError:
        remap_dir = tempfile.mkdtemp(prefix=_REMAP_TEMP_PREFIX)
    try:
        target_names = {}
        used_shards = set(converted_weight_map.values())
        for shard_name in shard_names:
            if shard_name not in used_shards:
                # Every tensor in this shard was excluded. The checkpoint loader reads
                # the shard set from the rewritten index, so skip the copy.
                continue
            # Keep relative subdirectories, but never let a malformed index
            # escape the temporary directory.
            normalized = os.path.normpath(shard_name)
            if os.path.isabs(normalized) or normalized.startswith(".."):
                normalized = os.path.basename(normalized)
            target_names[shard_name] = normalized
            target_path = os.path.join(remap_dir, normalized)
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            if not _write_safetensors_with_converted_header(
                shard_paths[shard_name], target_path, key_converter, exclude_names,
            ):
                shutil.copyfile(shard_paths[shard_name], target_path)

        converted_index = dict(index)
        converted_index["weight_map"] = {
            name: target_names[shard] for name, shard in converted_weight_map.items()
        }
        converted_path = os.path.join(remap_dir, os.path.basename(checkpoint))
        with open(converted_path, "w", encoding="utf-8") as handle:
            json.dump(converted_index, handle)
        return converted_path
    except BaseException:
        shutil.rmtree(remap_dir, ignore_errors=True)
        raise


def _cleanup_remapped_checkpoint(checkpoint: Optional[str]) -> None:
    if not checkpoint:
        return
    checkpoint = os.fspath(checkpoint)
    parent = os.path.dirname(checkpoint)
    if (
        os.path.basename(checkpoint).endswith(".index.json")
        and os.path.basename(parent).startswith(_REMAP_TEMP_PREFIX)
    ):
        shutil.rmtree(parent, ignore_errors=True)
        return
    try:
        os.unlink(checkpoint)
    except OSError:
        # Best-effort cleanup: do not mask the original exception if temp file removal fails.
        pass


# Loader scratch for the legacy-layout key-remap copy fallback. It must never
# live in a checkpoint directory: a loader killed mid-copy leaves a zero-byte
# ``gptqmodel-key-remap-*.safetensors`` behind, and users upload that
# directory to the Hub.
_LOADER_SCRATCH_DIRNAME = "gptqmodel-loader"


def _loader_scratch_root() -> Optional[str]:
    """Return the writable process-wide loader scratch root, or None."""

    from .cache import gptqmodel_cache_dir

    root = os.path.join(os.fspath(gptqmodel_cache_dir()), _LOADER_SCRATCH_DIRNAME)
    try:
        os.makedirs(root, exist_ok=True)
    except OSError:
        return None
    return root if os.access(root, os.W_OK) else None


def _remap_temp_dir(checkpoint: str, scratch_dir: Optional[str] = None) -> Optional[str]:
    """Return the scratch directory for a key-remap copy.

    Never returns the checkpoint's own directory. The previous choice kept a
    large legacy-layout copy on the checkpoint's filesystem, but it also put
    loader scratch inside a user checkpoint: a load killed before its cleanup
    left a zero-byte ``gptqmodel-key-remap-*.safetensors`` that was then
    published with the checkpoint. Prefer the caller's offload directory when
    one exists, otherwise the process-wide loader temp root.
    """

    if scratch_dir:
        try:
            os.makedirs(scratch_dir, exist_ok=True)
            if os.access(scratch_dir, os.W_OK):
                return os.fspath(scratch_dir)
        except OSError:
            pass
    return _loader_scratch_root()


def _remap_safetensors_checkpoint_keys(
    checkpoint: str | os.PathLike, key_converter, exclude_names=frozenset(), scratch_dir=None,
) -> Optional[str]:
    checkpoint = os.fspath(checkpoint)
    if not callable(key_converter) and not exclude_names:
        return None
    if os.path.isdir(checkpoint):
        if not exclude_names:
            return None
        # Mirror the checkpoint loader's file resolution. A pickle checkpoint cannot be
        # rewritten here, so leave it to the previous load path.
        if os.path.isfile(os.path.join(checkpoint, "pytorch_model.bin")):
            return None
        safetensors_path = os.path.join(checkpoint, "model.safetensors")
        if os.path.isfile(safetensors_path):
            checkpoint = safetensors_path
        else:
            indexes = [
                name for name in os.listdir(checkpoint) if name.endswith(".index.json")
            ]
            if len(indexes) != 1:
                return None
            checkpoint = os.path.join(checkpoint, indexes[0])
    if not os.path.isfile(checkpoint):
        return None
    if checkpoint.endswith(".index.json"):
        return _remap_safetensors_index(
            checkpoint, key_converter, exclude_names, scratch_dir=scratch_dir
        )
    if not checkpoint.endswith(".safetensors"):
        return None

    try:
        descriptor, converted_path = tempfile.mkstemp(
            prefix=_REMAP_TEMP_PREFIX,
            suffix=".safetensors",
            dir=_remap_temp_dir(checkpoint, scratch_dir),
        )
    except OSError:
        descriptor, converted_path = tempfile.mkstemp(
            prefix=_REMAP_TEMP_PREFIX, suffix=".safetensors"
        )
    os.close(descriptor)
    try:
        if not _write_safetensors_with_converted_header(
            checkpoint, converted_path, key_converter, exclude_names,
        ):
            os.unlink(converted_path)
            return None
    except BaseException:
        try:
            os.unlink(converted_path)
        except OSError:
            # Best-effort cleanup: do not mask the original exception if temp file removal fails.
            pass
        raise
    return converted_path


def _checkpoint_tensor_headers(checkpoint) -> Dict[str, Tuple[Tuple[int, ...], str]]:
    """Read each tensor's stored shape and safetensors dtype name from its header.

    Accepts a safetensors file, directory, or index and never materializes a
    payload. The loader reads the headers once per load: data-dependent quant
    buffers (``VARIABLE_SHAPE_BUFFERS``) and legacy ``qzeros`` are sized from
    the shapes before the checkpoint loader assigns them, and a re-save publishes the
    dtype the checkpoint actually stores, not the dtype the export shell
    happened to allocate.
    """

    if checkpoint is None:
        return {}
    path = os.fspath(checkpoint)
    if isinstance(path, bytes):
        path = path.decode()
    files: List[str] = []
    if os.path.isdir(path):
        files = [
            os.path.join(path, name)
            for name in os.listdir(path)
            if name.endswith(".safetensors")
        ]
    elif path.endswith(".index.json"):
        try:
            with open(path, encoding="utf-8") as handle:
                weight_map = json.load(handle).get("weight_map", {})
        except (OSError, ValueError):
            return {}
        base = os.path.dirname(path)
        files = sorted({os.path.join(base, name) for name in weight_map.values()})
    elif path.endswith(".safetensors"):
        files = [path]

    headers: Dict[str, Tuple[Tuple[int, ...], str]] = {}
    for file in files:
        try:
            with safe_open(file, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    tensor = handle.get_slice(key)
                    headers[key] = (tuple(tensor.get_shape()), tensor.get_dtype())
        except Exception:
            # A malformed or non-safetensors shard is the checkpoint loader's
            # to report; header discovery is best effort.
            continue
    return headers


def _prepare_variable_quant_buffers(model, headers, key_converter=None) -> None:
    """Resize each declared ``VARIABLE_SHAPE_BUFFERS`` buffer to its stored shape.

    The checkpoint loader assigns these tensors directly (it does not call
    `_load_from_state_dict`), so they must be sized before the load.
    """

    declared = {
        name
        for module in model.modules()
        for name in getattr(module, "VARIABLE_SHAPE_BUFFERS", ())
    }
    if not declared:
        return
    for key, (shape, _dtype) in headers.items():
        _module_path, dot, buffer_name = key.rpartition(".")
        if not dot or buffer_name not in declared:
            continue
        runtime_key = key_converter(key) if callable(key_converter) else key
        if not isinstance(runtime_key, str):
            continue
        module_name = runtime_key[: -len(dot + buffer_name)]
        try:
            module = model.get_submodule(module_name)
        except AttributeError:
            continue
        if buffer_name not in getattr(module, "VARIABLE_SHAPE_BUFFERS", ()):
            continue
        current = getattr(module, buffer_name, None)
        if not isinstance(current, torch.Tensor) or tuple(current.shape) == shape:
            continue
        dtype = current.dtype
        module.register_buffer(buffer_name, torch.empty(shape, dtype=dtype, device=current.device))


def _prepare_legacy_qzeros_buffers(model, headers, key_converter=None) -> None:
    """Size a legacy floor-width ``qzeros`` buffer for the loader's direct copy.

    The checkpoint loader assigns buffers with ``set_module_tensor_to_device`` and never
    calls ``_load_from_state_dict``, so the module buffer must match the
    checkpoint shape before the load. :func:`_finalize_legacy_qzeros` restores
    the current width after the copy. Asymmetric checkpoints never stored the
    truncated tail, so they are rejected here with an explicit error.
    """

    for key, (shape, _dtype) in headers.items():
        if not key.endswith(".qzeros"):
            continue
        runtime_key = key_converter(key) if callable(key_converter) else key
        if not isinstance(runtime_key, str):
            continue
        module_name = runtime_key[: -len(".qzeros")]
        try:
            module = model.get_submodule(module_name)
        except AttributeError:
            continue
        if not isinstance(module, GPTQQuantLinear):
            continue
        current = getattr(module, "qzeros", None)
        if not isinstance(current, torch.Tensor) or current.dim() != 2:
            continue
        expected_shape = tuple(current.shape)
        if tuple(shape) == expected_shape:
            continue
        if expected_shape != qzeros_standard_shape(
            module.in_features,
            module.out_features,
            module.group_size,
            module.bits,
            module.pack_dtype_bits,
        ):
            # The module holds a kernel-private runtime qzeros layout (for
            # example TorchAten/TorchFused int4pack affine offsets), so the
            # packed-width translation below does not describe it. That
            # kernel's load path converts the checkpoint words itself.
            continue
        legacy_cols = legacy_qzeros_columns(module.out_features, module.bits)
        if legacy_cols == expected_shape[1]:
            # 32-aligned projection: the legacy and current widths agree.
            continue
        if tuple(shape) != (expected_shape[0], legacy_cols):
            # Not the legacy layout. Leave the generic shape error to the checkpoint loader.
            continue
        if not getattr(module, "sym", False):
            raise ValueError(
                f"{type(module).__name__}: checkpoint uses the legacy pre-#2983 GPTQ "
                f"qzeros layout (shape {tuple(shape)} instead of {expected_shape}). "
                "Asymmetric (sym=False) checkpoints never stored the truncated tail zero "
                "points, so the missing words cannot be recovered. Re-quantize with a "
                "current GPT-QModel release, or load a sym=True checkpoint."
            )
        if module.bits not in (2, 4, 8) or getattr(module, "planar", False):
            raise ValueError(
                f"{type(module).__name__}: checkpoint uses the legacy pre-#2983 GPTQ "
                f"qzeros layout (shape {tuple(shape)} instead of {expected_shape}), which "
                f"cannot be padded for bits={module.bits}, planar={getattr(module, 'planar', False)}. "
                "Re-quantize with a current GPT-QModel release."
            )
        if getattr(module, "_legacy_qzeros_expected_shape", None) is not None:
            continue
        module._legacy_qzeros_expected_shape = expected_shape
        module.register_buffer(
            "qzeros",
            torch.empty(shape, dtype=current.dtype, device=current.device),
        )


def _finalize_legacy_qzeros(model) -> None:
    """Pad legacy floor-width ``qzeros`` back to the current packed width."""

    for module in model.modules():
        expected_shape = getattr(module, "_legacy_qzeros_expected_shape", None)
        if expected_shape is None:
            continue
        qzeros = getattr(module, "qzeros", None)
        if not isinstance(qzeros, torch.Tensor):
            raise RuntimeError(
                f"{type(module).__name__}: legacy GPTQ qzeros buffer disappeared during load."
            )
        if qzeros.device.type == "meta":
            raise RuntimeError(
                f"{type(module).__name__}: legacy GPTQ qzeros cannot be padded on a "
                "meta/offloaded layer. Load it on a resident device map: this layer "
                "must not be offloaded."
            )
        legacy_cols = legacy_qzeros_columns(module.out_features, module.bits)
        if tuple(qzeros.shape) != (expected_shape[0], legacy_cols):
            raise RuntimeError(
                f"{type(module).__name__}: legacy GPTQ qzeros loaded with shape "
                f"{tuple(qzeros.shape)} instead of {(expected_shape[0], legacy_cols)}."
            )
        checkpoint_format = checkpoint_qzeros_layout(
            getattr(module, "_checkpoint_format_on_disk", None)
        )
        if checkpoint_format is None:
            checkpoint_format = checkpoint_qzeros_layout(getattr(module, "format", None))
        if checkpoint_format is None:
            checkpoint_format = 1
        word = qzeros_symmetric_word(
            module.bits,
            module.pack_dtype_bits,
            stored=checkpoint_format == 1,
        )
        signed_word = qzeros_word_for_dtype(word, qzeros.dtype)
        if qzeros.numel() and not bool((qzeros == signed_word).all()):
            raise ValueError(
                f"{type(module).__name__}: legacy GPTQ qzeros at {tuple(qzeros.shape)} are "
                "not the symmetric zero point. The truncated tail cannot be reconstructed; "
                "re-quantize with a current GPT-QModel release."
            )
        missing = expected_shape[1] - legacy_cols
        padding = torch.full(
            (qzeros.shape[0], missing),
            signed_word,
            dtype=qzeros.dtype,
            device=qzeros.device,
        )
        module.register_buffer("qzeros", torch.cat((qzeros, padding), dim=1))
        del module._legacy_qzeros_expected_shape


def _checkpoint_runtime_to_source_keys(
    checkpoint, key_converter,
) -> Optional[dict[str, str]]:
    """Map runtime tensor names to the names stored in the source checkpoint.

    The caller may hand the checkpoint loader a temporary checkpoint whose keys were
    converted. Buffers restored from the source checkpoint still need the
    original names, so read the header keys and apply the converter once.
    """

    if not callable(key_converter):
        return None
    keys = _checkpoint_tensor_keys(checkpoint, verify_shards=True)
    if keys is None:
        return None
    mapping: dict[str, str] = {}
    for key in keys:
        runtime = key_converter(key)
        if not isinstance(runtime, str):
            # Tensor slices are available only in the converted checkpoint.
            continue
        existing = mapping.get(runtime)
        if existing is not None and existing != key:
            raise ValueError(
                "Checkpoint key conversion produced duplicate tensor name: "
                f"{runtime}"
            )
        mapping[runtime] = key
    return mapping


def _placement_target(placement, name: str, *, include_disk: bool = False):
    """Storage device a placement assigns to one tensor name.

    ``None`` when there is no placement or no rule covers ``name`` (the caller
    keeps the slot's device), or when the tensor is disk-offloaded; with
    ``include_disk=True`` a disk target returns the ``"disk"`` marker so the
    buffer-restore path can tell an intentional disk offload from a slot that
    was never materialized. Always a ``torch.device`` otherwise (#4964).
    """

    if placement is None:
        return None
    try:
        target = placement.resolve(name)
    except PlacementError:
        return None
    if target.on_disk:
        return "disk" if include_disk else None
    return torch.device(target.storage)


def _restore_checkpoint_buffers(
    model, checkpoint, dtypes: dict[str, torch.dtype | None],
    *, exact_source_names: set[str] | frozenset[str] = frozenset(),
    name_map: dict[str, str] | None = None,
    placement: "Placement | None" = None,
    offload_dir: str | os.PathLike | None = None,
) -> None:
    """Restore buffers and dense parameters after the checkpoint loader casts.

    ``None`` keeps the source dtype. Dense parameters are restored by the
    export shell, an explicit native FP32 policy, or their module's
    ``CHECKPOINT_EXACT_DTYPE_PARAMETERS`` declaration. Other dense parameters
    keep the requested model dtype.

    ``name_map`` maps a runtime tensor name to the name stored in the
    checkpoint. It lets the restore read from the original checkpoint when
    the checkpoint loader was given a temporary, key-converted copy.

    ``placement`` places a tensor that the checkpoint loader never saw (packed FP8
    weights removed from its checkpoint) on the device the placement assigns.
    Intentionally disk-offloaded slots stay meta; their payload and offload
    index are updated together instead of materializing them in the model.
    """
    names = set(dtypes)
    offload_index = {}
    source_name = (lambda name: name_map.get(name, name)) if name_map else (lambda name: name)

    def mapped_device(name: str, *, include_disk: bool = False):
        return _placement_target(placement, name, include_disk=include_disk)

    checkpoint = os.fspath(checkpoint)
    if os.path.isdir(checkpoint):
        # Same resolution as ``WeightLoader`` (``weight_loader.checkpoint_files``),
        # so the second read comes from the checkpoint that populated the rest of
        # the model: safetensors only, never a pickle file.
        candidate = os.path.join(checkpoint, "model.safetensors")
        if os.path.isfile(candidate):
            checkpoint = candidate
        else:
            indexes = [name for name in os.listdir(checkpoint) if name.endswith(".safetensors.index.json")]
            if len(indexes) != 1:
                raise ValueError(f"Cannot resolve checkpoint for buffer restoration: {checkpoint}")
            checkpoint = os.path.join(checkpoint, indexes[0])

    if checkpoint.endswith(".index.json"):
        with open(checkpoint, encoding="utf-8") as handle:
            weight_map = json.load(handle)["weight_map"]
        files: dict[str, dict[str, str]] = {}
        for name in names:
            source = source_name(name)
            shard = weight_map.get(source)
            if shard is not None:
                files.setdefault(
                    os.path.join(os.path.dirname(checkpoint), shard), {}
                )[source] = name
    else:
        files = {checkpoint: {source_name(name): name for name in names}}

    restored: set[str] = set()

    def restore_one(name: str, value: torch.Tensor) -> None:
        module_name, _, tensor_name = name.rpartition(".")
        module = model.get_submodule(module_name) if module_name else model
        current = module._buffers.get(tensor_name)
        parameter = module._parameters.get(tensor_name)
        if current is None and parameter is None:
            raise RuntimeError(f"Cannot restore checkpoint tensor {name!r}: missing model slot")
        slot = current if current is not None else parameter
        if not isinstance(slot, torch.Tensor) or tuple(slot.shape) != tuple(value.shape):
            raise RuntimeError(f"Cannot restore checkpoint tensor {name!r}: missing or mismatched model slot")
        disk_offloaded = slot.device.type == "meta" and mapped_device(name, include_disk=True) == "disk"
        if slot.device.type == "meta" and not (disk_offloaded and offload_dir is not None):
            raise RuntimeError(f"Cannot restore checkpoint tensor {name!r} on a meta device")
        if name in exact_source_names and value.dtype != dtypes[name]:
            raise RuntimeError(
                f"Checkpoint tensor {name!r} must have packed dtype {dtypes[name]}, got {value.dtype}"
            )
        target_dtype = dtypes[name]
        if disk_offloaded:
            from ..weight_loader import offload_weight, set_module_tensor_to_device

            restored_value = to_cpu(value, dtype=target_dtype)
            offload_weight(restored_value, name, offload_dir, index=offload_index)
            set_module_tensor_to_device(model, name, "meta", dtype=restored_value.dtype)
            restored.add(name)
            return
        target_device = slot.device
        if name in exact_source_names:
            mapped = mapped_device(name)
            if mapped is not None:
                target_device = mapped
        restored_value = value.to(
            device=target_device, dtype=value.dtype if target_dtype is None else target_dtype
        )
        if parameter is not None:
            # Keep the Parameter object so tied weights stay tied.
            parameter.data = restored_value
        else:
            module._buffers[tensor_name] = restored_value
        restored.add(name)

    from ..weight_loader import UnsafeCheckpointError

    for path, selected in files.items():
        if not path.endswith(".safetensors"):
            raise UnsafeCheckpointError(f"{path}: checkpoint restores read safetensors only.")
        with safe_open(path, framework="pt", device="cpu") as handle:
            available = set(handle.keys())
            for source in sorted(set(selected) & available):
                restore_one(selected[source], handle.get_tensor(source))

    missing = names - restored
    if missing:
        raise RuntimeError(
            "Cannot restore checkpoint tensors missing from checkpoint: "
            + ", ".join(sorted(missing))
        )
    if offload_index:
        from ..weight_loader import save_offload_index

        # The checkpoint loader merges these entries with unrelated offloaded tensors.
        save_offload_index(offload_index, offload_dir)


def _load_narrowed(checkpoint_dtype: torch.dtype, loaded_dtype: torch.dtype) -> bool:
    """Whether loading ``checkpoint_dtype`` values as ``loaded_dtype`` can round them.

    A load that widens (for example ``keep_in_fp32_modules`` placing a BF16
    tensor in FP32) keeps every value; only a narrowing or cross-format cast
    needs the checkpoint tensor restored.
    """

    if checkpoint_dtype == loaded_dtype:
        return False
    try:
        return torch.promote_types(checkpoint_dtype, loaded_dtype) != loaded_dtype
    except RuntimeError:
        # PyTorch does not promote float8 types; treat the cast as lossy.
        return True


def _restore_fp32_checkpoint_buffers(model, checkpoint, names: set[str]) -> None:
    """Restore FP32 buffers narrowed by the loader's BF16 cast."""
    _restore_checkpoint_buffers(model, checkpoint, dict.fromkeys(names, torch.float32))


def _native_fp32_checkpoint_names(model, dtype) -> set[str]:
    """Resolve Transformers' dtype policy on registered, unquantized slots.

    Transformers uses regex search after replacing ``*`` with ``.*``. Reuse
    its compiler: segment equality, substring checks and escaped globs each
    change real native policies. Quantized modules retain their own packed
    storage/buffer ABI even when a broad native pattern covers their names.
    """
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.removeprefix("torch."), None)
    patterns = []
    if dtype == torch.float16:
        patterns.extend(getattr(model, "_keep_in_fp32_modules", None) or ())
    if dtype in (torch.float16, torch.bfloat16):
        patterns.extend(getattr(model, "_keep_in_fp32_modules_strict", None) or ())
    if not patterns:
        return set()
    try:
        policy, _, _ = build_glob_alternation(patterns)
    except (pcre.error, TypeError, ValueError) as error:
        raise ValueError("Cannot resolve invalid native FP32 dtype policy") from error
    names = set()
    quantized_prefixes = set()
    for prefix, module in model.named_modules():
        parts = prefix.split(".")
        if quantized_prefixes and any(".".join(parts[:end]) in quantized_prefixes for end in range(len(parts) + 1)):
            continue
        if isinstance(module, BaseQuantLinear) or getattr(module, "MODEL_DTYPE_BUFFERS", None) is not None:
            quantized_prefixes.add(prefix)
            continue
        slots = dict(module._parameters)
        slots.update({name: value for name, value in module._buffers.items()
                      if name not in module._non_persistent_buffers_set})
        for name, tensor in slots.items():
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(tensor, torch.Tensor) and tensor.is_floating_point() and policy.search(full_name):
                names.add(full_name)
    return names

def _safetensors_shard_files(checkpoint) -> Optional[List[str]]:
    """Return the safetensors shards of ``checkpoint``, or ``None``.

    The resolution mirrors ``WeightLoader.load``: a pickle
    checkpoint or an ambiguous index is left to the copy path. The returned
    paths are the source shards, whose headers still use the checkpoint's
    (possibly legacy) key layout.
    """

    path = os.fspath(checkpoint)
    if os.path.isdir(path):
        if os.path.isfile(os.path.join(path, "pytorch_model.bin")):
            return None
        single = os.path.join(path, "model.safetensors")
        if os.path.isfile(single):
            return [single]
        indexes = [name for name in os.listdir(path) if name.endswith(".index.json")]
        if len(indexes) != 1:
            return None
        path = os.path.join(path, indexes[0])
    if path.endswith(".index.json"):
        try:
            with open(path, encoding="utf-8") as handle:
                weight_map = json.load(handle).get("weight_map")
        except (OSError, ValueError):
            return None
        if not isinstance(weight_map, dict) or not weight_map:
            return None
        base = os.path.dirname(path)
        files = sorted({os.path.join(base, name) for name in weight_map.values()})
        if not all(
            os.path.isfile(file) and file.endswith(".safetensors")
            for file in files
        ):
            return None
        return files
    if path.endswith(".safetensors") and os.path.isfile(path):
        return [path]
    return None


def _load_key_converted_safetensors(
    model,
    checkpoint,
    key_converter,
    *,
    exclude_names=frozenset(),
    placement,
    dtype,
    keep_in_fp32_modules,
    strict: bool,
) -> bool:
    """Load a safetensors checkpoint under runtime names without copying it.

    A legacy-layout checkpoint only differs in its header keys. Instead of
    rewriting every shard into a temporary file (a full checkpoint copy), read
    each tensor with ``safe_open`` and place it with
    ``weight_loader.set_module_tensor_to_device``, so device placement and dtype casting stay
    the same. The caller ties weights afterwards, as it does for the copy path.

    ``exclude_names`` are runtime names the caller loads itself (for example
    packed FP8 weights restored from the source checkpoint). They are neither
    read nor placed here, and their absence still counts as a header change:
    the copy path used to be entered only to hide them from the checkpoint loader.

    Returns ``False`` when the checkpoint needs the copy path (pickle, disk
    offload, bitsandbytes SCB metadata, a shape/name mismatch, ...). The caller
    then falls back to ``_remap_safetensors_checkpoint_keys``. The function
    only returns ``False`` before it mutates the model.
    """

    if not callable(key_converter):
        return False
    if placement is None:
        # In-place loads (no placement) keep the copy path.
        return False
    if placement.needs_offload_dir:
        return False
    shards = _safetensors_shard_files(checkpoint)
    if not shards:
        return False
    if isinstance(dtype, str):
        resolved_dtype = getattr(torch, dtype.replace("torch.", ""), None)
        if resolved_dtype is None:
            return False
        dtype = resolved_dtype

    model_state = model.state_dict()
    model_keys = set(model_state.keys())
    seen: set[str] = set()
    plan: List[Tuple[str, str, str]] = []
    unexpected: List[str] = []
    changed = False
    for shard in shards:
        try:
            with safe_open(shard, framework="pt", device="cpu") as handle:
                metadata = handle.metadata()
                if metadata is not None and metadata.get("format") not in (None, "pt"):
                    return False
                keys = list(handle.keys())
                # BitsAndBytes stores `weight`/`SCB` pairs; keep them on the
                # generic copy path.
                if any("SCB" in key for key in keys):
                    return False
                for source_name in keys:
                    runtime_name = key_converter(source_name)
                    if not isinstance(runtime_name, str):
                        # Fused tensors need new per-slice shapes and offsets.
                        return False
                    if runtime_name in exclude_names:
                        # The caller reads this tensor from the source
                        # checkpoint. Skipping it is still a header change.
                        changed = True
                        continue
                    changed |= runtime_name != source_name
                    if runtime_name in seen:
                        raise ValueError(
                            "Checkpoint key conversion produced duplicate tensor name: "
                            f"{runtime_name}"
                        )
                    seen.add(runtime_name)
                    if runtime_name not in model_keys:
                        unexpected.append(runtime_name)
                        if strict:
                            return False
                        continue
                    shape = tuple(handle.get_slice(source_name).get_shape())
                    if tuple(model_state[runtime_name].shape) != shape:
                        return False
                    plan.append((shard, source_name, runtime_name))
        except (OSError, ValueError):
            return False
    if not changed or not plan:
        # No header key changes: let the checkpoint loader load the source checkpoint
        # exactly as before.
        return False

    def _param_device(name: str):
        try:
            return placement.resolve(name).storage
        except PlacementError:
            return None

    placed: List[Tuple[str, str, str, object]] = []
    for shard, source_name, runtime_name in plan:
        param_device = _param_device(runtime_name)
        if param_device is None:
            return False
        placed.append((shard, source_name, runtime_name, param_device))

    # This loader does not retie: `_tie_weights_after_checkpoint_load`
    # runs right after this call and ties with `missing_keys`, which keeps a
    # checkpoint that stores a deliberately distinct `lm_head` untied.
    from ..weight_loader import set_module_tensor_to_device, validate_checkpoint_dtype

    by_shard: Dict[str, List[Tuple[str, str, object]]] = {}
    for shard, source_name, runtime_name, param_device in placed:
        by_shard.setdefault(shard, []).append(
            (source_name, runtime_name, param_device)
        )
    for shard, entries in by_shard.items():
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for source_name, runtime_name, param_device in entries:
                value = handle.get_tensor(source_name)
                # MOSS stores its triangular boolean mask as bytes in some checkpoints.
                if (
                    runtime_name.endswith(".self_attn.causal_mask")
                    and getattr(model.config, "model_type", None) == "moss"
                    and value.dtype == torch.uint8
                    and model_state[runtime_name].dtype == torch.bool
                ):
                    value = value.bool()
                validate_checkpoint_dtype(
                    runtime_name,
                    source_name,
                    shard,
                    value.dtype,
                    model_state[runtime_name].dtype,
                )
                new_dtype = dtype
                if dtype is not None and torch.is_floating_point(value):
                    if keep_in_fp32_modules is not None and dtype == torch.float16:
                        for key in keep_in_fp32_modules:
                            if ((key in runtime_name and key + "." in runtime_name)
                                    or key == runtime_name):
                                new_dtype = torch.float32
                                break
                set_module_tensor_to_device(
                    model,
                    runtime_name,
                    param_device,
                    value=value,
                    dtype=new_dtype,
                )
    if unexpected:
        log.warn(
            "Loader: %d checkpoint tensor(s) were not used by the model: %s",
            len(unexpected),
            unexpected[:8],
        )
    return True


def _load_dtype_is_half(dtype) -> bool:
    """True for fp16/bf16 loads (dtype objects or their string spellings)."""

    return dtype in (torch.float16, torch.bfloat16) or str(dtype) in {
        "torch.float16",
        "torch.bfloat16",
        "float16",
        "bfloat16",
    }


def _load_with_weight_loader(
    model, src, *, placement, dtype, offload_dir, offload_buffers, keep_in_fp32_modules, strict,
):
    """One checkpoint load: placed by ``placement``, or into the existing slots without one."""

    if placement is None:
        report = load_into_existing(model, src, strict=strict)
    else:
        report = WeightLoader(
            placement,
            dtype=dtype,
            keep_in_fp32=keep_in_fp32_modules or (),
            offload_dir=os.fspath(offload_dir) if offload_dir is not None else None,
            offload_buffers=offload_buffers,
            strict=strict,
        ).load(model, src)
    if report.unexpected and not strict:
        log.warn(
            "Loader: %d checkpoint tensor(s) were not used by %s: %s",
            len(report.unexpected),
            model.__class__.__name__,
            report.unexpected[:8],
        )
    return report


def load_weights(
    model,
    *,
    src,
    placement: "Placement | None" = None,
    dtype=None,
    offload_dir: str | os.PathLike | None = None,
    offload_buffers: bool = False,
    keep_in_fp32_modules=None,
    strict: bool = False,
    key_converter=None,
    fp32_bf16_buffer_names=(),
    keep_in_fp32_strict_modules=(),
    packed_fp8_buffer_dtypes=None,
    restore_checkpoint_buffer_dtypes: bool = False,
):
    """Load ``src`` into ``model`` with :class:`WeightLoader`, then tie weights.

    ``placement`` is a :class:`Placement` (bound to ``model`` here if it is a
    policy). Without one every tensor is copied onto the device and dtype its
    model slot already has. ``offload_dir`` holds ``disk>`` tensors (buffers too
    with ``offload_buffers``).
    """

    if placement is not None and not isinstance(placement, Placement):
        raise TypeError(f"`placement` must be a Placement, got {type(placement).__name__}.")
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.replace("torch.", ""))
    native_fp32_names = _native_fp32_checkpoint_names(model, dtype)
    fp32_bf16_buffer_names = set(fp32_bf16_buffer_names or ())
    keep_in_fp32_strict_modules = list(keep_in_fp32_strict_modules or ())
    packed_fp8_buffer_dtypes = dict(packed_fp8_buffer_dtypes or {})
    restore_checkpoint_buffer_dtypes = bool(restore_checkpoint_buffer_dtypes)
    fp8_weight_names = set(packed_fp8_buffer_dtypes)
    if placement is not None:
        entries = placement_entries(model, placement.bind(model, dtype=dtype))
        # `_tie_weights_after_checkpoint_load` below delegates to
        # `tie_weights(missing_keys=...)`, which compares the two sides of a
        # tied pair with `torch.equal` when the checkpoint stores both copies
        # (AutoAWQ, GPTQModel <= 1.x). A placement that splits the pair across
        # devices makes that comparison raise, so give each pair one target
        # before the load -- the same rule `simple_dispatch_model` applies to the
        # hooks (#4943, #4866). The model is not tied yet at this point, so the
        # pairs come from its declared mapping, which is also what
        # `tie_weights` iterates.
        tied_groups = [
            [target, source]
            for target, source in _declared_tied_weights_keys(model).items()
        ]
        tied_groups.extend(find_tied_parameters(model))
        _keep_tied_groups_on_one_device(entries, tied_groups)
        placement = Placement(entries)
    converted_checkpoint = None
    restore_checkpoint = src
    restore_name_map = None
    lazy_loaded = False
    # One header read serves the qzeros and variable-buffer sizing and the
    # dtype restore below; a key-converted temporary copy is read once more.
    headers = _checkpoint_tensor_headers(src)
    if src is not None:
        # The checkpoint loader copies buffers directly, and the lazy key-converted path
        # also checks the model buffer's shape before placing a tensor. Size a
        # legacy floor-width qzeros buffer first, then restore the current
        # width after the copy.
        _prepare_legacy_qzeros_buffers(model, headers, key_converter=key_converter)
        _prepare_variable_quant_buffers(model, headers, key_converter=key_converter)
    if src is not None and (callable(key_converter) or fp8_weight_names):
        # Rename the header keys lazily instead of copying every shard
        # (issues #4959, #5584). A legacy-layout VL checkpoint can be many
        # GiB, and the copy was ~80% of its load time. A block-FP8
        # checkpoint entered the copy path only to hide its packed weights
        # from the checkpoint loader, so skip those keys here and let the packed-FP8
        # restore read them from the source checkpoint. A checkpoint whose
        # layout already matches needs no converter; exclusions still make
        # the header differ, so use the identity converter for them.
        lazy_loaded = _load_key_converted_safetensors(
            model,
            src,
            key_converter or (lambda name: name),
            exclude_names=fp8_weight_names,
            placement=placement,
            dtype=dtype,
            keep_in_fp32_modules=keep_in_fp32_modules,
            strict=strict,
        )
        if lazy_loaded:
            # The source checkpoint keeps the legacy names, so the dtype and
            # buffer restore passes read it through this runtime -> source map.
            restore_checkpoint = src
            restore_name_map = _checkpoint_runtime_to_source_keys(
                src, key_converter,
            )
        else:
            converted_checkpoint = _remap_safetensors_checkpoint_keys(
                src, key_converter, fp8_weight_names, scratch_dir=offload_dir,
            )
            if converted_checkpoint is not None:
                if fp8_weight_names:
                    # Packed FP8 weights are absent from the temporary checkpoint:
                    # The checkpoint loader would cast them to the model dtype
                    # before the packed-FP8 restore put the packed bytes back. Read them from the source checkpoint
                    # instead, and use the same source for every other restored
                    # buffer so key conversion is applied only once.
                    restore_checkpoint = src
                    if callable(key_converter):
                        restore_name_map = _checkpoint_runtime_to_source_keys(
                            src, key_converter,
                        )
                else:
                    restore_checkpoint = converted_checkpoint
    load_checkpoint = converted_checkpoint or src
    try:
        load_headers = (
            headers if converted_checkpoint is None
            else _checkpoint_tensor_headers(converted_checkpoint)
        )
        if converted_checkpoint is not None:
            # A materialized converter can introduce buffers not present in
            # the source inventory, so size those from its resulting header.
            _prepare_variable_quant_buffers(model, load_headers)
        if not lazy_loaded:
            _load_with_weight_loader(
                model,
                load_checkpoint,
                placement=placement,
                dtype=dtype,
                offload_dir=offload_dir,
                offload_buffers=offload_buffers,
                keep_in_fp32_modules=keep_in_fp32_modules,
                strict=strict,
            )
        _finalize_legacy_qzeros(model)
        restore_dtypes = dict(packed_fp8_buffer_dtypes)
        if str(dtype) in {"torch.bfloat16", "bfloat16"}:
            restore_dtypes.update(dict.fromkeys(fp32_bf16_buffer_names, torch.float32))
        # Restore from the checkpoint, not the already narrowed model tensor.
        # The checkpoint loader ignores BF16 keep rules and cannot match native suffix /
        # regex policies such as ERNIE's `gate.weight` under FP16 either.
        restore_dtypes.update(dict.fromkeys(native_fp32_names, torch.float32))
        # The checkpoint loader casts every floating buffer to the requested model dtype.
        # A quantized module's buffers (scales, QQQ `s_group`/`s_channel`,
        # EXL3 sign vectors, ...) are quantization state, not activation
        # operands: narrowing them changes the dequantized weight (#4458).
        # Restore each one the load narrowed, except the activation-side
        # buffers the module declares in `MODEL_DTYPE_BUFFERS`. The re-save
        # shell (`restore_checkpoint_buffer_dtypes`) republishes every
        # floating buffer at exactly its stored dtype instead (#4379).
        safe_name_to_dtype = {
            safe_name: dtype for dtype, (safe_name, _size) in _DTYPE_SAFE_MAP.items()
        }
        checkpoint_dtypes = {
            key: safe_name_to_dtype[safe_name]
            for key, (_shape, safe_name) in load_headers.items()
            if safe_name in safe_name_to_dtype
        }
        if lazy_loaded and restore_name_map:
            # The source shards still carry the legacy names; map the stored
            # dtypes onto the runtime names the model restores (#4959).
            checkpoint_dtypes = {
                runtime: checkpoint_dtypes[source]
                for runtime, source in restore_name_map.items()
                if source in checkpoint_dtypes
            }
        # transformers pins `_keep_in_fp32_modules_strict` tensors to fp32 for
        # every half dtype (5.x rule). The checkpoint loader only honors
        # `keep_in_fp32_modules` for fp16, so a bf16 reload narrowed the
        # DeepSeek-V3 / GLM-4.x router bias and the ERNIE router weight,
        # silently re-routing 11-36% of tokens per layer (#5151). Restore them
        # from the checkpoint at their stored dtype.
        if keep_in_fp32_strict_modules and _load_dtype_is_half(dtype):
            for name in keep_in_fp32_strict_modules:
                if checkpoint_dtypes.get(name) == torch.float32:
                    restore_dtypes[name] = torch.float32
        for name, module in model.named_modules():
            model_dtype_buffers = getattr(module, "MODEL_DTYPE_BUFFERS", None)
            exact_dtype_parameters = getattr(
                module, "CHECKPOINT_EXACT_DTYPE_PARAMETERS", (),
            )
            if (
                model_dtype_buffers is None
                and not restore_checkpoint_buffer_dtypes
                and not exact_dtype_parameters
            ):
                continue
            prefix = f"{name}." if name else ""
            exact_dtype_buffers = getattr(module, "CHECKPOINT_EXACT_DTYPE_BUFFERS", ())
            for buffer_name, current in module._buffers.items():
                full_name = f"{prefix}{buffer_name}"
                checkpoint_dtype = checkpoint_dtypes.get(full_name)
                if (
                    checkpoint_dtype is None
                    or full_name in restore_dtypes
                    or not isinstance(current, torch.Tensor)
                    or not current.is_floating_point()
                    or buffer_name in module._non_persistent_buffers_set
                ):
                    continue
                if restore_checkpoint_buffer_dtypes or buffer_name in exact_dtype_buffers:
                    restore = current.dtype != checkpoint_dtype
                else:
                    restore = model_dtype_buffers is not None and buffer_name not in model_dtype_buffers and _load_narrowed(
                        checkpoint_dtype, current.dtype
                    )
                if restore:
                    restore_dtypes[full_name] = None
            if restore_checkpoint_buffer_dtypes or exact_dtype_parameters:
                # Dense parameters (norms, embeddings, unquantized heads and
                # projections) are allocated in the export shell's model dtype
                # too. With ``dtype=None`` the checkpoint loader copies a checkpoint
                # tensor into that slot, so a mixed-dtype checkpoint was
                # narrowed on re-save (#4466). The normal load path passes an
                # explicit model dtype and must keep casting them, except the
                # storage parameters a module declares in
                # `CHECKPOINT_EXACT_DTYPE_PARAMETERS`: those are kernel state
                # (packed expert payload scales, global scales) and keep the
                # checkpoint dtype like `CHECKPOINT_EXACT_DTYPE_BUFFERS`.
                for parameter_name, current in module._parameters.items():
                    full_name = f"{prefix}{parameter_name}"
                    checkpoint_dtype = checkpoint_dtypes.get(full_name)
                    if (
                        checkpoint_dtype is None
                        or full_name in restore_dtypes
                        or not isinstance(current, torch.Tensor)
                        or current.dtype == checkpoint_dtype
                    ):
                        continue
                    if parameter_name not in exact_dtype_parameters:
                        if not restore_checkpoint_buffer_dtypes:
                            continue
                        if not current.is_floating_point():
                            continue
                    restore_dtypes[full_name] = None
        # BitsAndBytes keeps its 4-bit quant metadata in state buffers whose
        # dtype is part of the kernel contract: the floating state tables must
        # stay FP32 and the packed map/QuantState bytes must stay byte-exact.
        # The checkpoint loader casts floating buffers to the model dtype for every load
        # dtype (fp16 included), which makes the first M=1 `gemm_4bit` call
        # reject a non-FP32 absmax. Restore them from the checkpoint instead.
        if any(
            getattr(module, "QUANT_TYPE", None) == "bitsandbytes"
            and getattr(module, "is_4bit", False)
            for module in model.modules()
        ):
            from ..nn_modules.qlinear.bitsandbytes import (
                _BITSANDBYTES_4BIT_STATE_BUFFER_NAMES,
            )

            for name, module in model.named_modules():
                if getattr(module, "QUANT_TYPE", None) != "bitsandbytes":
                    continue
                if not getattr(module, "is_4bit", False):
                    continue
                prefix = f"{name}." if name else ""
                for buffer_name in _BITSANDBYTES_4BIT_STATE_BUFFER_NAMES:
                    if isinstance(module._buffers.get(buffer_name), torch.Tensor):
                        restore_dtypes[f"{prefix}{buffer_name}"] = None
        if restore_dtypes:
            _restore_checkpoint_buffers(
                model, restore_checkpoint, restore_dtypes,
                exact_source_names=set(packed_fp8_buffer_dtypes),
                name_map=restore_name_map,
                placement=placement,
                offload_dir=offload_dir,
            )
        _tie_weights_after_checkpoint_load(
            model,
            load_checkpoint,
            extra_keys=fp8_weight_names if converted_checkpoint is not None else None,
            key_converter=key_converter if lazy_loaded else None,
        )
        _raise_on_unmaterialized_checkpoint_parameters(
            model,
            load_checkpoint,
            key_converter=key_converter if lazy_loaded else None,
        )
    finally:
        _cleanup_remapped_checkpoint(converted_checkpoint)
        # Checkpoint staging (accelerator reads, offload restores) can go
        # through pinned host memory. The staging copies are dead by now, but
        # PyTorch keeps their blocks cached for the life of the process.
        release_pinned_host_cache()


# 32MB read/write i/o buffer
_STREAM_BUFFER_SIZE = 32 * 1024 * 1024
_STREAM_BUFFER = memoryview(bytearray(_STREAM_BUFFER_SIZE))
_STREAM_BUFFER_LOCK = threading.Lock()

def _copy_file_stream(
    src_path: str,
    dst_fh,
    length: int,
    *,
    offset: int = 0,
    expected_sha256: str | None = None,
) -> None:
    if expected_sha256 is not None and (
        len(expected_sha256) != 64
        or any(char not in "0123456789abcdef" for char in expected_sha256)
    ):
        raise ValueError(f"Invalid source tensor SHA-256 for {src_path}")
    digest = hashlib.sha256() if expected_sha256 is not None else None
    with ctx(open(src_path, "rb", buffering=0), _STREAM_BUFFER_LOCK) as (src, _):
        if offset:
            src.seek(offset)
        remaining = length
        while remaining > 0:
            chunk_size = min(_STREAM_BUFFER_SIZE, remaining)
            read = src.readinto(_STREAM_BUFFER[:chunk_size])
            if not read:
                raise IOError(f"Unexpected EOF while copying from {src_path}")
            dst_fh.write(_STREAM_BUFFER[:read])
            if digest is not None:
                digest.update(_STREAM_BUFFER[:read])
            remaining -= read
    if digest is not None and digest.hexdigest() != expected_sha256:
        raise IOError(f"Source tensor content digest differs for {src_path}")


def _write_tensor_bytes(out, tensor: torch.Tensor) -> None:
    # Write the exact storage payload. The raw uint8 view covers bfloat16 and
    # float8, which have no direct NumPy bridge, and needs no NumPy at all.
    _owner, buffer = tensor_buffer(tensor)
    out.write(buffer)


def _safetensors_header(entries: List[TensorSource], metadata: Dict[str, str]):
    from datashoal import SafeTensors

    return SafeTensors.wire.encode_header(
        ((entry.name, _torch_dtype_to_safetensors(entry.torch_dtype), entry.shape, entry.num_bytes)
         for entry in entries),
        metadata=metadata or None,
    )


class _Sha256Writer:
    def __init__(self) -> None:
        self.digest = hashlib.sha256()

    def write(self, payload) -> int:
        self.digest.update(payload)
        return len(payload)


def _tensor_payload_sha256(entry: TensorSource) -> str | None:
    source = entry.source
    if isinstance(source, OffloadTensorRef):
        digest = source.sha256
        if digest is not None:
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                return None
            return digest

        # Older offload indexes do not carry per-tensor digests. Comparing the
        # completed shard against the exact current source bytes is equivalent
        # to rewriting it from those bytes, without paying the second write.
        if source.format == "dat":
            offset = source.data_offsets[0] if source.data_offsets is not None else 0
            writer = _Sha256Writer()
            _copy_file_stream(source.path, writer, entry.num_bytes, offset=offset)
            return writer.digest.hexdigest()
        if source.format == "safetensors" and source.data_offsets is not None:
            start, end = source.data_offsets
            if end - start != entry.num_bytes:
                return None
            writer = _Sha256Writer()
            _copy_file_stream(source.path, writer, entry.num_bytes, offset=start)
            return writer.digest.hexdigest()
        if source.format == "safetensors":
            with safe_open(source.path, framework="pt", device="cpu") as handler:
                tensor = handler.get_tensor(source.weight_name or entry.name)
            writer = _Sha256Writer()
            _write_tensor_bytes(writer, tensor.to(source.torch_dtype))
            return writer.digest.hexdigest()
        return None

    writer = _Sha256Writer()
    _write_tensor_bytes(writer, source.detach())
    return writer.digest.hexdigest()


def _existing_shard_matches(
    path: str, entries: List[TensorSource], metadata: Dict[str, str]
) -> bool:
    if not os.path.isfile(path) or os.path.islink(path):
        return False
    expected_header_bytes, payload_size = _safetensors_header(entries, metadata)
    expected_size = 8 + len(expected_header_bytes) + payload_size
    try:
        if os.path.getsize(path) != expected_size:
            return False
        with ctx(open(path, "rb", buffering=0), _STREAM_BUFFER_LOCK) as (source, _):
            raw_header_size = source.read(8)
            if len(raw_header_size) != 8:
                return False
            header_size = struct.unpack("<Q", raw_header_size)[0]
            if header_size != len(expected_header_bytes):
                return False
            if source.read(header_size) != expected_header_bytes:
                return False

        expected_digests = [_tensor_payload_sha256(entry) for entry in entries]
        if any(digest is None for digest in expected_digests):
            return False

        with ctx(open(path, "rb", buffering=0), _STREAM_BUFFER_LOCK) as (source, _):
            source.seek(8 + len(expected_header_bytes))
            for entry, expected_sha256 in zip(entries, expected_digests):
                digest = hashlib.sha256()
                remaining = entry.num_bytes
                while remaining > 0:
                    chunk_size = min(_STREAM_BUFFER_SIZE, remaining)
                    read = source.readinto(_STREAM_BUFFER[:chunk_size])
                    if not read:
                        return False
                    digest.update(_STREAM_BUFFER[:read])
                    remaining -= read
                if digest.hexdigest() != expected_sha256:
                    return False
            return source.read(1) == b""
    except (OSError, TypeError, ValueError, struct.error):
        return False


@contextmanager
def _atomic_shard_path(path: str):
    """Stage a shard beside its destination and publish it only on success."""
    directory = os.path.dirname(os.path.abspath(path))
    try:
        existing_mode = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        existing_mode = None

    # os.open applies the process umask to a new file without changing it.
    # O_EXCL and a random name keep the temporary private to this export.
    for _ in range(10):
        temporary = os.path.join(
            directory, f".{os.path.basename(path)}.{secrets.token_hex(16)}.tmp"
        )
        try:
            descriptor = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o666 if existing_mode is None else 0o600,
            )
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(f"Could not create a temporary shard beside {path}")

    try:
        if existing_mode is not None:
            os.chmod(temporary, existing_mode)
        os.close(descriptor)
        descriptor = None
        yield temporary
        os.replace(temporary, path)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def _atomic_shard_file(path: str):
    """Keep the current shard and any mapped source tensors alive until commit."""
    with _atomic_shard_path(path) as temporary:
        with open(temporary, "wb") as handle:
            yield handle


def _write_shard_file(path: str, entries: List[TensorSource], metadata: Dict[str, str]) -> int:
    header_bytes, _ = _safetensors_header(entries, metadata)

    with _atomic_shard_file(path) as out:
        out.write(struct.pack("<Q", len(header_bytes)))
        out.write(header_bytes)

        for entry in entries:
            source = entry.source
            if isinstance(source, OffloadTensorRef):
                if source.format == "dat":
                    # print("offload tensor io buffered transfer DAT")
                    start = 0
                    if source.data_offsets is not None:
                        start = source.data_offsets[0]
                    _copy_file_stream(
                        source.path,
                        out,
                        entry.num_bytes,
                        offset=start,
                        expected_sha256=source.sha256,
                    )
                elif source.format == "safetensors" and source.data_offsets is not None:
                    # print("offload tensor io buffered transfer SAFETENSOR stream")
                    start, end = source.data_offsets
                    _copy_file_stream(
                        source.path,
                        out,
                        end - start,
                        offset=start,
                        expected_sha256=source.sha256,
                    )
                else:
                    # print("offload tensor slow tensor read")
                    with safe_open(source.path, framework="pt", device="cpu") as handler:
                        tensor = handler.get_tensor(source.weight_name or entry.name)
                    tensor = tensor.to(source.torch_dtype)
                    _write_tensor_bytes(out, tensor)
            else:
                tensor = source.detach()
                _write_tensor_bytes(out, tensor)
                del tensor

        file_size = out.tell()

    return file_size


def _plan_shards(entries: List[TensorSource], max_shard_size: Optional[int]) -> List[List[TensorSource]]:
    if not max_shard_size or max_shard_size <= 0:
        return [entries]

    shards: List[List[TensorSource]] = []
    current: List[TensorSource] = []
    current_size = 0

    for entry in entries:
        size = entry.num_bytes
        if size > max_shard_size:
            if current:
                shards.append(current)
                current = []
                current_size = 0
            shards.append([entry])
            continue
        if current_size + size > max_shard_size and current:
            shards.append(current)
            current = []
            current_size = 0
        current.append(entry)
        current_size += size

    if current:
        shards.append(current)

    return shards


def _path_is_within(path: str, root: str) -> bool:
    """Whether ``path`` resolves to ``root`` or a descendant, symlinks included."""

    roots = {os.path.abspath(root), os.path.realpath(root)}
    candidates = {os.path.abspath(path), os.path.realpath(path)}
    for root_path in roots:
        for candidate in candidates:
            try:
                if os.path.commonpath((root_path, candidate)) == root_path:
                    return True
            except ValueError:
                # Paths on different Windows drives cannot overlap.
                continue
    return False


def _validate_offload_sources_outside_save_dir(
    state_dict: Dict[str, TensorSource],
    save_dir: str,
    *,
    models=(),
    offload_root: Optional[str] = None,
) -> None:
    """Keep source artifacts out of the export directory we may rewrite or clean."""
    save_roots = (os.path.abspath(save_dir), os.path.realpath(save_dir))
    for entry in state_dict.values():
        source = entry.source
        if not isinstance(source, OffloadTensorRef):
            continue
        source_paths = (os.path.abspath(source.path), os.path.realpath(source.path))
        for save_root, source_path in zip(save_roots, source_paths):
            try:
                if os.path.commonpath((save_root, source_path)) == save_root:
                    break
            except ValueError:  # Paths on different Windows drives cannot overlap.
                continue
        else:
            continue
        raise ValueError(
            f"Offloaded tensor '{entry.name}' references '{source.path}' inside "
            f"the export directory '{save_dir}'; choose a different save_dir "
            "so shard writes and cleanup cannot destroy the source."
        )

    if offload_root is not None and _path_is_within(offload_root, save_dir):
        raise ValueError(
            f"Quantization offload root '{offload_root}' is inside the export "
            f"directory '{save_dir}'; choose a save directory outside the "
            "offload root so publishing the checkpoint cannot duplicate or "
            "remove the live offload files."
        )

    # In-session file-backed modules map a run file rather than exposing an
    # ``OffloadTensorRef`` in the state dict. Their backing files must also
    # stay outside the directory the writer rewrites.
    from ..weight_loader.filebacked import FILE_BACKED_ATTR

    seen = set()
    for model in models:
        if model is None or id(model) in seen:
            continue
        seen.add(id(model))
        for module_name, module in model.named_modules():
            backed = getattr(module, FILE_BACKED_ATTR, None)
            if not isinstance(backed, str) or backed == "source":
                continue
            if _path_is_within(backed, save_dir):
                raise ValueError(
                    f"Module '{module_name or '<root>'}' is file-backed by "
                    f"'{backed}' inside the export directory '{save_dir}'; "
                    "choose a save directory outside the live offload root so "
                    "publishing the checkpoint cannot duplicate or remove it."
                )


def _physical_shard_identity(path: str) -> Optional[tuple[int, int, int, int]]:
    """Recognize unchanged files across generation authentication and staging."""
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def streaming_state_dict_to_shards(
    state_dict: Dict[str, TensorSource],
    dst: str,
    *,
    meta: Dict[str, str],
    limit: Optional[int],
    stem: str = "model",
    staging_dir: Optional[str] = None,
    authenticated_shards: Optional[Dict[str, tuple[tuple[str, ...], tuple[int, int, int, int]]]] = None,
) -> Tuple[List[str], Dict[str, str], int]:
    """Write one flat group using the byte limit resolved by the layout planner."""
    _validate_offload_sources_outside_save_dir(state_dict, dst)
    entries = list(state_dict.values())
    shards = _plan_shards(entries, limit)
    num_shards = len(shards)
    filenames: List[str] = []
    tensor_to_filename: Dict[str, str] = {}
    total_size = 0

    for idx, shard_entries in enumerate(shards, start=1):
        if num_shards == 1:
            filename = f"{stem}.safetensors"
        else:
            filename = f"{stem}-{idx:05d}-of-{num_shards:05d}.safetensors"

        path = os.path.abspath(os.path.join(dst, filename))
        authenticated = authenticated_shards is not None and authenticated_shards.get(path) == (
            tuple(entry.name for entry in shard_entries), _physical_shard_identity(path),
        )
        if authenticated or _existing_shard_matches(path, shard_entries, meta):
            log.info(f"Reusing authenticated safetensors shard: {filename}")
        else:
            write_path = path if staging_dir is None else os.path.join(staging_dir, filename)
            if staging_dir is not None:
                os.makedirs(staging_dir, exist_ok=True)
            _write_shard_file(write_path, shard_entries, meta)
        # Hugging Face's index describes the tensor payload, not the on-disk
        # file size. The latter includes the safetensors header and padding and
        # made `metadata.total_size` disagree with every other writer.
        total_size += sum(entry.num_bytes for entry in shard_entries)
        filenames.append(filename)
        for entry in shard_entries:
            tensor_to_filename[entry.name] = filename

    return filenames, tensor_to_filename, total_size


def find_config_seq_len(config_dict, target_keys):
    for k, v in config_dict.items():
        if k in target_keys:
            return v
        if isinstance(v, dict):
            found = find_config_seq_len(v, target_keys)
            if found is not None:
                return found
    return None


#: Config keys that declare a model's maximum sequence length, in the order
#: calibration resolves them. Multimodal wrappers nest the text decoder's
#: config, so resolution recurses through mappings (#5085).
POSITION_LIMIT_CONFIG_KEYS = (
    "max_position_embeddings",
    "max_sequence_length",
    "max_seq_len",
    "n_positions",
    "seq_length",
)


def resolve_position_limit(config: Any) -> Optional[int]:
    """Return the sequence length limit ``config`` declares, or ``None``.

    A model's declared limit is the longest sequence it promises to run.
    Calibration rows are already truncated to it, but a packed replay can be
    longer than any single row, so callers that build a synthetic sequence must
    respect the same bound (#5085). Non-positive and non-integer values are
    ignored, and nested decoder configs are searched when the wrapper does not
    declare the limit itself.
    """

    if config is None:
        return None
    as_dict = getattr(config, "to_dict", None)
    if callable(as_dict):
        try:
            config = as_dict()
        except Exception:
            pass
    for key in POSITION_LIMIT_CONFIG_KEYS:
        value = config.get(key) if isinstance(config, dict) else getattr(config, key, None)
        if value is None:
            continue
        try:
            limit = int(value)
        except (TypeError, ValueError):
            continue
        if limit > 0:
            return limit
    if isinstance(config, dict):
        for value in config.values():
            if isinstance(value, dict):
                limit = resolve_position_limit(value)
                if limit is not None:
                    return limit
    return None


def untie_word_embeddings(model: nn.Module) -> nn.Module:
    """Clone a tied output head so embedding endpoints can be quantized independently."""
    if not getattr(model.config, "tie_word_embeddings", False):
        return model

    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    if input_embeddings is None or output_embeddings is None:
        raise ValueError("Cannot untie word embeddings without both input and output embedding modules.")

    model.config.tie_word_embeddings = False
    new_head = nn.Linear(
        input_embeddings.weight.shape[1],
        input_embeddings.weight.shape[0],
        bias=getattr(output_embeddings, "bias", None) is not None,
        device=input_embeddings.weight.device,
        dtype=input_embeddings.weight.dtype,
    )
    new_head.weight.data.copy_(input_embeddings.weight.data)
    if new_head.bias is not None and output_embeddings.bias is not None:
        new_head.bias.data.copy_(output_embeddings.bias.data)
    # The output head may own a place in the loader's CPU-offload cycle. This
    # swap runs before install_quant_module(), so without moving the hook the
    # first offloaded layer would keep chaining to the detached dense head and
    # the live replacement would never be onloaded (#6348 follow-up).
    if output_embeddings is not input_embeddings:
        _transfer_cpu_offload_hook(model, output_embeddings, new_head)
    model.set_output_embeddings(new_head)
    snapshot_materialized_tied_weights(model)
    return model


def check_module_quantized_in_keys(keys, module_name: str) -> bool:
    return any(
        key.startswith(module_name + ".")
        and (".qweight" in key or ".qzeros" in key or ".scales" in key)
        for key in keys
    )


def is_embeddings_module_quantized(
    model_dir: str,
    input_embed_name: Optional[str],
    output_embed_name: Optional[str],
    *,
    key_converter: Callable[[str], str] | None = None,
) -> Tuple[bool, bool]:
    input_quantized = False
    output_quantized = False

    def inspect_keys(keys) -> Tuple[bool, bool]:
        direct_input = bool(input_embed_name and check_module_quantized_in_keys(keys, input_embed_name))
        direct_output = bool(output_embed_name and check_module_quantized_in_keys(keys, output_embed_name))
        find_input = input_embed_name is not None and not direct_input
        find_output = output_embed_name is not None and not direct_output
        if key_converter is None or not (find_input or find_output):
            return direct_input, direct_output

        # The shell still owns dense embedding weights. Translate packed
        # owners using its existing weight slots before building packed slots.
        translated = {
            key_converter(key.removesuffix(".qweight") + ".weight")
            for key in keys
            if key.endswith(".qweight")
        }
        return (
            direct_input or (find_input and f"{input_embed_name}.weight" in translated),
            direct_output or (find_output and f"{output_embed_name}.weight" in translated),
        )

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as handle:
            index = json.load(handle)
        return inspect_keys(index.get("weight_map", {}).keys())

    safetensor_files = [
        os.path.join(model_dir, filename)
        for filename in os.listdir(model_dir)
        # A loader killed mid-copy can leave a partial
        # `gptqmodel-key-remap-*.safetensors` in the checkpoint directory.
        # It is loader scratch, never checkpoint content: reading it either
        # warns about a truncated header or poisons the detection with
        # another process's half-written key set (#5584).
        if filename.endswith(".safetensors")
        and not filename.startswith(_REMAP_TEMP_PREFIX)
    ]
    for safefile in safetensor_files:
        try:
            with safe_open(safefile, framework="pt") as handle:
                found_input, found_output = inspect_keys(handle.keys())
                input_quantized = input_quantized or found_input
                output_quantized = output_quantized or found_output
                if input_quantized and output_quantized:
                    break
        except Exception as exc:
            log.warn(f"Failed to inspect {safefile}: {exc}")

    return input_quantized, output_quantized


def has_any_attr(obj, names):
    return any(hasattr(obj, name) for name in names)


def find_moe_routing_modules(model):
    modules = []
    for module in model.modules():
        if has_any_attr(module, MOE_TOPK_FIELD_NAMES) and _get_local_expert_count(module):
            modules.append(module)
    return modules


def _get_local_expert_count(module: nn.Module) -> Optional[int]:
    """Return the expert cardinality owned by one router module.

    Native routers expose ``routed_experts``. Other routers may use ``num_experts``.  K2 Horizon's
    MoVA value router instead owns an ``nn.ModuleList`` called ``v_experts``;
    deriving its local count is important because the model also contains a
    separate 100-expert MLP router.
    """
    for name in MOE_NUM_EXPERTS_FIELD_NAMES:
        value = getattr(module, name, None)
        if isinstance(value, int) and value > 0:
            return value

    experts = getattr(module, "v_experts", None)
    if experts is not None:
        try:
            count = len(experts)
        except TypeError:
            count = 0
        if count > 0:
            return count
    return None


def _install_phimoe_topk_override(router: nn.Module) -> None:
    """Make ``PhimoeTopKRouter`` honour a changed ``top_k``.

    Transformers 5.22 passes ``top_k`` into ``sparsemixer``, but that function
    always selects exactly two experts (the argmax and the argmax of the
    remainder).  Writing ``router.top_k`` alone is therefore a silent no-op.
    Keep the native sparse-mixer path for the model's configured value, and
    only replace the forward when the override actually changes it.
    """

    if getattr(router, "_gptqmodel_phimoe_topk_aware", False):
        return

    native_top_k = getattr(router, "top_k", None)
    if not isinstance(native_top_k, int):
        return

    original_forward = router.forward

    def forward_with_topk(hidden_states):
        if getattr(router, "top_k", None) == native_top_k:
            return original_forward(hidden_states)

        input_jitter_noise = getattr(router, "input_jitter_noise", 0.0)
        if router.training and input_jitter_noise > 0:
            hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(
                1.0 - input_jitter_noise, 1.0 + input_jitter_noise
            )

        router_logits = nn.Linear.forward(router, hidden_states)
        top_k = int(router.top_k)
        num_experts = getattr(router, "num_experts", None)
        if isinstance(num_experts, int) and num_experts > 0:
            top_k = min(top_k, num_experts)
        top_k = max(1, top_k)
        routing_weights = torch.softmax(router_logits, dim=-1)
        topk_weights, topk_indices = torch.topk(routing_weights, top_k, dim=-1)
        return router_logits, topk_weights, topk_indices

    router.forward = forward_with_topk
    router._gptqmodel_phimoe_topk_aware = True


def set_moe_topk(model: nn.Module, new_topk: int) -> MoETopKState:
    routers = find_moe_routing_modules(model)
    state: MoETopKState = []
    for r in routers:
        local_count = _get_local_expert_count(r)
        if local_count is None:
            continue
        if r.__class__.__name__ == "PhimoeTopKRouter":
            _install_phimoe_topk_override(r)
        for name in MOE_TOPK_FIELD_NAMES:
            if hasattr(r, name):
                old = getattr(r, name)
                assert isinstance(old, int)
                state.append((r, name, old))
                # A global override is resolved independently for every
                # router.  In particular, an override of 100 means all 100
                # MLP experts but only the 64 local MoVA value experts.
                setattr(r, name, min(new_topk, local_count))
                break
    return state


def restore_moe_topk(state: MoETopKState):
    for module, name, old in state:
        if hasattr(module, name):
            setattr(module, name, old)
