# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Module tensor primitives: enumerate, place, tie and build-on-meta."""

from __future__ import annotations

import contextlib
from typing import Dict, Iterator, List, Optional, Set, Tuple, Union

import torch
from torch import nn

from .device import DeviceLike, normalize_device


__all__ = [
    "find_tied_parameters",
    "get_max_layer_size",
    "get_non_persistent_buffers",
    "init_empty_weights",
    "init_on_device",
    "named_module_tensors",
    "recursive_getattr",
    "retie_parameters",
    "set_module_tensor_to_device",
]

_INTEGRAL_DTYPE_PREFIXES = ("torch.uint", "torch.int", "torch.bool")
# Tensor subclasses that own their own ``to``; wrapping them in their class
# constructor again would drop their quantization state.
_SELF_PLACING_PARAM_CLASSES = frozenset({"AffineQuantizedTensor", "QTensor", "QBitsTensor"})


def recursive_getattr(obj, attr: str):
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def get_non_persistent_buffers(module: nn.Module, recurse: bool = False, fqns: bool = False) -> Set[str]:
    """Names of ``module``'s non-persistent buffers (optionally recursive)."""

    names = set(module._non_persistent_buffers_set)
    if recurse:
        for prefix, submodule in module.named_modules():
            if fqns:
                names |= {f"{prefix}.{name}" if prefix else name for name in submodule._non_persistent_buffers_set}
            else:
                names |= set(submodule._non_persistent_buffers_set)
    return names


def named_module_tensors(
    module: nn.Module,
    include_buffers: bool = True,
    recurse: bool = False,
    remove_non_persistent: bool = False,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor)`` for parameters, then (optionally) buffers."""

    yield from module.named_parameters(recurse=recurse)
    if not include_buffers:
        return
    skip = get_non_persistent_buffers(module, recurse=recurse) if remove_non_persistent else set()
    for name, buffer in module.named_buffers(recurse=recurse):
        if name not in skip:
            yield name, buffer


def _is_integral(dtype: torch.dtype) -> bool:
    return str(dtype).startswith(_INTEGRAL_DTYPE_PREFIXES)


def set_module_tensor_to_device(
    module: nn.Module,
    tensor_name: str,
    device: DeviceLike,
    value: Optional[torch.Tensor] = None,
    dtype: Optional[Union[str, torch.dtype]] = None,
    tied_params_map: Optional[Dict[int, Dict[torch.device, torch.Tensor]]] = None,
    non_blocking: bool = False,
) -> None:
    """Place ``module.<tensor_name>`` on ``device``, optionally replacing its value.

    * ``value`` must match the current shape. It is cast to ``dtype`` (floating
      values only) or, when ``dtype`` is ``None``, to the current tensor dtype.
    * A meta tensor can only leave ``meta`` with a ``value``.
    * ``tied_params_map`` maps a source ``data_ptr`` to the copy already placed
      on each device, so tied weights share one materialized tensor per device.
    * The device cache is never emptied.
    """

    if "." in tensor_name:
        *path, tensor_name = tensor_name.split(".")
        for part in path:
            child = getattr(module, part)
            if child is None:
                raise ValueError(f"{module} has no attribute {part}.")
            module = child
    if tensor_name not in module._parameters and tensor_name not in module._buffers:
        raise ValueError(f"{module} does not have a parameter or a buffer named {tensor_name}.")

    is_buffer = tensor_name in module._buffers
    old_value = getattr(module, tensor_name)
    device = normalize_device(device)
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.replace("torch.", ""))

    if tied_params_map is not None:
        for source in (value, old_value):
            if source is None:
                continue
            placed = tied_params_map.get(source.data_ptr())
            if placed is not None and device in placed:
                module._parameters[tensor_name] = placed[device]
                return

    if old_value.device.type == "meta" and device != torch.device("meta") and value is None:
        raise ValueError(f"{tensor_name} is on the meta device, a `value` is required to place it on {device}.")

    param = module._parameters.get(tensor_name) if not is_buffer else None
    if value is not None:
        if tuple(old_value.shape) != tuple(value.shape):
            raise ValueError(
                f'Trying to set a tensor of shape {tuple(value.shape)} in "{tensor_name}" '
                f"(which has shape {tuple(old_value.shape)}), this looks incorrect."
            )
        if dtype is None:
            value = value.to(old_value.dtype, non_blocking=non_blocking)
        elif not _is_integral(value.dtype):
            value = value.to(dtype, non_blocking=non_blocking)

    with torch.no_grad():
        if value is None:
            new_value = old_value.to(device, non_blocking=non_blocking)
            if dtype is not None and device == torch.device("meta") and not _is_integral(old_value.dtype):
                new_value = new_value.to(dtype, non_blocking=non_blocking)
        elif isinstance(value, torch.Tensor):
            new_value = value.to(device, non_blocking=non_blocking)
        else:
            new_value = torch.tensor(value, device=device)

        if is_buffer:
            module._buffers[tensor_name] = new_value
        elif value is not None or new_value is not old_value:
            current = module._parameters[tensor_name]
            param_cls = type(current)
            is_hf_initialized = getattr(current, "_is_hf_initialized", None)
            if param_cls.__name__ in _SELF_PLACING_PARAM_CLASSES or "torchao" in getattr(param_cls, "__module__", ""):
                placed = new_value
            else:
                # Always a fresh wrapper: reusing a caller's Parameter object
                # would alias two modules and read as a weight tie.
                placed = param_cls(new_value, requires_grad=old_value.requires_grad)
            if is_hf_initialized is not None:
                placed._is_hf_initialized = is_hf_initialized
            module._parameters[tensor_name] = placed
            new_value = placed

    if tied_params_map is not None:
        for source in (old_value, value):
            if source is None:
                continue
            placed = tied_params_map.get(source.data_ptr())
            if placed is not None and device not in placed:
                placed[device] = new_value
                break


@contextlib.contextmanager
def init_on_device(device: DeviceLike, include_buffers: bool = False):
    """Create every parameter (and optionally buffer) directly on ``device``.

    With ``include_buffers=True`` the whole construction runs inside the
    ``torch.device`` context; otherwise only ``register_parameter`` is
    redirected, so buffers keep their real values (rotary caches, masks).
    """

    device = torch.device(device)
    if include_buffers:
        with device:
            yield
        return

    original_register_parameter = nn.Module.register_parameter

    def register_parameter(self, name, param):
        original_register_parameter(self, name, param)
        if param is None:
            return
        current = self._parameters[name]
        param_cls = type(current)
        extra = dict(current.__dict__)
        is_hf_initialized = extra.pop("_is_hf_initialized", None)
        extra["requires_grad"] = param.requires_grad
        moved = param_cls(current.to(device), **extra)
        if is_hf_initialized is not None:
            moved._is_hf_initialized = is_hf_initialized
        self._parameters[name] = moved

    nn.Module.register_parameter = register_parameter
    try:
        yield
    finally:
        nn.Module.register_parameter = original_register_parameter


@contextlib.contextmanager
def init_empty_weights(include_buffers: bool = False):
    """Build modules on ``meta`` (no storage). Buffers stay real by default."""

    with init_on_device(torch.device("meta"), include_buffers=include_buffers) as ctx:
        yield ctx


def find_tied_parameters(model: nn.Module, **_unused) -> List[List[str]]:
    """Groups of parameter names that share one ``nn.Parameter`` object.

    Each group is sorted; groups come out in parameter registration order.
    """

    first_name: Dict[int, str] = {}
    groups: Dict[str, Set[str]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        owner = first_name.setdefault(id(param), name)
        if owner != name:
            groups.setdefault(owner, set()).add(name)
    return [sorted({owner, *aliases}) for owner, aliases in groups.items()]


def _owner_and_leaf(model: nn.Module, name: str) -> Tuple[nn.Module, str]:
    *path, leaf = name.split(".")
    module = model
    for part in path:
        module = getattr(module, part)
    return module, leaf


def retie_parameters(model: nn.Module, tied_params: List[List[str]]) -> None:
    """Point every name of a tied group at the group's first materialized tensor."""

    for group in tied_params:
        source = None
        for name in group:
            owner, leaf = _owner_and_leaf(model, name)
            candidate = getattr(owner, leaf)
            if candidate.device.type != "meta":
                source = candidate
                break
        if source is None:
            continue
        for name in group:
            owner, leaf = _owner_and_leaf(model, name)
            setattr(owner, leaf, source)


def get_max_layer_size(
    modules: List[Tuple[str, nn.Module]],
    module_sizes: Dict[str, int],
    no_split_module_classes: List[str],
) -> Tuple[int, List[str]]:
    """Largest leaf (or unsplittable) module size among ``modules``."""

    max_size = 0
    layer_names: List[str] = []
    pending = list(modules)
    while pending:
        name, module = pending.pop(0)
        children = list(module.named_children()) if isinstance(module, nn.Module) else []
        if not children or module.__class__.__name__ in no_split_module_classes:
            size = module_sizes[name]
            if size > max_size:
                max_size, layer_names = size, [name]
            elif size == max_size:
                layer_names.append(name)
        else:
            pending = [(f"{name}.{child}", sub) for child, sub in children] + pending
    return max_size, layer_names
