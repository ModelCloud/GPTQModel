# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Execution hooks: run a module on a device its weights do not live on.

A hook wraps ``module.forward`` with ``pre_forward`` / ``post_forward``
callbacks that also see the call's kwargs. Hooks are installed on the module
as ``module._hf_hook`` and the original bound forward is kept as
``module._old_forward``. Those two attribute names are an interop protocol,
not an Accelerate dependency: transformers reads them by name (``generate``
sets ``encoder._hf_hook.io_same_device``; embedding resize copies the hook).

Rules every hook here follows:

* Nothing empties a device cache.
* Nothing guesses a device: an execution device is always given explicitly.
* ``CpuOffload`` and ``AlignDevicesHook`` drive packed modules that own only
  buffers (no parameters) exactly like dense modules.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Iterable, Mapping
from contextlib import ExitStack, contextmanager
from typing import Dict, List, Optional, Union

import torch
from torch import nn

from ..utils.host import to_cpu
from .device import DeviceLike, find_device, normalize_device, send_to_device
from .store import OffloadedWeightsLoader, PrefixedDataset, offload_state_dict
from .tensors import (
    named_module_tensors,
    recursive_getattr,
    set_module_tensor_to_device,
)


__all__ = [
    "AlignDevicesHook",
    "CpuOffload",
    "ModelHook",
    "ModuleHook",
    "SequentialHook",
    "UserCpuOffloadHook",
    "add_hook_to_module",
    "align_module_device",
    "attach_align_device_hook",
    "cpu_offload_with_hook",
    "disk_offload",
    "has_offloaded_params",
    "iter_hooks",
    "module_hook",
    "retarget_hooks",
    "remove_hook_from_module",
    "remove_hook_from_submodules",
    "validate_hook_move",
]

HOOK_ATTR = "_hf_hook"
OLD_FORWARD_ATTR = "_old_forward"
# Mirrors the payload-buffer marker in nn_modules.qlinear._fused_train_state;
# duplicated here so this package never imports GPT-QModel kernels.
_LAYOUT_MARKER_BUFFER = "qzeros_format"


def _compiler_disable(fn):
    """Exclude weight onloading from ``torch.compile`` tracing (resolved lazily)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        disabled = wrapper.__dict__.get("_disabled_fn")
        if disabled is None:
            disabled = torch.compiler.disable(fn)
            wrapper._disabled_fn = disabled
        return disabled(*args, **kwargs)

    return wrapper


class ModuleHook:
    """Callbacks around a module's forward; subclasses override what they need."""

    no_grad = False

    def init_hook(self, module: nn.Module) -> nn.Module:
        return module

    def pre_forward(self, module: nn.Module, *args, **kwargs):
        return args, kwargs

    def post_forward(self, module: nn.Module, output):
        return output

    def detach_hook(self, module: nn.Module) -> nn.Module:
        return module


# Historical name used throughout GPT-QModel.
ModelHook = ModuleHook


class SequentialHook(ModuleHook):
    """Run several hooks in order for every event."""

    def __init__(self, *hooks: ModuleHook):
        self.hooks = hooks

    def init_hook(self, module):
        for hook in self.hooks:
            module = hook.init_hook(module)
        return module

    @_compiler_disable
    def pre_forward(self, module, *args, **kwargs):
        for hook in self.hooks:
            args, kwargs = hook.pre_forward(module, *args, **kwargs)
        return args, kwargs

    @_compiler_disable
    def post_forward(self, module, output):
        for hook in self.hooks:
            output = hook.post_forward(module, output)
        return output

    def detach_hook(self, module):
        for hook in self.hooks:
            module = hook.detach_hook(module)
        return module


def module_hook(module: nn.Module) -> Optional[ModuleHook]:
    """The hook installed directly on ``module`` (not inherited from its class)."""

    return module.__dict__.get(HOOK_ATTR)


def iter_hooks(hook: Optional[ModuleHook]):
    """Flatten ``SequentialHook`` nesting."""

    pending = [hook]
    while pending:
        current = pending.pop(0)
        if current is None:
            continue
        if isinstance(current, SequentialHook):
            pending[:0] = list(current.hooks)
        else:
            yield current


def resident_execution_device(module: nn.Module) -> Optional[torch.device]:
    """Resolve the last resident alignment hook that sends the module's input."""

    for hook in reversed(tuple(iter_hooks(module_hook(module)))):
        if isinstance(hook, AlignDevicesHook) and not hook.offload and hook.execution_device is not None:
            try:
                device = torch.device(hook.execution_device)
            except (TypeError, RuntimeError):
                continue
            if device.type != "meta":
                return device
    return None


def _is_graph_module_impl(module: nn.Module) -> bool:
    return "GraphModuleImpl" in str(type(module))


def add_hook_to_module(module: nn.Module, hook: ModuleHook, append: bool = False) -> nn.Module:
    """Install ``hook`` on ``module``; ``append=True`` chains after an existing hook."""

    if append and getattr(module, HOOK_ATTR, None) is not None:
        previous = module._hf_hook
        remove_hook_from_module(module)
        hook = SequentialHook(previous, hook)

    if hasattr(module, HOOK_ATTR) and hasattr(module, OLD_FORWARD_ATTR):
        old_forward = module._old_forward
    else:
        old_forward = module.forward
        module._old_forward = old_forward

    module = hook.init_hook(module)
    module._hf_hook = hook

    def new_forward(module, *args, **kwargs):
        args, kwargs = module._hf_hook.pre_forward(module, *args, **kwargs)
        if module._hf_hook.no_grad:
            with torch.no_grad():
                output = module._old_forward(*args, **kwargs)
        else:
            output = module._old_forward(*args, **kwargs)
        return module._hf_hook.post_forward(module, output)

    wrapped = functools.update_wrapper(functools.partial(new_forward, module), old_forward)
    if _is_graph_module_impl(module):
        module.__class__.forward = wrapped
    else:
        module.forward = wrapped
    return module


def remove_hook_from_module(module: nn.Module, recurse: bool = False) -> nn.Module:
    """Detach the hook and restore the original forward."""

    if hasattr(module, HOOK_ATTR):
        module._hf_hook.detach_hook(module)
        delattr(module, HOOK_ATTR)
    if hasattr(module, OLD_FORWARD_ATTR):
        if _is_graph_module_impl(module):
            module.__class__.forward = module._old_forward
        else:
            module.forward = module._old_forward
        delattr(module, OLD_FORWARD_ATTR)
    if recurse:
        for child in module.children():
            remove_hook_from_module(child, recurse)
    return module


def remove_hook_from_submodules(module: nn.Module) -> None:
    remove_hook_from_module(module)
    for child in module.children():
        remove_hook_from_submodules(child)


def _offload_device(module: nn.Module) -> torch.device:
    """Device of the tensors a ``CpuOffload`` hook moves.

    A packed quant module owns buffers but no parameters (#6348), and its
    ``qzeros_format`` layout marker may stay on CPU while the payload lives on
    the accelerator (#6132), so the marker never decides.
    """

    for parameter in module.parameters():
        return parameter.device
    for name, buffer in module.named_buffers():
        if name == _LAYOUT_MARKER_BUFFER or name.endswith(f".{_LAYOUT_MARKER_BUFFER}"):
            continue
        return buffer.device
    return torch.device("cpu")


class AlignDevicesHook(ModuleHook):
    """Move inputs (and, when offloaded, weights) to ``execution_device``.

    * ``offload=False``: ``init_hook`` places the module tensors on
      ``execution_device`` once; each forward only moves the inputs.
    * ``offload=True``: tensors live in ``weights_map`` (CPU / disk) and the
      module holds ``meta`` tensors; each forward onloads, runs, and drops
      them back to ``meta``.
    * ``io_same_device=True`` returns outputs on the device of the inputs.
    * ``place_submodules=True`` covers the whole subtree, not just direct tensors.
    """

    def __init__(
        self,
        execution_device: Optional[DeviceLike] = None,
        offload: bool = False,
        io_same_device: bool = False,
        weights_map: Optional[Mapping] = None,
        offload_buffers: bool = False,
        place_submodules: bool = False,
        skip_keys: Optional[Union[str, List[str]]] = None,
        tied_params_map: Optional[Dict[int, Dict[torch.device, torch.Tensor]]] = None,
    ):
        self.execution_device = execution_device
        self.offload = offload
        self.io_same_device = io_same_device
        self.weights_map = weights_map
        self.offload_buffers = offload_buffers
        self.place_submodules = place_submodules
        self.skip_keys = skip_keys
        self.input_device = None
        self.original_devices: Dict[str, torch.device] = {}
        self.tied_params_names = set()
        self.tied_params_map = tied_params_map
        self.tied_pointers_to_remove = set()
        self._weights_aligned = False

    def __repr__(self):
        return (
            f"AlignDevicesHook(execution_device={self.execution_device}, offload={self.offload}, "
            f"io_same_device={self.io_same_device}, offload_buffers={self.offload_buffers}, "
            f"place_submodules={self.place_submodules}, skip_keys={self.skip_keys!r})"
        )

    def _tensors(self, module, *, include_buffers=True, remove_non_persistent=False):
        return named_module_tensors(
            module,
            include_buffers=include_buffers,
            recurse=self.place_submodules,
            remove_non_persistent=remove_non_persistent,
        )

    def init_hook(self, module):
        if self.execution_device is not None and torch.device(self.execution_device).type == "meta":
            self.tied_params_map = None

        if not self.offload:
            if self.execution_device is not None:
                for name, _ in self._tensors(module):
                    set_module_tensor_to_device(
                        module, name, self.execution_device, tied_params_map=self.tied_params_map
                    )
            return module

        self.original_devices = {name: tensor.device for name, tensor in self._tensors(module)}
        if self.weights_map is None:
            self.weights_map = {
                name: to_cpu(tensor)
                for name, tensor in self._tensors(module, include_buffers=self.offload_buffers)
            }
        resident_buffers = dict(module.named_buffers(recurse=self.place_submodules))
        for name, _ in self._tensors(module, include_buffers=self.offload_buffers, remove_non_persistent=True):
            # The checkpoint loader can leave a buffer resident when it
            # stores only parameters. Keep the value if there is no backing.
            if name in resident_buffers and name not in self.weights_map:
                continue
            resident_buffers.pop(name, None)
            if (
                self.tied_params_map is not None
                and recursive_getattr(module, name).data_ptr() in self.tied_params_map
            ):
                self.tied_params_names.add(name)
            set_module_tensor_to_device(module, name, "meta")

        if self.execution_device is not None:
            for name in resident_buffers:
                set_module_tensor_to_device(
                    module, name, self.execution_device, tied_params_map=self.tied_params_map
                )
        return module

    @_compiler_disable
    def _onload_weights(self, module):
        self.tied_pointers_to_remove = set()
        device = normalize_device(self.execution_device)
        for name, _tensor in self._tensors(module, include_buffers=self.offload_buffers, remove_non_persistent=True):
            # A buffer registered after ``init_hook`` (for example the
            # ``qzeros_format`` runtime marker added during ``post_init``) has
            # no entry in the offload store. Keep it where it is instead of
            # requiring a store entry it cannot have. A name that *is* in the
            # store is always re-read: the map is authoritative for an
            # offloaded module, including a CPU snapshot refreshed in place.
            if name not in self.weights_map:
                continue
            value = self.weights_map[name]
            if name in self.tied_params_names and value.data_ptr() not in self.tied_params_map:
                self.tied_params_map[value.data_ptr()] = {}
            if (
                value is not None
                and self.tied_params_map is not None
                and value.data_ptr() in self.tied_params_map
                and device not in self.tied_params_map[value.data_ptr()]
            ):
                self.tied_pointers_to_remove.add((value.data_ptr(), device))
            set_module_tensor_to_device(module, name, device, value=value, tied_params_map=self.tied_params_map)

    @_compiler_disable
    def _offload_weights(self, module):
        for name, _ in self._tensors(module, include_buffers=self.offload_buffers, remove_non_persistent=True):
            if name not in self.weights_map:
                continue
            set_module_tensor_to_device(module, name, "meta")
        for pointer, device in self.tied_pointers_to_remove:
            placed = self.tied_params_map.get(pointer) if self.tied_params_map is not None else None
            if placed is not None:
                placed.pop(device, None)
        self.tied_pointers_to_remove = set()

    def pre_forward(self, module, *args, **kwargs):
        if self.io_same_device:
            self.input_device = find_device([args, kwargs])
        if self.offload and not self._weights_aligned:
            self._onload_weights(module)
        return (
            send_to_device(args, self.execution_device),
            send_to_device(kwargs, self.execution_device, skip_keys=self.skip_keys),
        )

    def post_forward(self, module, output):
        if self.offload and not self._weights_aligned:
            self._offload_weights(module)
        if self.io_same_device and self.input_device is not None:
            output = send_to_device(output, self.input_device, skip_keys=self.skip_keys)
        return output

    def _use_execution_device(self, execution_device: torch.device, cleanup: ExitStack):
        cleanup.callback(setattr, self, "execution_device", self.execution_device)
        self.execution_device = execution_device

    def _align_weights(self, module: nn.Module, execution_device: Optional[torch.device], cleanup: ExitStack):
        if execution_device is not None:
            self._use_execution_device(execution_device, cleanup)

        if not self._weights_aligned:
            # Register cleanup before the store read, which may fail after
            # materializing only some tensors.
            cleanup.callback(self._offload_weights, module)
            self._onload_weights(module)
            cleanup.callback(setattr, self, "_weights_aligned", False)
            self._weights_aligned = True

        if execution_device is not None:
            # A nested scope can change devices, and resident buffers have
            # no store entry to move them during onload.
            tensors = ((name, tensor) for name, tensor in self._tensors(module) if not tensor.is_meta)
            _move_tensors_temporarily(module, tensors, execution_device, cleanup)

    def detach_hook(self, module):
        if self.offload:
            for name, device in self.original_devices.items():
                if device.type != "meta":
                    value = self.weights_map.get(name, None)
                    set_module_tensor_to_device(module, name, device, value=value)
        return module


class CpuOffload(ModuleHook):
    """Keep a module on CPU and move it whole to ``execution_device`` on first use.

    It stays on the accelerator after the forward. ``prev_module_hook`` (from
    :func:`cpu_offload_with_hook`) is offloaded back to CPU first, which gives
    a chain where at most one module of the chain occupies the accelerator.
    ``io_same_device=True`` returns outputs on the device of the inputs, like
    :class:`AlignDevicesHook` (#6558).
    """

    def __init__(
        self,
        execution_device: DeviceLike,
        prev_module_hook: Optional["UserCpuOffloadHook"] = None,
        io_same_device: bool = False,
    ):
        if execution_device is None:
            raise ValueError("CpuOffload requires an explicit `execution_device`.")
        self.prev_module_hook = prev_module_hook
        self.execution_device = normalize_device(execution_device)
        self.io_same_device = io_same_device
        self.input_device = None

    def init_hook(self, module):
        from ..utils.p2p import safe_module_to

        return safe_module_to(module, "cpu")

    @_compiler_disable
    def pre_forward(self, module, *args, **kwargs):
        if self.io_same_device:
            self.input_device = find_device([args, kwargs])
        previous = self.prev_module_hook
        if isinstance(previous, UserCpuOffloadHook):
            if _offload_device(previous.model).type != "cpu":
                previous.offload()
        if _offload_device(module) != self.execution_device:
            module.to(self.execution_device)
        # Inputs may come from another device even when the module is already
        # onloaded (a chain of one module stays on the accelerator).
        return send_to_device(args, self.execution_device), send_to_device(kwargs, self.execution_device)

    @_compiler_disable
    def post_forward(self, module, output):
        if self.io_same_device and self.input_device is not None:
            output = send_to_device(output, self.input_device)
        return output


def validate_hook_move(model: nn.Module) -> None:
    """Raise when ``model`` carries an offload hook that a plain ``.to()`` cannot move.

    A resident ``AlignDevicesHook`` only records its execution device, so it can
    be retargeted after the tensors move. ``CpuOffload`` and offloaded
    ``AlignDevicesHook`` keep a storage/execution split (CPU or disk) and would
    silently onload to their old device after a move. Reject the move before any
    tensor changes device; the caller must reload with the new placement.
    """

    for module in model.modules():
        for hook in iter_hooks(module_hook(module)):
            if isinstance(hook, CpuOffload) or (
                isinstance(hook, AlignDevicesHook) and hook.offload
            ):
                raise RuntimeError(
                    "Cannot move a model that has cpu> / disk> execution hooks with .to(); "
                    "its weights are kept off the execution device. Reload the model with "
                    "the placement that names the target device instead."
                )


def retarget_hooks(model: nn.Module, device: DeviceLike) -> int:
    """Point every resident execution hook at ``device``; return the count.

    Only ``AlignDevicesHook(offload=False)`` records an execution device without
    owning a storage tier. Call :func:`validate_hook_move` first (or use this
    after a successful move), because an offloaded hook cannot be retargeted.
    """

    device = normalize_device(device)
    updated = 0
    for module in model.modules():
        for hook in iter_hooks(module_hook(module)):
            if (
                isinstance(hook, AlignDevicesHook)
                and not hook.offload
                and hook.execution_device is not None
            ):
                hook.execution_device = device
                updated += 1
    return updated


class UserCpuOffloadHook:
    """Handle returned by :func:`cpu_offload_with_hook`."""

    def __init__(self, model: nn.Module, hook: ModuleHook):
        self.model = model
        self.hook = hook

    def offload(self):
        self.hook.init_hook(self.model)

    def remove(self):
        remove_hook_from_module(self.model)


class CpuOffloadChainTail(ModuleHook):
    """Offload the last member of a ``CpuOffload`` chain when its parent returns.

    Inside the chain each member offloads the previous one, so the last member
    stays on the accelerator after the forward. The parent that the chain was
    split from (a whole-model ``cpu>accel:N`` placement, #6592) carries this
    hook, so the weights are back on CPU between forwards.
    """

    def __init__(self, last_hook: "UserCpuOffloadHook"):
        self.last_hook = last_hook

    @_compiler_disable
    def post_forward(self, module, output):
        if _offload_device(self.last_hook.model).type != "cpu":
            self.last_hook.offload()
        return output


def cpu_offload_with_hook(
    model: nn.Module,
    execution_device: DeviceLike,
    prev_module_hook: Optional[UserCpuOffloadHook] = None,
    io_same_device: bool = False,
):
    """Attach a :class:`CpuOffload` hook; returns ``(model, UserCpuOffloadHook)``."""

    hook = CpuOffload(
        execution_device=execution_device,
        prev_module_hook=prev_module_hook,
        io_same_device=io_same_device,
    )
    add_hook_to_module(model, hook, append=True)
    return model, UserCpuOffloadHook(model, hook)


def attach_align_device_hook(
    module: nn.Module,
    execution_device: Optional[DeviceLike] = None,
    offload: bool = False,
    weights_map: Optional[Mapping] = None,
    offload_buffers: bool = False,
    module_name: str = "",
    skip_keys=None,
    preload_module_classes=None,
    tied_params_map=None,
    io_same_device: bool = False,
) -> None:
    """Recursively attach :class:`AlignDevicesHook` to every module that owns tensors.

    A module whose class name is in ``preload_module_classes`` gets one hook
    covering its whole subtree (for modules that read child weights directly).
    ``io_same_device=True`` makes ``module`` itself a device boundary: its
    inputs move to ``execution_device`` and its outputs return to the input
    device, also when it owns no tensors (a decoder block, #6558).
    """

    has_direct = next(iter(named_module_tensors(module)), None) is not None
    full_offload = bool(
        offload and preload_module_classes is not None and module.__class__.__name__ in preload_module_classes
    )
    if io_same_device and not (has_direct or full_offload):
        add_hook_to_module(
            module,
            AlignDevicesHook(execution_device=execution_device, io_same_device=True, skip_keys=skip_keys),
            append=True,
        )
    if has_direct or full_offload:
        prefixed = None
        if weights_map is not None:
            prefixed = PrefixedDataset(weights_map, f"{module_name}." if module_name else "")
        add_hook_to_module(
            module,
            AlignDevicesHook(
                execution_device=execution_device,
                offload=offload,
                weights_map=prefixed,
                offload_buffers=offload_buffers,
                place_submodules=full_offload,
                skip_keys=skip_keys,
                tied_params_map=tied_params_map,
                io_same_device=io_same_device,
            ),
            append=True,
        )
    if full_offload:
        return
    for child_name, child in module.named_children():
        attach_align_device_hook(
            child,
            execution_device=execution_device,
            offload=offload,
            weights_map=weights_map,
            offload_buffers=offload_buffers,
            module_name=f"{module_name}.{child_name}" if module_name else child_name,
            skip_keys=skip_keys,
            preload_module_classes=preload_module_classes,
            tied_params_map=tied_params_map,
        )


def disk_offload(
    model: nn.Module,
    offload_dir: str,
    execution_device: DeviceLike,
    offload_buffers: bool = False,
    preload_module_classes=None,
) -> nn.Module:
    """Store ``model`` in ``offload_dir`` and execute it on ``execution_device``."""

    if execution_device is None:
        raise ValueError("disk_offload requires an explicit `execution_device`.")
    if not os.path.isdir(offload_dir) or not os.path.isfile(os.path.join(offload_dir, "index.json")):
        offload_state_dict(offload_dir, model.state_dict())
    weights_map = OffloadedWeightsLoader(save_folder=offload_dir)
    add_hook_to_module(model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(
        model,
        execution_device=execution_device,
        offload=True,
        offload_buffers=offload_buffers,
        weights_map=weights_map,
        preload_module_classes=preload_module_classes,
    )
    return model


def has_offloaded_params(module: nn.Module) -> bool:
    """Whether ``module``'s own hook chain keeps its tensors offloaded between forwards."""

    return any(
        isinstance(hook, AlignDevicesHook) and bool(hook.offload)
        for hook in iter_hooks(getattr(module, HOOK_ATTR, None))
    )


def _move_tensors_temporarily(
    module: nn.Module,
    tensors: Iterable[tuple[str, torch.Tensor]],
    execution_device: torch.device,
    cleanup: ExitStack,
) -> None:
    for name, tensor in tensors:
        if tensor.device != execution_device:
            set_module_tensor_to_device(module, name, execution_device)
            cleanup.callback(set_module_tensor_to_device, module, name, tensor.device)


@contextmanager
def align_module_device(module: nn.Module, execution_device: Optional[DeviceLike] = None):
    """Keep a subtree's offloaded weights materialized within the context.

    Resident modules retain their placement, except for direct parameters of
    the requested module when an explicit execution device is given.
    """

    if execution_device is not None:
        execution_device = normalize_device(execution_device)
        if execution_device == "disk" or execution_device.type == "meta":
            raise ValueError("align_module_device requires a device with tensor storage.")

    with ExitStack() as cleanup:
        offloaded_paths = set()
        input_hooks = []
        for path, submodule in module.named_modules():
            for hook in iter_hooks(module_hook(submodule)):
                if not isinstance(hook, AlignDevicesHook):
                    continue
                if hook.offload:
                    hook._align_weights(submodule, execution_device, cleanup)
                    offloaded_paths.add(path)
                elif (
                    execution_device is not None
                    and hook.execution_device is not None
                    and not hook.place_submodules
                    and next(named_module_tensors(submodule), None) is None
                ):
                    input_hooks.append((path, hook))

        if execution_device is not None:
            # A tensorless dispatch boundary also moves inputs used directly
            # by the block (for example a residual), outside its weight hooks.
            offload_ancestors = set(offloaded_paths)
            for path in offloaded_paths:
                while path:
                    path = path.rpartition(".")[0]
                    if path in offload_ancestors:
                        break
                    offload_ancestors.add(path)
            for path, hook in input_hooks:
                if path in offload_ancestors:
                    hook._use_execution_device(execution_device, cleanup)
            if "" not in offloaded_paths:
                _move_tensors_temporarily(module, module.named_parameters(recurse=False), execution_device, cleanup)
        yield
