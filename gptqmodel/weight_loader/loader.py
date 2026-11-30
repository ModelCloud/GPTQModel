# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""``WeightLoader``: stream checkpoint tensors straight to their placed device.

::

    placement = Placement.split("model.layers", 32, ["cuda:0", "cuda:1"],
                                overrides={"lm_head": "cuda:1", "model.norm": "cuda:1"})
    loader = WeightLoader(placement, dtype=torch.bfloat16)
    report = loader.load(model, "/path/to/checkpoint")   # model built on meta
    loader.dispatch(model)                                # execution hooks

What ``load`` does, and nothing else:

* reads safetensors shards (or ``.bin`` with ``weights_only=True``), opening
  each shard once per storage device so an accelerator tensor is read straight
  onto that accelerator,
* optionally renames checkpoint keys (``key_converter``; ``None`` skips a key),
* casts floating tensors to ``dtype`` except ``keep_in_fp32`` matches,
* writes ``disk>`` tensors to ``offload_dir`` and leaves ``meta`` behind,
* re-ties weights that were tied before the load,
* returns a :class:`LoadReport` (``strict=True`` raises on any mismatch).

It never probes memory, never picks a device and never empties a cache.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import torch
from safetensors import safe_open
from torch import nn

from .device import DeviceLike
from .hooks import AlignDevicesHook, add_hook_to_module, attach_align_device_hook
from .placement import DISK, Placement, PlacementError, Target
from .store import OffloadedWeightsLoader, load_offloaded_weight, offload_weight, save_offload_index
from .tensors import find_tied_parameters, retie_parameters, set_module_tensor_to_device


__all__ = [
    "LoadReport",
    "WeightLoader",
    "checkpoint_files",
    "load_checkpoint_in_model",
    "load_state_dict",
]

SAFE_WEIGHTS_NAME = "model.safetensors"
WEIGHTS_NAME = "pytorch_model.bin"

KeyConverter = Callable[[str], Optional[str]]


@dataclass
class LoadReport:
    loaded: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    unexpected: List[str] = field(default_factory=list)
    offloaded: List[str] = field(default_factory=list)


def checkpoint_files(checkpoint: Union[str, os.PathLike]) -> List[str]:
    """Shard files of a checkpoint file, index file or directory."""

    checkpoint = os.fspath(checkpoint)
    index_file = None
    if os.path.isfile(checkpoint):
        if checkpoint.endswith(".json"):
            index_file = checkpoint
        else:
            return [checkpoint]
    elif os.path.isdir(checkpoint):
        entries = os.listdir(checkpoint)
        for single in (WEIGHTS_NAME, SAFE_WEIGHTS_NAME):
            if single in entries:
                return [os.path.join(checkpoint, single)]
        indexes = [entry for entry in entries if entry.endswith(".index.json")]
        if not indexes:
            raise ValueError(
                f"{checkpoint} contains no `.index.json`, `{WEIGHTS_NAME}` or `{SAFE_WEIGHTS_NAME}`."
            )
        if len(indexes) > 1:
            raise ValueError(f"{checkpoint} contains more than one `.index.json` file: {sorted(indexes)}.")
        index_file = os.path.join(checkpoint, indexes[0])
    else:
        raise ValueError(
            "`checkpoint` must be a state-dict file, a shard index, or a folder containing either; "
            f"got {checkpoint}."
        )
    with open(index_file, encoding="utf-8") as handle:
        index = json.load(handle)
    weight_map = index.get("weight_map", index)
    folder = os.path.dirname(index_file)
    return [os.path.join(folder, name) for name in sorted(set(weight_map.values()))]


def _read_device(device: torch.device):
    """Device argument for ``safe_open``: an int ordinal for CUDA.

    A ``cuda:N`` string makes some safetensors builds initialize ``cuda:0``
    before moving to ``N`` (#4863); the ordinal opens ``N`` only.
    """

    if device.type == "cuda" and device.index is not None:
        return device.index
    return str(device)


def load_state_dict(checkpoint_file: str, device: Optional[DeviceLike] = None) -> Dict[str, torch.Tensor]:
    """Read a whole shard onto ``device`` (default CPU)."""

    device = torch.device("cpu") if device is None else torch.device(device)
    if checkpoint_file.endswith(".safetensors"):
        tensors = {}
        with safe_open(checkpoint_file, framework="pt", device=_read_device(device)) as handle:
            metadata = handle.metadata() or {}
            if metadata.get("format", "pt") != "pt":
                raise ValueError(f"{checkpoint_file} was saved with format {metadata.get('format')!r}; need 'pt'.")
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
        return tensors
    return torch.load(checkpoint_file, map_location=device, weights_only=True, mmap=True)


def _fp32_kept(name: str, keep_in_fp32: Sequence[str]) -> bool:
    for key in keep_in_fp32:
        if name == key or (key in name and f"{key}." in name):
            return True
    return False


class WeightLoader:
    """Load a checkpoint into a (meta-built) model according to a :class:`Placement`."""

    def __init__(
        self,
        placement: Placement,
        *,
        dtype: Optional[torch.dtype] = None,
        keep_in_fp32: Sequence[str] = (),
        keep_in_fp32_only_for_fp16: bool = True,
        offload_dir: Optional[str] = None,
        offload_buffers: bool = False,
        stage_cpu_on_disk: bool = False,
        strict: bool = False,
        key_converter: Optional[KeyConverter] = None,
        skip: Iterable[str] = (),
    ):
        if not isinstance(placement, Placement):
            raise TypeError(f"WeightLoader needs a Placement, got {type(placement).__name__}.")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.replace("torch.", ""))
        if placement.needs_offload_dir and offload_dir is None:
            raise PlacementError("The placement stores tensors on disk; pass `offload_dir`.")
        self.placement = placement
        self.dtype = dtype
        self.keep_in_fp32 = tuple(keep_in_fp32 or ())
        self.keep_in_fp32_only_for_fp16 = keep_in_fp32_only_for_fp16
        self.offload_dir = os.fspath(offload_dir) if offload_dir is not None else None
        self.offload_buffers = offload_buffers
        self.stage_cpu_on_disk = stage_cpu_on_disk
        self.strict = strict
        self.key_converter = key_converter
        self.skip = frozenset(skip)

    # ------------------------------------------------------------------ load
    def _tensor_dtype(self, name: str, value: torch.Tensor) -> Optional[torch.dtype]:
        if self.dtype is None or not torch.is_floating_point(value):
            return self.dtype
        if self.keep_in_fp32 and (not self.keep_in_fp32_only_for_fp16 or self.dtype == torch.float16):
            if _fp32_kept(name, self.keep_in_fp32):
                return torch.float32
        return self.dtype

    def _plan_shard(self, shard: str, model_keys: Set[str], report: LoadReport) -> Dict[object, List[Tuple[str, str]]]:
        """Group ``(source, runtime)`` names of one shard by storage target."""

        if shard.endswith(".safetensors"):
            with safe_open(shard, framework="pt", device="cpu") as handle:
                keys = list(handle.keys())
        else:
            keys = None  # .bin: names are only known after reading
        groups: Dict[object, List[Tuple[str, str]]] = {}
        if keys is None:
            return {None: []}
        for source in keys:
            runtime = self.key_converter(source) if self.key_converter is not None else source
            if runtime is None or runtime in self.skip:
                continue
            if runtime not in model_keys:
                report.unexpected.append(runtime)
                continue
            target = self.placement.resolve(runtime)
            groups.setdefault(target.storage, []).append((source, runtime))
        return groups

    def load(self, model: nn.Module, checkpoint: Union[str, os.PathLike]) -> LoadReport:
        report = LoadReport()
        tied = find_tied_parameters(model)
        model_keys = set(model.state_dict().keys())
        buffer_names = {name for name, _ in model.named_buffers()}
        if self.offload_dir is not None:
            os.makedirs(self.offload_dir, exist_ok=True)
        disk_index: Dict[str, dict] = {}
        staged_dir = tempfile.mkdtemp() if self.stage_cpu_on_disk else None
        staged_index: Dict[str, dict] = {}

        def place(runtime: str, value: torch.Tensor, storage) -> None:
            new_dtype = self._tensor_dtype(runtime, value)
            if storage == DISK:
                if self.offload_buffers or runtime not in buffer_names:
                    set_module_tensor_to_device(model, runtime, "meta", dtype=new_dtype or value.dtype)
                    if new_dtype is not None and torch.is_floating_point(value):
                        value = value.to(new_dtype)
                    offload_weight(value, runtime, self.offload_dir, index=disk_index)
                    report.offloaded.append(runtime)
                else:
                    set_module_tensor_to_device(model, runtime, "cpu", value=value, dtype=new_dtype)
            elif staged_dir is not None and torch.device(storage).type == "cpu":
                set_module_tensor_to_device(model, runtime, "meta", dtype=new_dtype or value.dtype)
                if new_dtype is not None and torch.is_floating_point(value):
                    value = value.to(new_dtype)
                offload_weight(value, runtime, staged_dir, index=staged_index)
            else:
                set_module_tensor_to_device(model, runtime, storage, value=value, dtype=new_dtype)
            report.loaded.append(runtime)

        try:
            for shard in checkpoint_files(checkpoint):
                if shard.endswith(".safetensors"):
                    for storage, names in self._plan_shard(shard, model_keys, report).items():
                        read_on = torch.device("cpu") if storage == DISK else torch.device(storage)
                        with safe_open(shard, framework="pt", device=_read_device(read_on)) as handle:
                            for source, runtime in names:
                                place(runtime, handle.get_tensor(source), storage)
                else:
                    state = load_state_dict(shard)
                    for source, value in state.items():
                        runtime = self.key_converter(source) if self.key_converter is not None else source
                        if runtime is None or runtime in self.skip:
                            continue
                        if runtime not in model_keys:
                            report.unexpected.append(runtime)
                            continue
                        place(runtime, value, self.placement.resolve(runtime).storage)
                    del state
                gc.collect()
            save_offload_index(disk_index, self.offload_dir)
            if staged_dir is not None:
                for runtime, info in staged_index.items():
                    value = load_offloaded_weight(os.path.join(staged_dir, f"{runtime}.dat"), info)
                    set_module_tensor_to_device(model, runtime, "cpu", value=value)
        finally:
            if staged_dir is not None:
                shutil.rmtree(staged_dir, ignore_errors=True)

        retie_parameters(model, tied)
        loaded = set(report.loaded)
        tied_aliases = {name for group in tied for name in group if any(member in loaded for member in group)}
        report.missing = sorted(model_keys - loaded - tied_aliases - set(self.skip))
        if self.strict and (report.missing or report.unexpected):
            raise RuntimeError(
                f"Strict load of {checkpoint} failed: missing={report.missing[:8]} "
                f"unexpected={report.unexpected[:8]}"
            )
        return report

    # -------------------------------------------------------------- dispatch
    def dispatch(self, model: nn.Module, *, skip_keys=None) -> nn.Module:
        """Attach execution hooks so every module runs on its placed device.

        A subtree whose tensors all share one resident target gets a single
        hook at its top; offloaded subtrees get per-module offload hooks. A
        model on one resident device gets no hooks at all.
        """

        targets = _subtree_targets(model, self.placement)
        root = targets.get("")
        model.hf_device_map = {
            name: str(target) for name, target in self.placement.module_targets(model).items()
        }
        if root is not None and not root.offloaded:
            return model

        disk_map = None
        if self.offload_dir is not None and os.path.isfile(os.path.join(self.offload_dir, "index.json")):
            disk_map = OffloadedWeightsLoader(save_folder=self.offload_dir)

        root_exec = self.placement.resolve("").execution if root is None else root.execution
        add_hook_to_module(model, AlignDevicesHook(execution_device=root_exec, io_same_device=True, skip_keys=skip_keys))

        def visit(name: str, module: nn.Module) -> None:
            target = targets.get(name)
            if target is not None:
                if not target.offloaded:
                    if name:
                        add_hook_to_module(
                            module,
                            AlignDevicesHook(execution_device=target.execution, place_submodules=True, skip_keys=skip_keys),
                            append=True,
                        )
                    return
                attach_align_device_hook(
                    module,
                    execution_device=target.execution,
                    offload=True,
                    weights_map=disk_map if target.on_disk else None,
                    offload_buffers=self.offload_buffers,
                    module_name=name,
                    skip_keys=skip_keys,
                )
                return
            for child_name, child in module.named_children():
                visit(f"{name}.{child_name}" if name else child_name, child)
            if any(True for _ in module.named_parameters(recurse=False)) or any(
                True for _ in module.named_buffers(recurse=False)
            ):
                own = self.placement.resolve(name)
                add_hook_to_module(
                    module,
                    AlignDevicesHook(execution_device=own.execution, skip_keys=skip_keys),
                    append=True,
                )

        for child_name, child in model.named_children():
            visit(child_name, child)
        return model


def _subtree_targets(model: nn.Module, placement: Placement) -> Dict[str, Target]:
    """``module name -> Target`` for every module whose whole subtree shares one target."""

    uniform: Dict[str, Optional[Target]] = {}

    def walk(name: str, module: nn.Module) -> Optional[Target]:
        seen: Set[Target] = set()
        for tensor_name, _ in module.named_parameters(recurse=False):
            seen.add(placement.resolve(f"{name}.{tensor_name}" if name else tensor_name))
        for tensor_name, _ in module.named_buffers(recurse=False):
            seen.add(placement.resolve(f"{name}.{tensor_name}" if name else tensor_name))
        mixed = False
        for child_name, child in module.named_children():
            child_target = walk(f"{name}.{child_name}" if name else child_name, child)
            if child_target is None:
                if any(True for _ in child.parameters()) or any(True for _ in child.buffers()):
                    mixed = True
            else:
                seen.add(child_target)
        if not seen:
            # Tensorless module: follows its own rule.
            target = placement.resolve(name)
            uniform[name] = None if mixed else target
            return uniform[name]
        result = None if mixed or len(seen) != 1 else next(iter(seen))
        uniform[name] = result
        return result

    walk("", model)
    # Keep only top-most uniform subtrees.
    result: Dict[str, Target] = {}
    for name, target in uniform.items():
        if target is None:
            continue
        parent = name.rsplit(".", 1)[0] if "." in name else ("" if name else None)
        covered = False
        while parent is not None:
            if uniform.get(parent) is not None:
                covered = True
                break
            parent = parent.rsplit(".", 1)[0] if "." in parent else ("" if parent else None)
        if not covered:
            result[name] = target
    return result


def load_checkpoint_in_model(
    model: nn.Module,
    checkpoint: Union[str, os.PathLike],
    device_map: Optional[Mapping[str, Union[int, str, torch.device]]] = None,
    offload_folder: Optional[str] = None,
    dtype: Optional[Union[str, torch.dtype]] = None,
    offload_state_dict: bool = False,
    offload_buffers: bool = False,
    keep_in_fp32_modules: Optional[Sequence[str]] = None,
    strict: bool = False,
    key_converter: Optional[KeyConverter] = None,
    skip: Iterable[str] = (),
) -> LoadReport:
    """Device-map flavoured entry point used by GPT-QModel's checkpoint loaders.

    ``device_map`` is an explicit dict (module path -> device / ``"disk"``).
    With ``device_map=None`` each tensor is copied onto the device and dtype
    its model tensor already has.
    """

    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.replace("torch.", ""))
    if device_map is None:
        return _load_in_place(model, checkpoint, strict=strict, key_converter=key_converter, skip=skip)
    if isinstance(device_map, str):
        raise PlacementError(f"device_map={device_map!r} is a policy; pass an explicit dict.")
    rules = {}
    for key, value in device_map.items():
        if isinstance(value, int) and not isinstance(value, bool):
            value = torch.device("cuda", value) if torch.cuda.is_available() else torch.device(value)
        if isinstance(value, str) and value == DISK:
            # Storage only: execution is attached later by the dispatcher.
            value = Target(DISK, torch.device("cpu"))
        rules[key] = value
    placement = Placement(rules)
    if offload_folder is None and placement.needs_offload_dir:
        raise ValueError("At least one submodule is placed on disk; pass `offload_folder`.")
    loader = WeightLoader(
        placement,
        dtype=dtype,
        keep_in_fp32=keep_in_fp32_modules or (),
        offload_dir=offload_folder,
        offload_buffers=offload_buffers,
        stage_cpu_on_disk=offload_state_dict,
        strict=strict,
        key_converter=key_converter,
        skip=skip,
    )
    report = loader.load(model, checkpoint)
    if report.unexpected and not strict:
        from ..utils.logger import setup_logger

        setup_logger().warn(
            "WeightLoader: %d checkpoint tensor(s) were not used by %s: %s",
            len(report.unexpected),
            model.__class__.__name__,
            report.unexpected[:8],
        )
    return report


def _load_in_place(model, checkpoint, *, strict, key_converter, skip) -> LoadReport:
    report = LoadReport()
    tied = find_tied_parameters(model)
    state = model.state_dict()
    skip = frozenset(skip)
    for shard in checkpoint_files(checkpoint):
        for source, value in load_state_dict(shard).items():
            runtime = key_converter(source) if key_converter is not None else source
            if runtime is None or runtime in skip:
                continue
            current = state.get(runtime)
            if current is None:
                report.unexpected.append(runtime)
                continue
            device = current.device
            if device.type == "meta":
                device = torch.device("cpu")
            set_module_tensor_to_device(model, runtime, device, value=value)
            report.loaded.append(runtime)
        gc.collect()
    retie_parameters(model, tied)
    report.missing = sorted(set(state) - set(report.loaded))
    if strict and (report.missing or report.unexpected):
        raise RuntimeError(f"Strict load failed: missing={report.missing[:8]} unexpected={report.unexpected[:8]}")
    return report

