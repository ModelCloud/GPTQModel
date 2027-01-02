# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""``WeightLoader``: stream checkpoint tensors straight to their placed device.

::

    placement = Placement.split("model.layers", 32, ["cuda:0", "cuda:1"],
                                overrides={"lm_head": "cuda:1", "model.norm": "cuda:1"})
    loader = WeightLoader(placement, dtype=torch.bfloat16)
    report = loader.load(model, src="/path/to/checkpoint")   # model built on meta
    loader.dispatch(model)                                # execution hooks

What ``load`` does, and nothing else:

* reads safetensors shards only, after :mod:`.safety` proved every byte of
  each shard is a declared tensor (pickle ``.bin``/``.pt`` files are refused),
  through *targeted* mmaps (:mod:`.reader`): a mapping covers only one
  module's tensors and lives exactly as long as the CPU tensors viewing it
  (accelerator / cast tensors are copied out and their window is released at
  once) -- never one mapping of a whole multi-layer shard,
* can load a subset (``modules=[...]``) so one layer can be (re)loaded alone,
* binds ``accel:auto`` rules to concrete devices for this model,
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
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
from torch import nn

from gptqmodel_torch.projection_bias import ProjectionBias

from .device import DeviceLike
from .hooks import AlignDevicesHook, add_hook_to_module, attach_align_device_hook
from .placement import DISK, Placement, PlacementError, Target
from .planner import placement_units
from .reader import CheckpointIndex, TensorRef
from .safety import UnsafeCheckpointError, ensure_safe_checkpoint
from .store import OffloadedWeightsLoader, load_offloaded_weight, offload_weight, save_offload_index
from .tensors import find_tied_parameters, named_module_tensors, recursive_getattr, set_module_tensor_to_device


__all__ = [
    "LoadReport",
    "load_into_existing",
    "read_checkpoint",
    "WeightLoader",
    "checkpoint_files",
    "load_state_dict",
]

SAFE_WEIGHTS_NAME = "model.safetensors"
_SAFE_WEIGHTS_NAMES = (SAFE_WEIGHTS_NAME, "pytorch_model.safetensors")
WEIGHTS_NAME = "pytorch_model.bin"  # recognized only to refuse it

KeyConverter = Callable[[str], Optional[str]]


@dataclass
class LoadReport:
    loaded: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    unexpected: List[str] = field(default_factory=list)
    offloaded: List[str] = field(default_factory=list)


def checkpoint_files(src: Union[str, os.PathLike]) -> List[str]:
    """Shard files of a checkpoint file, index file or directory (validated as safe)."""

    files, _ = _checkpoint_selection(src)
    return files


def _checkpoint_directory_candidate(
    src: Union[str, os.PathLike],
) -> Optional[str]:
    """Select one local checkpoint layout, preferring a root single file."""

    entries = os.listdir(src)
    for filename in _SAFE_WEIGHTS_NAMES:
        if filename in entries:
            return os.path.join(src, filename)
    indexes = [entry for entry in entries if entry.endswith(".safetensors.index.json")]
    if len(indexes) > 1:
        raise ValueError(f"{src} contains more than one `.index.json` file: {sorted(indexes)}.")
    return os.path.join(src, indexes[0]) if indexes else None


def _checkpoint_selection(
    src: Union[str, os.PathLike],
) -> Tuple[List[str], Optional[Dict[str, str]]]:
    """Resolve physical files and, for an index, each declared tensor owner."""

    src = os.fspath(src)
    index_file = None
    if os.path.isfile(src):
        if src.endswith(".json"):
            index_file = src
        else:
            return _safe([src]), None
    elif os.path.isdir(src):
        selected = _checkpoint_directory_candidate(src)
        if selected is None:
            entries = os.listdir(src)
            if WEIGHTS_NAME in entries or any(entry.endswith(".bin.index.json") for entry in entries):
                raise UnsafeCheckpointError(
                    f"{src} only has pickle-based weights; WeightLoader loads safetensors only."
                )
            raise ValueError(
                f"{src} contains no recognized safetensors single file "
                "or `.safetensors.index.json`."
            )
        if selected.endswith(".safetensors"):
            return _safe([selected]), None
        index_file = selected
    else:
        raise ValueError(
            "`src` must be a state-dict file, a shard index, or a folder containing either; "
            f"got {src}."
        )
    with open(index_file, encoding="utf-8") as handle:
        index = json.load(handle)
    weight_map = index.get("weight_map", index)
    folder = os.path.dirname(index_file)
    owners = {name: os.path.join(folder, shard) for name, shard in weight_map.items()}
    return _safe(sorted(set(owners.values()))), owners


def _selected_checkpoint_index(src: Union[str, os.PathLike]) -> CheckpointIndex:
    files, owners = _checkpoint_selection(src)
    if owners is None:
        return CheckpointIndex(files)

    # Index each file independently. A shared shard can physically contain
    # tensors that the selected manifest does not own.
    by_file: Dict[str, List[str]] = {}
    for name, path in owners.items():
        by_file.setdefault(path, []).append(name)
    index = CheckpointIndex([])
    index.files = files
    for path in files:
        shard = CheckpointIndex([path])
        for name in by_file[path]:
            if name not in shard:
                raise ValueError(f"Tensor {name!r} declared in {src!s} is missing from {path!s}.")
            index.refs[name] = shard[name]
    return index


def _safe(files: List[str]) -> List[str]:
    for path in files:
        if not path.endswith(".safetensors"):
            raise UnsafeCheckpointError(f"{path}: WeightLoader loads safetensors only.")
    ensure_safe_checkpoint(files)
    return files


def load_state_dict(src: Union[str, os.PathLike], device: Optional[DeviceLike] = None) -> Dict[str, torch.Tensor]:
    """Read a whole (validated) safetensors shard onto ``device`` (default CPU, zero-copy views)."""

    index = CheckpointIndex(_safe([os.fspath(src)]))
    target = torch.device("cpu") if device is None else torch.device(device)
    return {ref.name: tensor for ref, tensor in index.load(device=target)}


def read_checkpoint(
    src: Union[str, os.PathLike],
    names: Optional[Iterable[str]] = None,
    *,
    device: DeviceLike = "cpu",
    dtype: Optional[torch.dtype] = None,
    granularity="module",
) -> Dict[str, torch.Tensor]:
    """Read selected tensors (by checkpoint name) through targeted mmaps.

    CPU tensors at their stored dtype are zero-copy views whose mapping is
    released when they are freed; everything else is an owning copy.
    """

    index = _selected_checkpoint_index(src)
    wanted = list(index.keys()) if names is None else list(names)
    missing = [name for name in wanted if name not in index]
    if missing:
        raise KeyError(f"tensors not in checkpoint: {missing[:8]}")
    return {
        ref.name: tensor
        for ref, tensor in index.load(wanted, device=torch.device(device), dtype=dtype, granularity=granularity)
    }


def _fp32_kept(name: str, keep_in_fp32: Sequence[str]) -> bool:
    for key in keep_in_fp32:
        if name == key or (key in name and f"{key}." in name):
            return True
    return False


def validate_checkpoint_dtype(
    runtime: str, source: str, path: str, stored: torch.dtype, expected: torch.dtype,
) -> None:
    """Reject a checkpoint tensor whose dtype cannot be converted losslessly.

    A floating slot follows the requested model dtype (fp16 -> bf16 is the
    documented load policy). Every other slot is stored verbatim: packed words
    and index buffers have no lossless cross-dtype cast, and a silent int16 ->
    int32 reinterpretation decodes a different layout.
    """

    if stored != expected and not (
        stored.is_floating_point and expected.is_floating_point
    ):
        raise ValueError(
            f"Cannot load checkpoint tensor {source!r} from {path!s} "
            f"with dtype {stored} into {runtime!r} with dtype {expected}."
        )


def _validate_checkpoint_assignment(
    owners: Dict[str, str], runtime: str, ref: TensorRef, target: torch.Tensor,
) -> None:
    source = owners.setdefault(runtime, ref.name)
    if source != ref.name:
        raise ValueError(
            f"Found multiple checkpoint tensors for runtime tensor {runtime!r}: "
            f"{source!r} and {ref.name!r}"
        )
    if ref.shape != tuple(target.shape):
        raise ValueError(
            f"Cannot load checkpoint tensor {ref.name!r} from {ref.path!s} "
            f"with shape {ref.shape} into {runtime!r} with shape {tuple(target.shape)}."
        )
    validate_checkpoint_dtype(runtime, ref.name, ref.path, ref.dtype, target.dtype)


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
        granularity="module",
    ):
        """``granularity`` sets what one mapping may cover: ``"tensor"``,
        ``"module"`` (default, one leaf module), ``"layer"`` (one placement
        unit) or a callable ``TensorRef -> group key``."""

        if not isinstance(placement, Placement):
            raise TypeError(f"WeightLoader needs a Placement, got {type(placement).__name__}.")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.replace("torch.", ""))
        if offload_dir is None:
            offload_dir = placement.offload_dir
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
        self.granularity = granularity
        # The concrete placement (``accel:auto`` rules bound to this model).
        self._active: Optional[Placement] = None

    # ------------------------------------------------------------------ load
    def _final_dtype(self, name: str, ref: TensorRef, current: torch.Tensor) -> torch.dtype:
        """Dtype the tensor has once placed (decided before reading, so CPU
        tensors that keep their stored dtype stay zero-copy views)."""

        stored = ref.dtype
        if not ref.is_floating:
            return stored
        if self.dtype is None:
            return current.dtype
        if (
            stored.is_floating_point
            and stored.itemsize == 1
            and current.is_floating_point()
            and current.dtype.itemsize == 1
        ):
            # One-byte floating storage is a packed format (float8) whose
            # scale metadata is loaded separately and decoded on the fly.
            # Casting it to the model dtype doubles its footprint and throws
            # away the packing the module was built to consume.
            return stored
        if self.keep_in_fp32 and (not self.keep_in_fp32_only_for_fp16 or self.dtype == torch.float16):
            if _fp32_kept(name, self.keep_in_fp32):
                return torch.float32
        return self.dtype

    def _bind(self, model: nn.Module, dtype=None) -> Placement:
        # Bound once: a second plan after the load would read different free
        # memory and could disagree with where the tensors already are.
        if self._active is None:
            self._active = self.placement.bind(model, dtype=dtype)
            if self._active.needs_offload_dir and self.offload_dir is None:
                raise PlacementError("The bound placement stores tensors on disk; pass `offload_dir`.")
        return self._active

    def load(
        self,
        model: nn.Module,
        src: Union[str, os.PathLike],
        *,
        modules: Optional[Sequence[str]] = None,
    ) -> LoadReport:
        """Load ``src`` into ``model``; with ``modules`` only tensors under those paths."""

        index = _selected_checkpoint_index(src)  # validate owners before touching the model
        placement = self._bind(model, dtype=self.dtype)
        # A rule that names nothing is a typo, not an implicit fallback. Fail
        # before reading any payload so the misplaced weights are never
        # published. ``check_rules`` leaves partial ``modules=`` loads usable.
        placement.check_rules(model)
        report = LoadReport()
        tied = find_tied_parameters(model)
        state = model.state_dict(keep_vars=True)
        buffer_names = {name for name, _ in model.named_buffers()}
        scope = None if modules is None else tuple(modules)

        def in_scope(name: str) -> bool:
            return scope is None or any(p == "" or name == p or name.startswith(f"{p}.") for p in scope)

        # Plan every wanted tensor (runtime name, storage, final dtype), grouped
        # by placement unit (decoder layer / top-level module); each unit is
        # read through its own targeted mappings.
        unit_set = {name for name, _ in placement_units(model)}

        def unit_of(name: str) -> str:
            path = name
            while path:
                if path in unit_set:
                    return path
                path = path.rpartition(".")[0]
            return ""

        plan: Dict[str, List[Tuple[TensorRef, str, object, torch.dtype]]] = {}
        owners: Dict[str, str] = {}
        runtime_sources: Dict[str, Tuple[str, TensorRef]] = {}
        for source, ref in index.refs.items():
            runtime = self.key_converter(source) if self.key_converter is not None else source
            if runtime is None or runtime in self.skip or not in_scope(runtime):
                continue
            current = state.get(runtime)
            if current is None:
                report.unexpected.append(runtime)
                continue
            _validate_checkpoint_assignment(owners, runtime, ref, current)
            runtime_sources[runtime] = (source, ref)
            storage = placement.resolve(runtime).storage
            plan.setdefault(unit_of(runtime), []).append(
                (ref, runtime, storage, self._final_dtype(runtime, ref, current))
            )

        planned = set(owners)
        tied_aliases = {name for group in tied for name in group if any(member in planned for member in group)}
        report.missing = sorted(
            name for name in set(state) - planned - tied_aliases - set(self.skip) if in_scope(name)
        )
        _validate_projection_bias(model, report, planned)
        if self.strict and (report.missing or report.unexpected):
            raise RuntimeError(
                f"Strict load of {src} failed: missing={report.missing[:8]} "
                f"unexpected={report.unexpected[:8]}"
            )

        if self.offload_dir is not None:
            os.makedirs(self.offload_dir, exist_ok=True)
        disk_index: Dict[str, dict] = {}
        staged_dir = tempfile.mkdtemp() if self.stage_cpu_on_disk else None
        staged_index: Dict[str, dict] = {}

        def place(runtime: str, value: torch.Tensor, storage, final_dtype) -> None:
            if storage == DISK and (self.offload_buffers or runtime not in buffer_names):
                set_module_tensor_to_device(model, runtime, "meta", dtype=final_dtype)
                offload_weight(value, runtime, self.offload_dir, index=disk_index)
                report.offloaded.append(runtime)
            elif staged_dir is not None and storage != DISK and torch.device(storage).type == "cpu":
                set_module_tensor_to_device(model, runtime, "meta", dtype=final_dtype)
                offload_weight(value, runtime, staged_dir, index=staged_index)
            else:
                device = "cpu" if storage == DISK else storage
                set_module_tensor_to_device(model, runtime, device, value=value, dtype=final_dtype)
            report.loaded.append(runtime)

        try:
            # File order across units keeps the I/O sequential.
            for unit in sorted(plan, key=lambda u: min((e[0].path, e[0].wire.begin) for e in plan[u])):
                entries = plan[unit]
                by_source = {entry[0].name: entry for entry in entries}
                granularity = self.granularity
                if granularity == "layer":
                    granularity = lambda _ref, _unit=unit: _unit  # noqa: E731
                for ref, value in index.load(
                    [entry[0].name for entry in entries],
                    device=lambda r: torch.device("cpu") if by_source[r.name][2] == DISK else torch.device(by_source[r.name][2]),
                    # Disk entries keep the checkpoint's stored bytes and dtype
                    # in the offload file; only the meta slot takes the final
                    # dtype, and the onload hook casts (unchanged offload format).
                    dtype=lambda r: None if by_source[r.name][2] == DISK else by_source[r.name][3],
                    granularity=granularity,
                ):
                    _ref, runtime, storage, final = by_source[ref.name]
                    place(runtime, value, storage, final)
                    del value
            save_offload_index(disk_index, self.offload_dir)
            if staged_dir is not None:
                for runtime, info in staged_index.items():
                    value = load_offloaded_weight(os.path.join(staged_dir, f"{runtime}.dat"), info)
                    set_module_tensor_to_device(model, runtime, "cpu", value=value)
        finally:
            if staged_dir is not None:
                shutil.rmtree(staged_dir, ignore_errors=True)

        loaded = set(report.loaded)
        _retie_loaded_groups(
            model,
            tied,
            loaded,
            runtime_sources,
            in_scope=in_scope if scope is not None else None,
            skipped=frozenset(self.skip),
        )
        return report

    def read(
        self,
        src: Union[str, os.PathLike],
        names: Optional[Iterable[str]] = None,
        *,
        device: DeviceLike = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        """Raw tensors by checkpoint name through the same targeted mmaps (see :func:`read_checkpoint`)."""

        return read_checkpoint(src, names, device=device, dtype=dtype, granularity=self.granularity)

    # ----------------------------------------------------------------- place
    def place(self, model: nn.Module, *, skip_keys=None) -> nn.Module:
        """Place an already-materialized model, then :meth:`dispatch` it.

        Each tensor moves to its target's storage (``disk>`` tensors are
        written to ``offload_dir`` and become ``meta``); tied weights stay tied.
        """

        placement = self._bind(model)
        placement.check(model)
        tied = find_tied_parameters(model)
        buffer_names = {name for name, _ in model.named_buffers()}
        non_persistent = {
            f"{prefix}.{name}" if prefix else name
            for prefix, module in model.named_modules()
            for name in module._non_persistent_buffers_set
        }
        if self.offload_dir is not None:
            os.makedirs(self.offload_dir, exist_ok=True)
        disk_index: Dict[str, dict] = {}
        moved: Set[str] = set()
        tensors = list(model.named_parameters()) + list(model.named_buffers())
        for name, tensor in tensors:
            target = placement.resolve(name)
            # Runtime scratch buffers (rotary caches, workspaces) are not
            # checkpoint state and have no offload-store entry to reload. A
            # CPU execution target keeps packed buffers resident: kernels such
            # as ``TorchCpuAvx512Linear`` transform them in ``post_init`` and
            # do not declare ``KERNEL_FEATURE.CPU_OFFLOAD``.
            buffer_can_offload = not (
                name in buffer_names and target.execution.type == "cpu"
            )
            if target.on_disk and name not in non_persistent and buffer_can_offload:
                offload_weight(tensor, name, self.offload_dir, index=disk_index)
                set_module_tensor_to_device(model, name, "meta")
            else:
                storage = torch.device("cpu") if target.on_disk else target.storage
                if tensor.device != storage:
                    set_module_tensor_to_device(model, name, storage)
            moved.add(name)
        save_offload_index(disk_index, self.offload_dir)
        _retie(model, tied, moved)
        return self.dispatch(model, skip_keys=skip_keys)

    # -------------------------------------------------------------- dispatch
    def dispatch(self, model: nn.Module, *, skip_keys=None) -> nn.Module:
        """Attach execution hooks so every module runs on its placed device.

        A subtree whose tensors all share one resident target gets a single
        hook at its top; offloaded subtrees get per-module offload hooks. A
        model on one resident device gets no hooks at all.
        """

        placement = self._bind(model)
        placement.check_rules(model)
        targets = _subtree_targets(model, placement)
        root = targets.get("")
        # transformers reads ``hf_device_map`` values as storage tiers
        # ("cpu" / "disk" / device), so publish storage, not ``cpu>cuda:0``.
        from gptqmodel_torch.placement_traits import publish_targets

        model.hf_device_map = publish_targets(model, placement.module_targets(model))
        if root is not None and not root.offloaded:
            return model

        disk_map = None
        if self.offload_dir is not None and os.path.isfile(os.path.join(self.offload_dir, "index.json")):
            disk_map = OffloadedWeightsLoader(save_folder=self.offload_dir, tied_groups=find_tied_parameters(model))

        if root is not None:
            # A whole-model ``cpu>`` / ``disk>`` target is one uniform subtree at
            # the root, so no child has its own entry and ``visit`` would give
            # every leaf a resident hook on the execution device (CPU offload
            # silently loaded everything onto the accelerator; disk offload
            # failed on the meta tensors). Hand the root target to each
            # top-level child, as the container branch in ``visit`` does.
            for child_name, _child in model.named_children():
                targets.setdefault(child_name, root)

        root_rule = placement.rules.get("")
        # Outputs return to the input device; the root hook itself only moves
        # the root module's own tensors. A tensor-level rule on one of them is
        # more specific than the root rule, so use the same resolution as a
        # non-root module instead of letting the root hook undo it.
        root_has_tensors = any(True for _ in model.named_parameters(recurse=False)) or any(
            True for _ in model.named_buffers(recurse=False)
        )
        if root_has_tensors:
            root_target = placement.module_target(model, "")
        else:
            root_target = root_rule or next(iter(placement.rules.values()))
        root_exec = root_target.execution
        add_hook_to_module(model, AlignDevicesHook(execution_device=root_exec, io_same_device=True, skip_keys=skip_keys))

        def visit(name: str, module: nn.Module) -> None:
            target = targets.get(name)
            if target is not None and name and isinstance(module, (nn.ModuleList, nn.ModuleDict)):
                # A container's forward never runs: hook its children instead.
                for child_name, child in module.named_children():
                    targets.setdefault(f"{name}.{child_name}", target)
                target = None
            if target is not None:
                if not target.offloaded:
                    if name:
                        add_hook_to_module(
                            module,
                            AlignDevicesHook(execution_device=target.execution, place_submodules=True, skip_keys=skip_keys),
                            append=True,
                        )
                    return
                if name and next(iter(named_module_tensors(module)), None) is None:
                    # The per-tensor offload hooks below only move the inputs
                    # of the leaves that own tensors. The block's own inputs
                    # (e.g. a decoder layer's ``position_embeddings`` kwarg,
                    # consumed outside any leaf) must reach the execution
                    # device too, as Accelerate's block dispatch does.
                    add_hook_to_module(
                        module,
                        AlignDevicesHook(execution_device=target.execution, skip_keys=skip_keys),
                        append=True,
                    )
                attach_align_device_hook(
                    module,
                    execution_device=target.execution,
                    offload=True,
                    weights_map=disk_map if target.on_disk else None,
                    # A ``disk>`` target stores packed buffers too, unless the
                    # execution device is CPU: the CPU ATen/AVX512 kernels
                    # rewrite their packed tensors in ``post_init`` and do not
                    # declare ``KERNEL_FEATURE.CPU_OFFLOAD``.
                    offload_buffers=self.offload_buffers
                    or (target.on_disk and target.execution.type != "cpu"),
                    module_name=name,
                    skip_keys=skip_keys,
                )
                return
            for child_name, child in module.named_children():
                visit(f"{name}.{child_name}" if name else child_name, child)
            if any(True for _ in module.named_parameters(recurse=False)) or any(
                True for _ in module.named_buffers(recurse=False)
            ):
                # A tensor-level rule is more specific than this module's (or
                # the root) rule, so it decides where the module's own tensors
                # execute. ``module_target`` raises when the module's tensors
                # disagree instead of silently collapsing them onto the root.
                own = placement.module_target(model, name)
                if own.offloaded:
                    raise PlacementError(
                        f"`{name}` has an offloaded target ({own}) but a child with a "
                        "different target; a mixed offloaded subtree is not representable. "
                        "Give the whole subtree one target."
                    )
                add_hook_to_module(
                    module,
                    AlignDevicesHook(execution_device=own.execution, skip_keys=skip_keys),
                    append=True,
                )

        for child_name, child in model.named_children():
            visit(child_name, child)
        return model


def _retie(model: nn.Module, tied: List[List[str]], preferred: Set[str]) -> None:
    """Re-tie each group to the member that was just placed/loaded.

    After a placement only the de-duplicated member of a tied group moves; the
    other names still point at the stale tensor, so the source must be chosen
    by what was placed, not by name order.
    """

    for group in tied:
        source_name = next((name for name in group if name in preferred), None)
        if source_name is None:
            source_name = next(
                (name for name in group if recursive_getattr(model, name).device.type != "meta"), None
            )
        if source_name is None:
            continue
        source = recursive_getattr(model, source_name)
        for name in group:
            if name == source_name:
                continue
            owner_name, _, leaf = name.rpartition(".")
            owner = recursive_getattr(model, owner_name) if owner_name else model
            setattr(owner, leaf, source)


def _checkpoint_tensors_equal(
    first_name: str,
    first_ref: TensorRef,
    second_name: str,
    second_ref: TensorRef,
) -> Optional[bool]:
    """Compare two checkpoint tensors through bounded slices."""

    if tuple(first_ref.shape) != tuple(second_ref.shape) or first_ref.dtype != second_ref.dtype:
        return False
    if first_ref.path == second_ref.path and first_name == second_name:
        return True
    from ..utils.tied_weights import tensors_equal_in_chunks
    from .reader import safe_open

    try:
        with safe_open(first_ref.path, framework="pt", device="cpu") as first_handle, safe_open(
            second_ref.path, framework="pt", device="cpu"
        ) as second_handle:
            return tensors_equal_in_chunks(
                first_handle.get_slice(first_name),
                second_handle.get_slice(second_name),
            )
    except Exception:
        return None


_TIED_LOAD_COMPARE_WINDOW_BYTES = 2 * 1024**2


def _loaded_tensors_equal(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Compare materialized tensors in bounded slices.

    A full ``torch.equal`` allocates a temporary mask for the whole tensor.
    Tied embedding and head tables are among the largest model tensors, so a
    single comparison can spike device memory by one byte per element.
    """

    if first.dim() == 0:
        return bool(torch.equal(first, second))
    if first.numel() == 0:
        return True
    if first.dim() == 1:
        step = max(1, _TIED_LOAD_COMPARE_WINDOW_BYTES // max(1, first.element_size()))
        for start in range(0, first.shape[0], step):
            end = min(start + step, first.shape[0])
            if not torch.equal(first[start:end], second[start:end]):
                return False
        return True
    row_bytes = max(1, first[0].numel() * first.element_size())
    step = max(1, _TIED_LOAD_COMPARE_WINDOW_BYTES // row_bytes)
    for start in range(0, first.shape[0], step):
        end = min(start + step, first.shape[0])
        if not torch.equal(first[start:end], second[start:end]):
            return False
    return True


def _materialized_pair_equal(
    model: nn.Module,
    first_name: str,
    second_name: str,
    stored_shape: Tuple[int, ...],
    stored_dtype: torch.dtype,
) -> Optional[bool]:
    """Compare two materialized slots only when their loaded dtype is a lossless cast."""

    from ..utils.tied_weights import is_lossless_dtype_cast

    try:
        first = recursive_getattr(model, first_name)
        second = recursive_getattr(model, second_name)
    except AttributeError:
        return None
    if (
        not torch.is_tensor(first)
        or not torch.is_tensor(second)
        or first.device.type == "meta"
        or second.device.type == "meta"
    ):
        return None
    if (
        first.device != second.device
        or first.dtype != second.dtype
        or tuple(first.shape) != stored_shape
        or tuple(second.shape) != stored_shape
        or not is_lossless_dtype_cast(stored_dtype, first.dtype)
    ):
        return None
    return _loaded_tensors_equal(first, second)


def _compare_tied_pair(
    model: nn.Module,
    first_name: str,
    second_name: str,
    runtime_sources: Dict[str, Tuple[str, TensorRef]],
    *,
    cache: Dict[Tuple[str, str], Optional[bool]],
) -> Optional[bool]:
    """Compare two runtime parameter names against their original checkpoint tensors.

    Materialized tensor equality is used as a fast path only when both slots
    are materialized on the same device with a lossless cast from the stored
    checkpoint dtype. For lossy casts (such as FP32 -> FP16/BF16) or meta/disk
    slots, bounded slice comparison reads the original checkpoint tensors.
    """

    if first_name == second_name:
        return True
    key = (first_name, second_name) if first_name < second_name else (second_name, first_name)
    if key in cache:
        return cache[key]

    first_src = runtime_sources.get(first_name)
    second_src = runtime_sources.get(second_name)
    if first_src is None or second_src is None:
        cache[key] = None
        return None

    first_ckpt_name, first_ref = first_src
    second_ckpt_name, second_ref = second_src
    stored_shape = tuple(first_ref.shape)
    if stored_shape != tuple(second_ref.shape) or first_ref.dtype != second_ref.dtype:
        cache[key] = False
        return False
    if first_ref.path == second_ref.path and first_ckpt_name == second_ckpt_name:
        cache[key] = True
        return True

    result = _materialized_pair_equal(
        model, first_name, second_name, stored_shape, first_ref.dtype
    )
    if result is None:
        result = _checkpoint_tensors_equal(
            first_ckpt_name, first_ref, second_ckpt_name, second_ref
        )
    cache[key] = result
    return result


def _separate_tied_group(model: nn.Module, group: List[str]) -> None:
    """Give each member of a group its own Parameter when the group stays untied."""

    first = recursive_getattr(model, group[0])
    for name in group[1:]:
        current = recursive_getattr(model, name)
        if current is not first:
            continue
        replacement = (
            torch.empty(current.shape, dtype=current.dtype, device="meta")
            if current.device.type == "meta"
            else current.detach().clone()
        )
        set_module_tensor_to_device(model, name, replacement.device, value=replacement)


def _loaded_tie_source(
    name: str,
    declared: Dict[str, str],
    loaded: Set[str],
) -> Optional[str]:
    """Follow declared ties from an omitted member to a loaded member."""

    seen = set()
    current = name
    while current not in seen:
        if current in loaded:
            return current
        seen.add(current)
        source = declared.get(current)
        if source is None:
            return None
        current = source
    return None


def _retie_loaded_groups(
    model: nn.Module,
    tied: List[List[str]],
    loaded: Set[str],
    runtime_sources: Dict[str, Tuple[str, TensorRef]],
    *,
    in_scope: Optional[Callable[[str], bool]] = None,
    skipped: frozenset = frozenset(),
) -> None:
    """Resolve declared ties before re-tying and stamp the load snapshot.

    A shell is tied before its checkpoint is loaded. When the checkpoint stores
    both members of a declared tie with distinct stored values (including small
    differences that a lossy dtype cast such as FP32 -> FP16/BF16 rounds
    together), the members must remain independent parameters and the resolved
    tie snapshot must drop that pair. Disk-offloaded meta slots also need to be
    separated explicitly. Members omitted by the checkpoint follow their
    declared source so a partial duplicate set does not leave them on meta or a
    stale shared placeholder.
    """

    from ..utils.tied_weights import (
        _declared_tied_weights_keys,
        _get_parameter_or_buffer,
        resolve_tied_weights_keys,
        stamp_tied_weights_keys,
    )

    pair_cache: Dict[Tuple[str, str], Optional[bool]] = {}
    declared_ties = _declared_tied_weights_keys(model)
    resolved: Optional[Dict[str, str]] = None

    if declared_ties and (
        in_scope is None
        or any(in_scope(target) or in_scope(source) for target, source in declared_ties.items())
    ):
        def _has_tensor(name: str) -> Optional[bool]:
            if name in skipped or (in_scope is not None and not in_scope(name)):
                return None
            return name in runtime_sources

        def _tensors_equal(target: str, source: str) -> Optional[bool]:
            if (
                target in skipped
                or source in skipped
                or (in_scope is not None and (not in_scope(target) or not in_scope(source)))
            ):
                return None
            return _compare_tied_pair(model, target, source, runtime_sources, cache=pair_cache)

        resolved = resolve_tied_weights_keys(
            model,
            checkpoint_has_tensor=_has_tensor,
            checkpoint_tensors_equal=_tensors_equal,
        )

    retie: List[List[str]] = []
    tie_map = resolved if resolved is not None else declared_ties
    for group in tied:
        loaded_members = [name for name in group if name in loaded]
        if len(loaded_members) < 2:
            retie.append(group)
            continue

        clusters: List[List[str]] = []
        for member in loaded_members:
            placed = False
            for cluster in clusters:
                comparison = _compare_tied_pair(
                    model, cluster[0], member, runtime_sources, cache=pair_cache
                )
                if comparison is not False:
                    cluster.append(member)
                    placed = True
                    break
            if not placed:
                clusters.append([member])

        if len(clusters) == 1:
            retie.append(group)
            continue

        _separate_tied_group(model, [cluster[0] for cluster in clusters])
        for cluster in clusters:
            if len(cluster) > 1:
                retie.append(cluster)

        unloaded_members = [name for name in group if name not in loaded]
        if unloaded_members:
            loaded_set = set(loaded_members)
            fallback = loaded_members[0]
            for name in unloaded_members:
                source_name = _loaded_tie_source(name, tie_map, loaded_set) or fallback
                _retie(model, [[source_name, name]], {source_name})

    _retie(model, retie, loaded)

    if resolved is not None:
        # Scoped reads and in-place loads can leave independent slots even
        # when the checkpoint provides no evidence against a declared tie.
        # Record only aliases actually established by the load.
        shared = {}
        for target, source in resolved.items():
            target_value = _get_parameter_or_buffer(model, target)
            if target_value is not None and target_value is _get_parameter_or_buffer(model, source):
                shared[target] = source
        stamp_tied_weights_keys(model, shared)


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


def _validate_projection_bias(model, report, planned):
    """Validate mapped keys before either loader copies its first tensor."""
    for names, policy in (
        (report.missing, ProjectionBias.REQUIRED),
        (report.unexpected, ProjectionBias.FORBIDDEN),
    ):
        for key in names:
            path, separator, leaf = key.rpartition(".")
            if leaf != "bias":
                continue
            # A partial load of other modules does not own this projection.
            if policy is ProjectionBias.REQUIRED and f"{path}{separator}qweight" not in planned:
                continue
            try:
                module = model.get_submodule(path)
            except AttributeError:
                continue
            if getattr(module, "projection_bias", None) is policy:
                raise RuntimeError(f"Checkpoint bias mismatch: {key} is {policy.value} by its source projection.")


def load_into_existing(model, src, *, strict: bool = False, key_converter=None, skip=()) -> LoadReport:
    """Copy each checkpoint tensor onto the device and dtype its model tensor already has.

    For models whose tensors are already materialized where they belong (no
    placement to apply); a meta tensor is filled on CPU.
    """

    report = LoadReport()
    tied = find_tied_parameters(model)
    state = model.state_dict()
    skip = frozenset(skip)
    index = _selected_checkpoint_index(src)
    plan: Dict[str, List[str]] = {}
    runtime_names: Dict[str, str] = {}
    runtime_sources: Dict[str, Tuple[str, TensorRef]] = {}
    owners: Dict[str, str] = {}
    for source, ref in index.refs.items():
        runtime = key_converter(source) if key_converter is not None else source
        if runtime is None or runtime in skip:
            continue
        current = state.get(runtime)
        if current is None:
            report.unexpected.append(runtime)
            continue
        _validate_checkpoint_assignment(owners, runtime, ref, current)
        plan.setdefault(ref.path, []).append(source)
        runtime_names[source] = runtime
        runtime_sources[runtime] = (source, ref)

    # A tied parameter is stored once in the checkpoint, under either member's
    # name. Loading one member re-ties the group, so the other names are not
    # missing. If no member was loaded, the group is genuinely missing.
    planned = set(owners)
    tied_aliases = {
        name
        for group in tied
        for name in group
        if any(member in planned for member in group)
    }
    report.missing = sorted(set(state) - planned - tied_aliases - skip)
    _validate_projection_bias(model, report, planned)
    if strict and (report.missing or report.unexpected):
        raise RuntimeError(f"Strict load failed: missing={report.missing[:8]} unexpected={report.unexpected[:8]}")

    for names in plan.values():
        for ref, value in index.load(names):
            runtime = runtime_names[ref.name]
            device = state[runtime].device
            if device.type == "meta":
                device = torch.device("cpu")
            set_module_tensor_to_device(model, runtime, device, value=value)
            report.loaded.append(runtime)
        gc.collect()
    loaded = set(report.loaded)
    _retie_loaded_groups(model, tied, loaded, runtime_sources, skipped=skip)
    return report

