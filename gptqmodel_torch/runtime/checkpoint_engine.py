# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned checkpoint conversion engine.

Ports describe released-checkpoint renames and tensor reshapes with
``WeightRenaming``, ``PrefixChange`` and ``WeightConverter``. This module
applies those transforms while materializing a state dict into a model. The
conversion mapping tables live in ``.conversion_mapping``. Classification here
stays duck-typed so framework transform instances also work.
"""

from __future__ import annotations

import os
import traceback
from bisect import bisect_right, insort_right
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from itertools import repeat
from typing import Any

import pcre
import torch

from gptqmodel_torch.init_state import mark_initialized

from .conversion_ops import ConversionOps
from .conversion_utils import (
    _ComponentCache,
    apply_converters,
    apply_renamings,
    build_glob_alternation,
    dot_natural_key,
)
from .logging import get_logger
from .sharding import DtensorShardOperation, _dtensor_from_local_like


logger = get_logger(__name__)

GLOBAL_WORKERS = min(4, os.cpu_count() or 4)


@dataclass
class LoadStateDictInfo:
    """Mutable container for state-dict loading results and diagnostics."""

    missing_keys: set[str]
    unexpected_keys: set[str]
    mismatched_keys: set[tuple[str, tuple[int], tuple[int]]]
    error_msgs: list[str]
    conversion_errors: dict[str, str]
    skipped_pp_keys: set[str]

    def missing_and_mismatched(self):
        return self.missing_keys | {key[0] for key in self.mismatched_keys}

    def to_dict(self):
        return {
            "missing_keys": self.missing_keys,
            "unexpected_keys": self.unexpected_keys,
            "mismatched_keys": self.mismatched_keys,
            "error_msgs": self.error_msgs,
        }


def is_weight_converter(transform) -> bool:
    """Whether ``transform`` fans checkpoint tensors in or out."""
    return hasattr(transform, "operations") and hasattr(transform, "source_patterns")


def is_weight_renaming(transform) -> bool:
    """Whether ``transform`` only renames keys."""
    return not is_weight_converter(transform) and hasattr(transform, "rename_source_key")


def is_prefix_change(transform) -> bool:
    return hasattr(transform, "prefix_to_add") or hasattr(transform, "prefix_to_remove")


def _is_env_variable_true(name: str) -> bool:
    return os.getenv(name, "false").lower() in ("true", "1", "y", "yes", "on")


def _expand_device_map(device_map: dict | None, param_names: list[str]) -> dict:
    return {name: _get_device(device_map, name) for name in param_names}


def _get_device(device_map: dict | None, param_name: str, valid_torch_device: bool = False):
    """Resolve the exact parameter or its closest mapped parent module."""
    if not device_map:
        return "cpu"
    device = device_map.get("", "cpu")
    if len(device_map) != 1 or "" not in device_map:
        path = param_name
        while path:
            if path in device_map:
                device = device_map[path]
                break
            path = path.rpartition(".")[0]
    if valid_torch_device and device == "disk":
        return "cpu"
    return device


def _is_dtensor(tensor) -> bool:
    # DTensor parameters retain their tensor subclass.
    if type(tensor) is torch.Tensor or type(tensor) is torch.nn.Parameter:
        return False
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return False
    return isinstance(tensor, DTensor)


def _process_target_pattern(pattern: str) -> tuple[str, str | None]:
    # When an exact rename is reversed, its anchors describe the match,
    # never the tensor name written back to the checkpoint.
    if pattern.startswith("^"):
        pattern = pattern[1:].removesuffix("$")
    pattern = pcre.sub(r"\(\?.+?\)?\)", "", pattern)
    capturing_group_match = pcre.search(r"\(.+?\)", pattern)
    captured_group = None
    if capturing_group_match:
        captured_group = capturing_group_match.group(0)
        pattern = pattern.replace(captured_group, r"\1", 1)
    pattern = pattern.replace(r"\.", ".")
    return pattern, captured_group


def _process_source_pattern(source_pattern: str, target_pattern: str) -> str:
    if target_pattern.startswith("^"):
        source_pattern = f"^{source_pattern}" if not source_pattern.startswith("^") else source_pattern
        if target_pattern.endswith("$") and not source_pattern.endswith("$"):
            source_pattern += "$"
    return source_pattern


class WeightTransform:
    __slots__ = (
        "source_patterns",
        "target_patterns",
        "compiled_sources",
        "distributed_operation",
        "quantization_operation",
        "collected_tensors",
        "layer_targets",
        "_original_source_patterns",
        "_original_target_patterns",
        "_was_used",
        "scope_prefix",
        "base_model_prefix",
    )

    def __init__(
        self, source_patterns: str | list[str], target_patterns: str | list[str], *, _resolved: bool = False
    ):
        self.source_patterns = source_patterns
        self.target_patterns = target_patterns
        self._original_source_patterns = list(self.source_patterns)
        self._original_target_patterns = list(self.target_patterns)

        self.distributed_operation: Any = None
        self.quantization_operation: ConversionOps | None = None
        self.collected_tensors: dict[str, list[Future]] = defaultdict(list)
        self.layer_targets: dict[str, set[str]] = defaultdict(set)
        self._was_used = False
        self.scope_prefix: str | None = None
        self.base_model_prefix: str | None = None

        # Load-local mappings already have literal keys and never perform a match.
        if _resolved:
            self.compiled_sources = None
            return

        target_capturing_groups: list[str] = []
        for i, pattern in enumerate(self.target_patterns):
            self.target_patterns[i], captured_group = _process_target_pattern(pattern)
            if captured_group is not None:
                target_capturing_groups.append(captured_group)

        unique_capturing_groups = set(target_capturing_groups)
        if len(unique_capturing_groups) > 1:
            raise ValueError(
                f"Multiple different capturing groups found in target_patterns: {unique_capturing_groups}. "
                f"All target patterns must use the same capturing group pattern."
            )
        unique_capturing_group = unique_capturing_groups.pop() if unique_capturing_groups else None

        for i, pattern in enumerate(self.source_patterns):
            if r"\1" in pattern:
                if unique_capturing_group is None:
                    raise ValueError(
                        f"Source pattern '{pattern}' contains \\1 backreference, but no capturing groups "
                        f"found in target_patterns."
                    )
                pattern = pattern.replace(r"\1", unique_capturing_group, 1)
            if len(self.source_patterns) == len(self.target_patterns):
                pattern = _process_source_pattern(pattern, self._original_target_patterns[i])
            self.source_patterns[i] = pattern

        branches = []
        for i, source_pattern in sorted(enumerate(self.source_patterns), key=lambda item: -len(item[1])):
            group_name = f"g{i}"
            pattern = source_pattern.replace("*.", r".*\.")
            if pcre.search(r"[a-zA-Z0-9]$", pattern):
                pattern += r"(?!\w)"
            branches.append(f"(?P<{group_name}>{pattern})")
        self.compiled_sources = pcre.compile("|".join(branches))

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(source_patterns={self.source_patterns}, "
            f"target_patterns={self.target_patterns})"
        )

    def __setattr__(self, name, value):
        if name in ("source_patterns", "target_patterns"):
            if hasattr(self, name):
                raise ValueError(f"Cannot assign to field {name}, you should create a new instance")
            if isinstance(value, str):
                value = [value]
            else:
                value = list(value)
        object.__setattr__(self, name, value)

    def add_tensor(self, target_key: str, source_key: str, source_pattern: str, future):
        self.collected_tensors[source_pattern].append(future)
        self.layer_targets[target_key].add(source_key)

    def _scoped_match(self, source_key: str):
        key_to_match = source_key
        prefix = None
        if self.scope_prefix is not None:
            scope_prefix = f"{self.scope_prefix}." if self.scope_prefix != "" else ""
            base_model_prefix = f"{self.base_model_prefix}." if self.base_model_prefix != "" else ""
            if source_key.startswith(base_model_prefix + scope_prefix):
                prefix = base_model_prefix + scope_prefix
            elif source_key.startswith(scope_prefix):
                prefix = scope_prefix
            else:
                return None
            key_to_match = source_key.removeprefix(prefix)

        match_object = self.compiled_sources.search(key_to_match)
        if match_object is None:
            return None
        # Each alternative closes its named wrapper after any nested captures.
        group_name = match_object.lastgroup
        start, end = match_object.span()
        return (prefix or "") + key_to_match[:start], key_to_match[end:], match_object, group_name

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        matched = self._scoped_match(source_key)
        if matched is None:
            return source_key, None

        before, after, match_object, matching_group_name = matched
        self._was_used = True

        source_pattern_that_matched = self.source_patterns[int(matching_group_name[1:])]
        replacement = self.target_patterns[0]
        if r"\1" in replacement:
            replaced_group_idx = self.compiled_sources.groupindex[matching_group_name] + 1
            replacement = replacement.replace(r"\1", match_object.group(replaced_group_idx))

        renamed_key = before + replacement + after
        return renamed_key, source_pattern_that_matched

    def reverse_transform(self) -> WeightTransform:
        if self.quantization_operation is not None:
            raise ValueError("Cannot reverse the transform with TP or quantization")

        kwargs = {}
        if hasattr(self, "operations"):
            kwargs["operations"] = [op.reverse_op for op in self.operations[::-1]]
        return self.copy(self._original_target_patterns, self._original_source_patterns, **kwargs)

    def copy(self, source_patterns, target_patterns, **kwargs) -> WeightTransform:
        copy = self.__class__(source_patterns=source_patterns, target_patterns=target_patterns, **kwargs)
        copy.scope_prefix, copy.base_model_prefix = self.scope_prefix, self.base_model_prefix
        return copy

    def materialize_tensors(self) -> dict[str, list[torch.Tensor]]:
        collected_tensors = {}
        for key in list(self.collected_tensors.keys()):
            tensors = self.collected_tensors.pop(key)
            if isinstance(tensors[0], Future):
                tensors = [value for future in tensors if (value := future.result()) is not None]
            elif callable(tensors[0]):
                tensors = [value for func in tensors if (value := func()) is not None]
            collected_tensors[key] = tensors
        return collected_tensors

    def was_used(self) -> bool:
        return self._was_used


class WeightRenaming(WeightTransform):
    __slots__ = ()

    def convert(self, layer_name: str, model=None, config=None, hf_quantizer=None, loading_info=None):
        collected_tensors = self.materialize_tensors()
        target_key = self.target_patterns[0]
        collected_tensors = {target_key: collected_tensors[self.source_patterns[0]]}

        if hf_quantizer is not None and self.quantization_operation is not None:
            with log_conversion_errors(
                layer_name, loading_info, (len(collected_tensors), layer_name), self.quantization_operation
            ):
                collected_tensors = self.quantization_operation.convert(
                    collected_tensors,
                    source_patterns=self.source_patterns,
                    target_patterns=self.target_patterns,
                    full_layer_name=target_key,
                    model=model,
                    config=config,
                    missing_keys=loading_info.missing_keys if loading_info else None,
                )
        return collected_tensors


class PrefixChange(WeightRenaming):
    __slots__ = ("prefix_to_add", "prefix_to_remove", "model_prefix")

    def __init__(
        self, prefix_to_add: str | None = None, prefix_to_remove: str | None = None, model_prefix: str | None = None
    ):
        if (prefix_to_add is None) ^ (prefix_to_remove is not None):
            raise ValueError("You must provide only one of `prefix_to_add` and `prefix_to_remove`")

        self.prefix_to_add = prefix_to_add
        self.prefix_to_remove = prefix_to_remove
        self.model_prefix = "" if model_prefix is None else model_prefix
        prefix = rf"{self.model_prefix}\." if self.model_prefix != "" else ""

        if prefix_to_add is not None:
            super().__init__(
                source_patterns=rf"^{prefix}(?:(?!{prefix_to_add}\.))(.+)",
                target_patterns=rf"{prefix}{prefix_to_add}\.\1",
            )
        else:
            super().__init__(
                source_patterns=rf"^{prefix}{prefix_to_remove}\.(.+)",
                target_patterns=rf"{prefix}\1",
            )

    def reverse_transform(self) -> WeightTransform:
        if self.quantization_operation is not None:
            raise ValueError("Cannot reverse the transform with TP or quantization")
        result = PrefixChange(
            prefix_to_add=self.prefix_to_remove,
            prefix_to_remove=self.prefix_to_add,
            model_prefix=self.model_prefix,
        )
        result.scope_prefix = self.scope_prefix
        result.base_model_prefix = self.base_model_prefix
        return result


class GroupWeightRename(WeightRenaming):
    """Apply paired renames activated by the first ("guard") source pattern."""

    __slots__ = ("_active",)

    def __init__(self, source_patterns: list[str], target_patterns: list[str]):
        if len(source_patterns) != len(target_patterns):
            raise ValueError(
                "GroupWeightRename requires N:N length matching, but found "
                f"len(source_patterns)={len(source_patterns)} != len(target_patterns)={len(target_patterns)}"
            )
        super().__init__(source_patterns=source_patterns, target_patterns=target_patterns)
        self._active = None

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        matched = self._scoped_match(source_key)
        if matched is None:
            return source_key, None

        before, after, match_object, matching_group_name = matched
        group_index = int(matching_group_name[1:])

        if group_index == 0:
            self._active = True
        elif not self._active:
            return source_key, None

        self._was_used = True
        replacement = self.target_patterns[group_index]
        if pcre.search(r"\\\d", replacement):
            group_start = self.compiled_sources.groupindex[matching_group_name]
            replacement = pcre.sub(
                r"\\(\d+)",
                lambda match: match_object.group(group_start + int(match.group(1))),
                replacement,
            )
        renamed_key = before + replacement + after
        return renamed_key, self.source_patterns[group_index]

    def reverse_transform(self) -> GroupWeightRename:
        pairs = sorted(zip(self._original_target_patterns, self._original_source_patterns))
        reversed_srcs = [pair[0] for pair in pairs]
        reversed_tgts = [pair[1] for pair in pairs]
        result = GroupWeightRename(source_patterns=reversed_srcs, target_patterns=reversed_tgts)
        result.scope_prefix = self.scope_prefix
        result.base_model_prefix = self.base_model_prefix
        return result


class Inkling2IndexOffsetWeightRename(WeightRenaming):
    """Rename with a captured index shifted by ``offset``."""

    __slots__ = ("offset",)

    def __init__(self, source_patterns: str | list[str], target_patterns: str | list[str], offset: int):
        self.offset = offset
        super().__init__(source_patterns=source_patterns, target_patterns=target_patterns)

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        matched = self._scoped_match(source_key)
        if matched is None:
            return source_key, None

        before, after, match_object, matching_group_name = matched
        self._was_used = True
        index = int(match_object.group(self.compiled_sources.groupindex[matching_group_name] + 1))
        replacement = self.target_patterns[0].replace(r"\1", str(index + self.offset))
        renamed_key = before + replacement + after
        return renamed_key, self.source_patterns[int(matching_group_name[1:])]

    def reverse_transform(self) -> Inkling2IndexOffsetWeightRename:
        return self.copy(self._original_target_patterns, self._original_source_patterns, offset=-self.offset)


class LayerPairCollapse(WeightRenaming):
    """Collapse two-block attention/mlp layer checkpoints into single layers."""

    __slots__ = ()
    pattern = pcre.compile(r"layers\.(\d+)\.(mixer|attn_alpha|mlp_alpha)(?=\.|$)")

    def __init__(self):
        super().__init__(source_patterns=r"layers\.(\d+)", target_patterns=r"layers.\1")

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        match = self.pattern.search(source_key)
        if match is None:
            return source_key, None
        self._was_used = True
        index, name = int(match[1]), match[2]
        name = {"attn_alpha": "lambda_1", "mlp_alpha": "lambda_2"}.get(name, ("self_attn", "mlp")[index % 2])
        renamed = f"layers.{index // 2}.{name}"
        return source_key[: match.start()] + renamed + source_key[match.end() :], self.source_patterns[0]

    def reverse_transform(self) -> WeightTransform:
        return self


class WeightConverter(WeightTransform):
    __slots__ = ("operations", "force_cpu")

    def __init__(
        self,
        source_patterns: str | list[str],
        target_patterns: str | list[str],
        operations: list[ConversionOps],
        force_cpu: bool = False,
    ):
        super().__init__(source_patterns, target_patterns)
        self.operations = operations
        self.force_cpu = force_cpu

        if bool(len(self.source_patterns) - 1) + bool(len(self.target_patterns) - 1) >= 2:
            if not any(op.supports_many_to_many for op in self.operations):
                raise ValueError(
                    f"source keys={self.source_patterns}, target_patterns={self.target_patterns} but you can only "
                    f"have one to many, one to one or many to one."
                )
        if not self.operations:
            raise ValueError("WeightConverter requires at least one operation.")

    def copy(self, source_patterns, target_patterns, **kwargs) -> WeightConverter:
        kwargs.setdefault("force_cpu", self.force_cpu)
        return super().copy(source_patterns, target_patterns, **kwargs)

    def convert(self, layer_name: str, model=None, config=None, hf_quantizer=None, loading_info=None):
        collected_tensors = self.materialize_tensors()

        for op in self.operations:
            with log_conversion_errors(layer_name, loading_info, (len(collected_tensors), layer_name), op):
                collected_tensors = op.convert(
                    collected_tensors,
                    source_patterns=self.source_patterns,
                    target_patterns=self.target_patterns,
                    full_layer_name=layer_name,
                    model=model,
                    config=config,
                    missing_keys=loading_info.missing_keys if loading_info else None,
                )

        full_name = layer_name
        if "*." in layer_name:
            full_name = layer_name.replace("*.", "0.")

        # The first matching output determines the scope for all siblings.
        for key in collected_tensors:
            if key and key == full_name:
                collected_tensors = dict(collected_tensors)
                break
            if key in full_name:
                prefix, _, suffix = full_name.partition(key)
                collected_tensors = {prefix + k + suffix: v for k, v in collected_tensors.items()}
                break

        if hf_quantizer is not None and self.quantization_operation is not None:
            with log_conversion_errors(
                layer_name, loading_info, (len(collected_tensors), layer_name), self.quantization_operation
            ):
                collected_tensors = self.quantization_operation.convert(
                    collected_tensors,
                    source_patterns=self.source_patterns,
                    target_patterns=self.target_patterns,
                    full_layer_name=layer_name,
                    config=config,
                    model=model,
                    missing_keys=loading_info.missing_keys if loading_info else None,
                )
        return collected_tensors


def _copy_converter_for_load(converter):
    if type(converter) is WeightConverter:
        # Matching has finished for this destination. Only the compiled pattern
        # is shared, so operations and collection state stay local to the copy.
        pattern = converter.compiled_sources
        memo = {id(pattern): pattern}
        # Empty built-in collections have no nested state to copy recursively.
        for table in (converter.collected_tensors, converter.layer_targets):
            if type(table) is defaultdict and not table and (table.default_factory is list or table.default_factory is set):
                memo[id(table)] = table.copy()
        # Pattern lists are mutable, but plain strings can be shared.
        for patterns in (
            converter.source_patterns, converter.target_patterns,
            converter._original_source_patterns, converter._original_target_patterns,
        ):
            if type(patterns) is list and all(type(item) is str for item in patterns):
                memo[id(patterns)] = patterns.copy()
        return deepcopy(converter, memo)
    return deepcopy(converter)


def _materialize_copy(tensor: torch.Tensor, device=None, dtype=None) -> torch.Tensor:
    tensor = tensor[...]
    if type(tensor) is torch.Tensor and device == "cpu" and tensor.is_cpu and tensor.dtype is dtype:
        return tensor
    if dtype is not None or device is not None:
        tensor = tensor.to(device=device, dtype=dtype)
    return tensor


def spawn_materialize(thread_pool, tensor, device=None, dtype=None, sharding_op=None, tensor_idx=None):
    schedule = partial if thread_pool is None else thread_pool.submit
    if sharding_op is not None:
        return schedule(sharding_op.shard_tensor, tensor, tensor_idx=tensor_idx, device=device, dtype=dtype)
    return schedule(_materialize_copy, tensor, device, dtype)


@contextmanager
def log_conversion_errors(first_target_key: str, loading_info, extras=None, op=None):
    try:
        yield
    except Exception as e:
        if loading_info is None:
            raise

        def _format_op_name(curr_op):
            if curr_op is None:
                return None
            if isinstance(curr_op, (list, tuple, set)):
                names = [o.__class__.__name__ for o in curr_op if o is not None]
                return ", ".join(names) if names else None
            return curr_op.__class__.__name__

        op_name = _format_op_name(op)
        tb_str = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        if isinstance(extras, tuple) and len(extras) == 2:
            length, target_keys = extras
            descriptor = f"{op_name} " if op_name else ""
            loading_info.conversion_errors[first_target_key] = (
                f"{tb_str}{e}\nError: {descriptor}on tensors destined for {target_keys}. Ckpt contains: {length}"
            )
        elif isinstance(extras, str):
            suffix = f" via {op_name}" if op_name else ""
            loading_info.conversion_errors[first_target_key] = (
                f"{tb_str}{e}\nError{suffix} when processing parameter {extras}"
            )
        elif extras is None and op_name:
            loading_info.conversion_errors[first_target_key] = f"{op_name}: {e}"
        else:
            loading_info.conversion_errors[first_target_key] = f"{extras} |Error: {e}"
        raise SkipParameters()


class SkipParameters(Exception):
    pass


def _checkpoint_owner(model, path):
    """Resolve live children once per segment, preserving custom module routing."""
    resolve = model.get_submodule
    if getattr(resolve, "__func__", None) is not torch.nn.Module.get_submodule:
        return resolve(path)
    module = model
    for segment in path.split("."):
        module = getattr(module, segment, None)
        if not isinstance(module, torch.nn.Module):
            # Preserve PyTorch diagnostics for invalid paths.
            return resolve(path)
    return module


@torch.no_grad()
def set_param_for_module(model, target_name: str, param_value: torch.Tensor, loading_info, hf_quantizer):
    module_path, _, param_name = target_name.rpartition(".")
    module_obj = _checkpoint_owner(model, module_path) if module_path else model

    if param_name == torch.nn.modules.module._EXTRA_STATE_KEY_SUFFIX:
        module_obj.set_extra_state(param_value)
        loading_info.missing_keys.discard(target_name)
        return

    ref = getattr(module_obj, param_name)
    if ref is None:
        loading_info.unexpected_keys.add(target_name)
    else:
        distributed = _is_dtensor(ref)
        if not isinstance(param_value, torch.nn.Parameter) and not distributed:
            if param_name not in module_obj._buffers:
                param_value = torch.nn.Parameter(param_value, requires_grad=param_value.is_floating_point())

        loading_info.missing_keys.discard(target_name)
        expected_shape = ref._local_tensor.shape if distributed else ref.shape

        if (
            ref is not None
            and param_value.shape != expected_shape
            and (hf_quantizer is None or not hf_quantizer.param_needs_quantization(model, target_name))
        ):
            loading_info.mismatched_keys.add((target_name, param_value.shape, expected_shape))
        else:
            if distributed:
                local_param = param_value.detach() if isinstance(param_value, torch.nn.Parameter) else param_value
                dtensor_param = _dtensor_from_local_like(local_param, ref)
                param_value = torch.nn.Parameter(
                    dtensor_param, requires_grad=ref.requires_grad and dtensor_param.is_floating_point()
                )
            mark_initialized(param_value)
            setattr(module_obj, param_name, param_value)


def offload_and_maybe_resave_param(
    target_name: str, param, loading_info, disk_offload_folder, disk_offload_index, applied_ops
) -> dict:
    loading_info.missing_keys.discard(target_name)
    if target_name not in disk_offload_index or is_weight_converter(applied_ops):
        from ..weight_store import offload_weight

        if disk_offload_folder is None:
            raise ValueError(
                "The current `device_map` had weights offloaded to the disk, which needed to be re-saved. "
                "Please provide an `offload_folder` for them."
            )
        disk_offload_index = offload_weight(param, target_name, disk_offload_folder, disk_offload_index)
    return disk_offload_index


def _resolve_base_prefix(key, prefix, meta_state_dict):
    stripped = key.removeprefix(prefix)
    if stripped != key and meta_state_dict.get(stripped) is not None:
        return stripped
    prefixed = prefix + key
    return prefixed if meta_state_dict.get(prefixed) is not None else key


def rename_source_key(
    source_key: str,
    weight_renamings: list,
    weight_converters: list,
    base_model_prefix: str | None = None,
    meta_state_dict: dict | None = None,
    reverse: bool = False,
) -> tuple[str, str | None]:
    if not reverse:
        renamed_key = apply_renamings(source_key, weight_renamings)
        renamed_key, converter_source_pattern = apply_converters(renamed_key, weight_converters)
    else:
        renamed_key, converter_source_pattern = apply_converters(source_key, weight_converters)
        renamed_key = apply_renamings(renamed_key, weight_renamings)

    if base_model_prefix and meta_state_dict is not None:
        renamed_key = _resolve_base_prefix(renamed_key, base_model_prefix + ".", meta_state_dict)

    return renamed_key, converter_source_pattern


def _add_unmatched_checkpoint_key(key: str, model, loading_info) -> None:
    stage = getattr(model, "_pp_stage", None)
    if stage is None:
        loading_info.unexpected_keys.add(key)
        return

    base_model = getattr(model, model.base_model_prefix)
    owner_rank = stage.find_rank_for_key(key, len(base_model.layers), model.base_model_prefix)
    if owner_rank is not None and owner_rank != stage.pp_rank:
        loading_info.skipped_pp_keys.add(key)
    else:
        loading_info.unexpected_keys.add(key)


def _source_prefixes(original, renamed):
    """Infer a substitution at complete dotted component boundaries."""
    old, new = original.split("."), renamed.split(".")
    if old[-1] != new[-1]:
        return "", ""
    while old and new and old[-1] == new[-1]:
        old.pop()
        new.pop()
    return (".".join(old) + "." if old else "", ".".join(new) + "." if new else "")


def _direct_checkpoint_keys(state_dict):
    """Avoid retaining all natural keys when the mapping is already ordered."""
    cache = _ComponentCache()
    previous = []
    for index, name in enumerate(state_dict):
        current = cache.natural_key(name)
        if current < previous:
            # Sorting retains a key per name. Tuples avoid spare list capacity.
            def key(path):
                return tuple(cache.natural_key(path))

            remaining = len(state_dict) - index
            short = remaining <= 32 and index >= 64
            if short or remaining * 8 <= len(state_dict):
                names = list(state_dict)
                tail = names[index:]
                # Locate the affected suffix once. Equal prefix keys stay first.
                if short and remaining >= 4:
                    # Keep at most 32 keys, including the one from the scan.
                    tail_keys = {item: tuple(current) if item == name else key(item) for item in tail}
                    start = bisect_right(names, min(tail_keys.values()), hi=index, key=key)
                elif short:
                    start = 0
                else:
                    start = bisect_right(names, min(map(key, tail)), hi=index, key=key)
                # Use insertion for tiny tails or distant moves to bound sort memory.
                if short and (remaining < 4 or index - start > 32):
                    del names[index:]
                    if remaining >= 4:
                        # The minimum fits at start. A tie at the upper bound
                        # must follow the prefix entry, so require a strict gap.
                        upper = key(names[start])
                        tail.sort(key=tail_keys.__getitem__)
                        if tail_keys[tail[-1]] < upper:
                            names[start:start] = tail
                            return names
                        # The smallest key already has a position. Later keys
                        # follow it, including ties in their original order.
                        names.insert(start, tail[0])
                        for item in tail[1:]:
                            start = bisect_right(names, tail_keys[item], lo=start + 1, key=key)
                            names.insert(start, item)
                        return names
                    for item in tail:
                        insort_right(names, item, key=key)
                    return names
                del tail
                if start == 0:
                    names.sort(key=key)
                else:
                    suffix = names[start:]
                    del names[start:]
                    if short:
                        # Only the overlapping prefix still needs comparison keys.
                        suffix.sort(key=lambda item: tail_keys[item] if item in tail_keys else key(item))
                    else:
                        suffix.sort(key=key)
                    names.extend(suffix)
                return names
            return sorted(state_dict, key=key)
        previous = current
    return state_dict


def _checkpoint_load_entries(
    state_dict, renamings, converters, base_model_prefix, meta_state_dict, ordered_source_patterns,
    *, skip_unmatched_reads=False,
):
    prefix = base_model_prefix + "." if base_model_prefix and meta_state_dict is not None else None
    if not (renamings or converters):
        for key in _direct_checkpoint_keys(state_dict):
            target = _resolve_base_prefix(key, prefix, meta_state_dict) if prefix else key
            tensor = None if skip_unmatched_reads and target not in meta_state_dict else state_dict[key]
            yield key, target, None, tensor
        return

    # Small transforms need only one key pass. Larger loads can reuse a
    # verified prefix, but still snapshot names before running stateful rules.
    if len(state_dict) < 64:
        keys = sorted(state_dict, key=partial(dot_natural_key, cache=_ComponentCache()))
    else:
        keys = _direct_checkpoint_keys(state_dict)
        if keys is state_dict:
            keys = list(keys)
    ordered_entries = []
    before = after = ""
    exceptions = {}
    for original_key in keys:
        # Stateful renamings still see the checkpoint's original key order.
        source_key = apply_renamings(original_key, renamings) if renamings else original_key
        target_key, source_pattern = apply_converters(source_key, converters) if converters else (source_key, None)
        if prefix:
            target_key = _resolve_base_prefix(target_key, prefix, meta_state_dict)

        matched = target_key in meta_state_dict
        if not matched and original_key in meta_state_dict:
            target_key = _resolve_base_prefix(original_key, prefix, meta_state_dict) if prefix else original_key
            source_pattern = None
            matched = True

        tensor = None if skip_unmatched_reads and not matched else state_dict[original_key]
        entry = original_key, target_key, source_pattern, tensor
        if source_pattern in ordered_source_patterns:
            if not ordered_entries and source_key != original_key:
                before, after = _source_prefixes(original_key, source_key)
            # Retain only paths that cannot be reconstructed from the first pair.
            if before or after:
                if not original_key.startswith(before) or after + original_key[len(before):] != source_key:
                    exceptions[original_key] = source_key
            elif source_key != original_key:
                exceptions[original_key] = source_key
            ordered_entries.append(entry)
        else:
            yield entry

    if not ordered_entries:
        return
    del keys, entry, tensor
    # The collection order determines both the stacked row and its shard.
    if exceptions:
        cache = _ComponentCache()

        def sort_key(entry):
            original = entry[0]
            source = exceptions.get(original)
            if source is None:
                source = after + original[len(before):]
            return tuple(dot_natural_key(source, cache=cache))

        ordered_entries.sort(key=sort_key)
        exceptions.clear()
        cache.clear()
    # Reverse after the stable sort so popping preserves ties and releases each input.
    ordered_entries.reverse()
    while ordered_entries:
        yield ordered_entries.pop()


def _drain_checkpoint_entries(entries):
    """Release each buffered reference as collection takes ownership."""
    while entries:
        yield entries.popleft()


def _prefix_dtype_entries(state_dict, prefix, meta_state_dict):
    """Resolve names once and buffer only values when the planner needs renamed keys."""
    keys = list(_direct_checkpoint_keys(state_dict))
    targets = [_resolve_base_prefix(key, prefix, meta_state_dict) for key in keys]
    if keys == targets:
        return state_dict, ((key, key, None, state_dict[key]) for key in keys)

    values = deque(map(state_dict.__getitem__, keys))
    inputs = dict(zip(targets, values))
    return inputs, zip(keys, targets, repeat(None), _drain_checkpoint_entries(values))


def _storage_dtype_inputs(state_dict, entries):
    """Reuse checkpoint metadata unless a direct rename changes a lookup key."""
    for original, target, pattern, _ in entries:
        if pattern is None and original != target:
            return {dst if rule is None else src: tensor for src, dst, rule, tensor in entries}
    return state_dict


def convert_and_load_state_dict_in_model(
    model, state_dict, load_config, disk_offload_index=None, *, ordered_converters=()
):
    """Load with ``weight_mapping``, collecting inputs to ``ordered_converters`` in renamed key order."""
    base_model_prefix = model.base_model_prefix
    device_map = load_config.device_map or {"": "cpu"}
    hf_quantizer = load_config.hf_quantizer
    dtype = load_config.dtype
    disk_offload_folder = load_config.disk_offload_folder
    offload_buffers = load_config.offload_buffers
    dtype_plan = load_config.dtype_plan or {}
    storage_dtypes = getattr(load_config, "storage_dtypes", {})
    weight_mapping = load_config.weight_mapping or []
    meta_model_state_dict = model.state_dict()
    has_disk = "disk" in device_map.values()
    root_only = len(device_map) == 1 and "" in device_map
    input_device = _get_device(device_map, "", valid_torch_device=True) if root_only else None
    resident_buffers = {k for k, _ in model.named_buffers()} if has_disk and not offload_buffers else set()

    loading_info = LoadStateDictInfo(
        missing_keys=set(meta_model_state_dict.keys()),
        unexpected_keys=set(),
        mismatched_keys=set(),
        conversion_errors={},
        error_msgs=[],
        skipped_pp_keys=set(),
    )

    has_on_the_fly_quantization = hf_quantizer is not None and not hf_quantizer.pre_quantized
    if (
        _is_env_variable_true("HF_DEACTIVATE_ASYNC_LOAD")
        or has_disk
        or has_on_the_fly_quantization
    ):
        thread_pool = None
    else:
        thread_pool = ThreadPoolExecutor(max_workers=GLOBAL_WORKERS)

    renamings = [entry for entry in weight_mapping if is_weight_renaming(entry)]
    converters = [entry for entry in weight_mapping if is_weight_converter(entry)]
    param_name_to_load: dict = {}

    dtype_policy_alt = dtype_policy_by_group_name = None
    if dtype_plan != {}:
        dtype_policy_alt, dtype_policy_by_group_name, _ = build_glob_alternation(list(dtype_plan.keys()))

    pattern_to_converter = {k: converter for converter in converters for k in converter.source_patterns}

    ordered_source_patterns = {pattern for converter in ordered_converters for pattern in converter.source_patterns}
    plan_dtypes = getattr(load_config, "dense_dtypes", None) is not None
    direct = not (converters or has_disk) and hf_quantizer is None
    stream_renames = direct and not plan_dtypes and bool(renamings or base_model_prefix)
    dtype_inputs = state_dict
    if plan_dtypes and base_model_prefix and not (renamings or converters):
        dtype_inputs, load_entries = _prefix_dtype_entries(state_dict, base_model_prefix + ".", meta_model_state_dict)
    else:
        load_entries = _checkpoint_load_entries(
            state_dict, renamings, converters, base_model_prefix, meta_model_state_dict, ordered_source_patterns,
            # Dtype planning may inspect every source, including unmatched names.
            skip_unmatched_reads=not plan_dtypes,
        )
        # Native converters plan against source names. Only key rewrites or
        # custom converters require resolving and replaying entries up front.
        if plan_dtypes and (
            renamings or base_model_prefix or any(type(rule) is not WeightConverter for rule in converters)
        ):
            entries = deque(load_entries)
            dtype_inputs = _storage_dtype_inputs(state_dict, entries)
            load_entries = _drain_checkpoint_entries(entries)
            del entries
    if plan_dtypes:
        if direct and dtype_inputs is not state_dict:
            # Without converters, duplicate destinations collapse in the planner's mapping.
            direct = len(dtype_inputs) == len(state_dict)
        storage_dtypes = load_config.resolve_storage_dtypes(model, dtype_inputs)
    del dtype_inputs
    missing = object()
    for original_key, renamed_key, source_pattern, tensor in load_entries:
        empty_param = meta_model_state_dict.get(renamed_key, missing)
        if empty_param is not missing:
            sharded = _is_dtensor(empty_param)
            mapping = None
            if not direct or sharded:
                # Each destination collects all of its inputs in one load-local mapping.
                mapping = param_name_to_load.get(renamed_key)
                if mapping is None:
                    mapping = (
                        _copy_converter_for_load(pattern_to_converter[source_pattern])
                        if source_pattern is not None
                        else WeightRenaming(original_key, renamed_key, _resolved=True)
                    )
                    param_name_to_load[renamed_key] = mapping
            elif stream_renames:
                # Keep a single copy job until a second source reaches this destination.
                mapping = param_name_to_load.get(renamed_key)
                if isinstance(mapping, (Future, partial)):
                    first_job = mapping
                    mapping = WeightRenaming(renamed_key, renamed_key, _resolved=True)
                    mapping.add_tensor(renamed_key, renamed_key, renamed_key, first_job)
                    param_name_to_load[renamed_key] = mapping
                    del first_job
                source_pattern = renamed_key
            if source_pattern is None:
                source_pattern = original_key

            needs_quantization = (
                hf_quantizer
                and not hf_quantizer.pre_quantized
                and hf_quantizer.param_needs_quantization(model, renamed_key)
            )
            if needs_quantization:
                mapping.quantization_operation = hf_quantizer.get_quantize_ops()

            _dtype = dtype
            # The FP32 policy applies to floating slots. Integer buffers in the
            # same module retain their declared dtype, including large counters.
            matched_dtype_pattern = (
                dtype_policy_alt.search(renamed_key)
                if dtype_policy_alt is not None and empty_param.is_floating_point() else None
            )
            if matched_dtype_pattern is not None:
                _dtype = dtype_plan[dtype_policy_by_group_name[matched_dtype_pattern.lastgroup]]
            elif renamed_key in storage_dtypes and not needs_quantization:
                _dtype = storage_dtypes[renamed_key]
            elif empty_param is not None and empty_param.dtype != _dtype and not needs_quantization:
                _dtype = empty_param.dtype
            if hf_quantizer and hf_quantizer.pre_quantized:
                _dtype = hf_quantizer.get_new_dtype(mapping, tensor, _dtype)

            tensor_idx = None
            sharding_op = None
            if sharded:
                sharding_op = DtensorShardOperation(empty_param)
                if is_weight_converter(mapping):
                    tensor_idx = len(mapping.collected_tensors.get(source_pattern, ()))

            if sharding_op is None and getattr(mapping, "force_cpu", False) and is_weight_converter(mapping):
                param_device = "cpu"
            elif root_only:
                param_device = input_device
            else:
                param_device = _get_device(device_map, renamed_key, valid_torch_device=True)

            future_or_tensor = spawn_materialize(
                thread_pool,
                tensor,
                param_device,
                _dtype,
                sharding_op=sharding_op,
                tensor_idx=tensor_idx,
            )

            if mapping is None:
                param_name_to_load[renamed_key] = future_or_tensor
            else:
                mapping.add_tensor(renamed_key, original_key, source_pattern, future_or_tensor)
        elif source_pattern is not None:
            mapping = pattern_to_converter[source_pattern]
            for k in mapping.target_patterns:
                _add_unmatched_checkpoint_key(
                    renamed_key.replace(mapping.target_patterns[0], k),
                    model,
                    loading_info,
                )
        else:
            _add_unmatched_checkpoint_key(renamed_key, model, loading_info)

    try:
        for first_param_name, mapping in param_name_to_load.items():
            try:
                if direct and isinstance(mapping, (Future, partial)):
                    param_name_to_load[first_param_name] = None
                    param = mapping.result() if isinstance(mapping, Future) else mapping()
                    set_param_for_module(model, first_param_name, param, loading_info, hf_quantizer)
                    continue
                realized_value = mapping.convert(
                    first_param_name,
                    model=model,
                    config=model.config,
                    hf_quantizer=hf_quantizer,
                    loading_info=loading_info,
                )
                # Only offloading and CPU-staged conversions need output placement.
                force_cpu = getattr(mapping, "force_cpu", False)
                for target_name, param in realized_value.items():
                    param = param[0] if isinstance(param, list) else param
                    param_device = _get_device(device_map, target_name) if has_disk or force_cpu else None
                    if force_cpu and param_device != "disk":
                        param = param.to(param_device)
                    if param_device == "disk" and target_name not in resident_buffers:
                        disk_offload_index = offload_and_maybe_resave_param(
                            target_name, param, loading_info, disk_offload_folder, disk_offload_index, mapping
                        )
                    else:
                        set_param_for_module(model, target_name, param, loading_info, hf_quantizer)
                del realized_value
            except SkipParameters:
                continue
    finally:
        if thread_pool is not None:
            thread_pool.shutdown(wait=False, cancel_futures=True)

    model_specific_conversions = [conversion for conversion in weight_mapping if conversion.was_used()]
    model._weight_conversions = model_specific_conversions

    return loading_info, disk_offload_index


__all__ = [
    "GLOBAL_WORKERS",
    "GroupWeightRename",
    "Inkling2IndexOffsetWeightRename",
    "LayerPairCollapse",
    "LoadStateDictInfo",
    "PrefixChange",
    "SkipParameters",
    "WeightConverter",
    "WeightRenaming",
    "WeightTransform",
    "convert_and_load_state_dict_in_model",
    "is_prefix_change",
    "is_weight_converter",
    "is_weight_renaming",
    "rename_source_key",
]
