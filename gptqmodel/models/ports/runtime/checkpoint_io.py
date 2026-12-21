# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned checkpoint I/O for the port model base.

``runtime.model_base.PreTrainedModel`` delegates model construction, checkpoint
loading, saving and token-embedding resizing here. The state-dict conversion
engine, transform primitives and conversion mapping table are package-owned
(``runtime.checkpoint_engine`` / ``runtime.conversion_mapping``); no modeling
module is imported.
"""

from __future__ import annotations

import collections
import copy
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import pcre
import torch
from torch import nn

from gptqmodel_torch.checkpoint_keys import expert_projection_bias_candidates

from ...._model_global_state import model_global_state_lock
from .checkpoint import (
    USER_REGISTERED_MAPPINGS,
    Concatenate,
    Interleave,
    MergeModulelist,
    Transpose,
    WeightConverter,
    WeightRenaming,
    apply_converters,
    apply_renamings,
    convert_and_load_state_dict_in_model,
    dot_natural_key,
    get_checkpoint_conversion_mapping,
)
from .checkpoint_engine import is_prefix_change, is_weight_converter, is_weight_renaming
from .distributed import DistributedConfig, prepare_distribute_model
from .distributed_apply import maybe_distribute_model
from .gguf_quantizer import get_gguf_quantizer
from .logging import get_logger


logger = get_logger(__name__)

_SAFETENSORS_FLOAT_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
}


@dataclass(frozen=True)
class LoadStateDictConfig:
    """Arguments for one state-dict conversion and load pass."""

    pretrained_model_name_or_path: str | None = None
    download_kwargs: dict | None = field(default_factory=dict)
    use_safetensors: bool | None = None
    ignore_mismatched_sizes: bool = False
    sharded_metadata: dict | None = None
    device_map: dict | None = None
    disk_offload_folder: str | None = None
    offload_buffers: bool = False
    dtype: torch.dtype | None = None
    dtype_plan: dict = field(default_factory=dict)
    hf_quantizer: object | None = None
    device_mesh: object | None = None
    weights_only: bool = True
    weight_mapping: list | None = None
    disable_mmap: bool | None = None
    extra_checkpoint_files: tuple[str, ...] = ()

    @property
    def is_quantized(self) -> bool:
        return self.hf_quantizer is not None


@contextmanager
def _construction_context(dtype, model_class_name: str | None = None):
    """Hold the model-global-state writer and the framework default-dtype window."""

    with model_global_state_lock():
        if dtype is None:
            yield
            return
        if not dtype.is_floating_point:
            raise ValueError(
                f"{model_class_name or 'Model'} cannot be instantiated under `dtype={dtype}` "
                "as it's not a floating-point dtype"
            )
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            yield
        finally:
            torch.set_default_dtype(original_dtype)


def from_config(cls, config, **kwargs):
    """Construct ``cls`` from an already-normalized config."""

    dtype = kwargs.pop("dtype", getattr(config, "dtype", None))
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)

    config.dtype = dtype
    for sub_config_key in getattr(config, "sub_configs", ()):
        sub_config = getattr(config, sub_config_key, None)
        if sub_config is not None:
            sub_config.dtype = dtype

    if "attn_implementation" in kwargs:
        config._attn_implementation = kwargs.pop("attn_implementation")
    if "experts_implementation" in kwargs:
        config._experts_implementation = kwargs.pop("experts_implementation")

    kwargs.pop("allow_all_kernels", None)
    kwargs.pop("trust_remote_code", None)
    kwargs.pop("code_revision", None)
    with _construction_context(dtype, cls.__name__):
        model = cls(config, **kwargs)
    return model


def _add_variant(weights_name: str, variant: str | None = None) -> str:
    if variant is not None:
        path, name = weights_name.rsplit(".", 1)
        weights_name = f"{path}.{variant}.{name}"
    return weights_name


def _cached_file(path, filename, download_kwargs):
    from ....utils.hub import cached_file

    return cached_file(
        path,
        filename,
        _raise_exceptions_for_gated_repo=False,
        _raise_exceptions_for_missing_entries=False,
        **(download_kwargs or {}),
    )


def _read_shard_index(index_file: str, base_dir: str) -> tuple[list[str], dict]:
    with open(index_file, encoding="utf-8") as handle:
        index = json.load(handle)
    weight_map = index["weight_map"]
    shard_names = sorted(set(weight_map.values()))
    abs_base = os.path.abspath(base_dir)
    shard_files = []
    for shard in shard_names:
        shard_path = os.path.abspath(os.path.join(base_dir, shard))
        if os.path.commonpath([abs_base, shard_path]) != abs_base:
            raise ValueError(f"Checkpoint shard {shard!r} escapes the model directory.")
        shard_files.append(shard_path)
    metadata = dict(index.get("metadata") or {})
    metadata["all_checkpoint_keys"] = list(weight_map.keys())
    metadata["weight_map"] = dict(weight_map)
    return shard_files, metadata


def _resolve_checkpoint_files(
    pretrained_model_name_or_path,
    *,
    variant: str | None = None,
    gguf_file: str | None = None,
    use_safetensors: bool | None = None,
    subfolder: str = "",
    download_kwargs: dict | None = None,
) -> tuple[list[str] | None, dict | None]:
    if gguf_file is not None:
        if os.path.isfile(gguf_file):
            return [gguf_file], None
        if pretrained_model_name_or_path is not None:
            candidate = os.path.join(str(pretrained_model_name_or_path), subfolder, gguf_file)
            if os.path.isfile(candidate):
                return [candidate], None
            resolved = _cached_file(pretrained_model_name_or_path, gguf_file, download_kwargs)
            if resolved is not None:
                return [resolved], None
        raise OSError(f"Could not find GGUF file {gguf_file!r} for {pretrained_model_name_or_path!r}.")

    if pretrained_model_name_or_path is None:
        return None, None

    path = os.fspath(pretrained_model_name_or_path)
    if os.path.isdir(path):
        base = os.path.join(path, subfolder) if subfolder else path
        single_names = []
        if use_safetensors is not False:
            single_names += [
                _add_variant("model.safetensors", variant),
                _add_variant("pytorch_model.safetensors", variant),
            ]
        if use_safetensors is not True:
            single_names.append(_add_variant("pytorch_model.bin", variant))
        for name in single_names:
            candidate = os.path.join(base, name)
            if os.path.isfile(candidate):
                return [candidate], None
        index_names = []
        if use_safetensors is not False:
            index_names += [
                _add_variant("model.safetensors.index.json", variant),
                _add_variant("pytorch_model.safetensors.index.json", variant),
            ]
        if use_safetensors is not True:
            index_names.append(_add_variant("pytorch_model.bin.index.json", variant))
        for name in index_names:
            candidate = os.path.join(base, name)
            if os.path.isfile(candidate):
                return _read_shard_index(candidate, base)
        raise OSError(
            f"Error no file named {', '.join(single_names)} or a shard index found in directory {base}."
        )
    if os.path.isfile(path):
        if path.endswith(".index.json"):
            return _read_shard_index(path, os.path.dirname(path) or ".")
        return [path], None

    single_names = []
    if use_safetensors is not False:
        single_names += [
            _add_variant("model.safetensors", variant),
            _add_variant("pytorch_model.safetensors", variant),
        ]
    if use_safetensors is not True:
        single_names.append(_add_variant("pytorch_model.bin", variant))
    for name in single_names:
        resolved = _cached_file(pretrained_model_name_or_path, name, download_kwargs)
        if resolved is not None:
            return [resolved], None
    index_names = []
    if use_safetensors is not False:
        index_names += [
            _add_variant("model.safetensors.index.json", variant),
            _add_variant("pytorch_model.safetensors.index.json", variant),
        ]
    if use_safetensors is not True:
        index_names.append(_add_variant("pytorch_model.bin.index.json", variant))
    for name in index_names:
        index_file = _cached_file(pretrained_model_name_or_path, name, download_kwargs)
        if index_file is not None:
            with open(index_file, encoding="utf-8") as handle:
                weight_map = json.load(handle)["weight_map"]
            shard_files = []
            for shard in sorted(set(weight_map.values())):
                resolved = _cached_file(pretrained_model_name_or_path, shard, download_kwargs)
                if resolved is None:
                    raise OSError(f"Checkpoint shard {shard!r} is missing for {pretrained_model_name_or_path!r}.")
                shard_files.append(resolved)
            metadata = dict(json.load(open(index_file, encoding="utf-8")).get("metadata") or {})
            metadata["all_checkpoint_keys"] = list(weight_map.keys())
            metadata["weight_map"] = dict(weight_map)
            return shard_files, metadata
    raise OSError(
        f"{pretrained_model_name_or_path} does not appear to have a file named "
        f"{', '.join(single_names)} or a shard index."
    )


def _resolve_extra_files(
    pretrained_model_name_or_path,
    extra_files: tuple[str, ...],
    *,
    subfolder: str = "",
    download_kwargs: dict | None = None,
) -> tuple[str, ...]:
    """Resolve optional checkpoint sidecar weight files declared by the config."""

    if not extra_files or pretrained_model_name_or_path is None:
        return ()
    path = os.fspath(pretrained_model_name_or_path)
    if os.path.isdir(path):
        base = os.path.join(path, subfolder) if subfolder else path
        return tuple(
            candidate
            for name in extra_files
            if os.path.isfile(candidate := os.path.join(base, name))
        )
    if os.path.isfile(path):
        return ()
    resolved = []
    for name in extra_files:
        found = _cached_file(pretrained_model_name_or_path, name, download_kwargs)
        if found is not None:
            resolved.append(found)
    return tuple(resolved)


def _state_dict_dtype(state_dict) -> torch.dtype:
    for value in state_dict.values():
        dtype = getattr(value, "dtype", None)
        if isinstance(dtype, torch.dtype) and dtype.is_floating_point and "float8_" not in str(dtype) and "float4_" not in str(dtype):
            return dtype
    if len(state_dict) == 0:
        return torch.float32
    first = next(iter(state_dict.values()))
    dtype = getattr(first, "dtype", None)
    return dtype if isinstance(dtype, torch.dtype) else torch.float32


def _checkpoint_dtype(checkpoint_files, weights_only: bool) -> torch.dtype:
    for file in checkpoint_files:
        if str(file).endswith(".gguf"):
            return torch.float32
        if str(file).endswith(".safetensors"):
            from ....weight_loader import safe_open

            with safe_open(file, framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    code = handle.get_slice(name).get_dtype()
                    if code in _SAFETENSORS_FLOAT_DTYPES:
                        return _SAFETENSORS_FLOAT_DTYPES[code]
        else:
            loaded = torch.load(file, map_location="meta", weights_only=weights_only)
            if isinstance(loaded, dict):
                return _state_dict_dtype(loaded)
    return torch.float32


def _resolve_dtype(dtype, checkpoint_files, config, sharded_metadata, state_dict, weights_only):
    if dtype is not None:
        if isinstance(dtype, str):
            if dtype == "auto":
                if getattr(config, "dtype", None) is not None:
                    dtype = config.dtype
                elif sharded_metadata is not None and "dtype" in sharded_metadata:
                    dtype = sharded_metadata["dtype"]
                elif state_dict is not None:
                    dtype = _state_dict_dtype(state_dict)
                elif checkpoint_files:
                    dtype = _checkpoint_dtype(checkpoint_files, weights_only)
                else:
                    dtype = None
            elif hasattr(torch, dtype):
                dtype = getattr(torch, dtype)
            else:
                raise ValueError(
                    "`dtype` provided as a `str` can only be `'auto'`, or a string representation of a valid `torch.dtype`"
                )
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype)
        elif not isinstance(dtype, (dict, torch.dtype)):
            raise ValueError(
                "`dtype` can be one of: `torch.dtype`, `'auto'`, a string of a valid `torch.dtype` "
                f"or a `dict` with valid `dtype` for each sub-config, but received {dtype}"
            )
    else:
        dtype = torch.get_default_dtype()

    if isinstance(dtype, dict):
        main_dtype = dtype.get("", torch.get_default_dtype())
        main_dtype = getattr(torch, main_dtype) if isinstance(main_dtype, str) else main_dtype
    else:
        main_dtype = dtype

    config.dtype = main_dtype
    for sub_config_key in getattr(config, "sub_configs", ()):
        sub_config = getattr(config, sub_config_key, None)
        if sub_config is not None:
            sub_config.dtype = main_dtype
    return config, main_dtype


def _get_dtype_plan(model, dtype: torch.dtype) -> dict:
    dtype_plan = {}
    keep = getattr(model, "_keep_in_fp32_modules", None)
    if keep is not None and dtype == torch.float16:
        dtype_plan.update(dict.fromkeys(keep, torch.float32))
    keep_strict = getattr(model, "_keep_in_fp32_modules_strict", None)
    if keep_strict is not None and dtype in (torch.float16, torch.bfloat16):
        dtype_plan.update(dict.fromkeys(keep_strict, torch.float32))
    return dtype_plan


def _get_tied_weight_keys(model) -> list[str]:
    keys: list[str] = []
    for name, submodule in model.named_modules():
        tied = getattr(submodule, "_tied_weights_keys", None) or {}
        keys.extend(f"{name}.{k}" if name else k for k in tied)
    return keys


def _end_ptr(tensor: torch.Tensor) -> int:
    if tensor.nelement():
        return tensor.view(-1)[-1].data_ptr() + tensor.element_size()
    return tensor.data_ptr()


def _find_disjoint(tensors, state_dict):
    filtered_tensors = []
    for shared in tensors:
        if len(shared) < 2:
            filtered_tensors.append(shared)
            continue
        areas = []
        for name in shared:
            tensor = state_dict[name]
            areas.append((tensor.data_ptr(), _end_ptr(tensor), name))
        areas.sort()
        _, last_stop, last_name = areas[0]
        filtered_tensors.append({last_name})
        for start, stop, name in areas[1:]:
            if start >= last_stop:
                filtered_tensors.append({name})
            else:
                filtered_tensors[-1].add(name)
            last_stop = max(last_stop, stop)
    disjoint_tensors = []
    shared_tensors = []
    for group in filtered_tensors:
        if len(group) == 1:
            disjoint_tensors.append(group.pop())
        else:
            shared_tensors.append(group)
    return shared_tensors, disjoint_tensors


def _find_identical(tensors, state_dict):
    shared_tensors = []
    identical = []
    for shared in tensors:
        if len(shared) < 2:
            continue
        areas = collections.defaultdict(set)
        for name in shared:
            tensor = state_dict[name]
            area = (tensor.device, tensor.data_ptr(), _end_ptr(tensor))
            areas[area].add(name)
        if len(areas) == 1:
            identical.append(shared)
        else:
            shared_tensors.append(shared)
    return shared_tensors, identical


def remove_tied_weights_from_state_dict(state_dict: dict, model):
    """Drop tied aliases before saving (safetensors does not allow shared storage)."""

    from .pytorch_utils import id_tensor_storage

    ptrs = collections.defaultdict(list)
    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            ptrs[id(tensor)].append(name)
        elif tensor.device.type == "meta":
            ptrs[id(model.get_parameter_or_buffer(name))].append(name)
        else:
            ptrs[id_tensor_storage(tensor)].append(name)

    shared_ptrs = {ptr: names for ptr, names in ptrs.items() if len(names) > 1}
    all_potential_tied_weights_keys = set(_get_tied_weight_keys(model))
    to_delete_names = set()
    for names in shared_ptrs.values():
        found = 0
        for name in sorted(names):
            if any(pcre.search(pattern, name) for pattern in all_potential_tied_weights_keys):
                found += 1
                if found < len(names):
                    to_delete_names.add(name)

    shared_names, disjoint_names = _find_disjoint(list(shared_ptrs.values()), state_dict)
    for name in disjoint_names:
        state_dict[name] = state_dict[name].clone()
    shared_names, identical_names = _find_identical(shared_names, state_dict)

    error_names = []
    for inames in identical_names:
        known = inames.intersection(to_delete_names)
        for name in known:
            del state_dict[name]
        unknown = inames.difference(to_delete_names)
        if len(unknown) > 1:
            error_names.append(unknown)
    if shared_names:
        error_names.extend(shared_names)
    if error_names:
        raise RuntimeError(
            f"The weights trying to be saved contained shared tensors {error_names} which are not properly defined. "
            f"We found all the potential target tied weights keys to be: {all_potential_tied_weights_keys}."
        )
    return state_dict


def get_model_conversion_mapping(model, key_mapping=None, hf_quantizer=None, add_legacy=True):
    """Collect the ordered weight transforms for ``model``.

    Mirrors the framework helper for the port models: the root model's class
    name (then ``model_type``) supplies the conversion map, unless the model
    declares itself custom code and was not user-registered.
    """

    weight_conversions = []
    if key_mapping is not None:
        weight_conversions = [
            WeightRenaming(source_patterns=source, target_patterns=target)
            for source, target in key_mapping.items()
        ]

    class_name = type(model).__name__
    model_type = getattr(model.config, "model_type", None)
    if not (
        model.is_custom_code()
        and class_name not in USER_REGISTERED_MAPPINGS
        and model_type not in USER_REGISTERED_MAPPINGS
    ):
        conversions = get_checkpoint_conversion_mapping(class_name)
        if conversions is None and model_type:
            conversions = get_checkpoint_conversion_mapping(model_type)
        if conversions is not None:
            weight_conversions.extend(conversions)

    if add_legacy:
        weight_conversions.extend(get_checkpoint_conversion_mapping("legacy"))

    if hf_quantizer is not None:
        weight_conversions = hf_quantizer.update_weight_conversions(weight_conversions, model)
    return weight_conversions


def revert_weight_conversion(model, state_dict: dict):
    """Apply the reverse of the conversion mapping used to load ``model``."""

    weight_conversions = getattr(model, "_weight_conversions", None)
    if weight_conversions is None:
        weight_conversions = get_model_conversion_mapping(model, add_legacy=False)
        weight_conversions = [
            transform for transform in weight_conversions if not is_prefix_change(transform)
        ]
        weight_conversions = weight_conversions or None
    if weight_conversions is None:
        return state_dict

    weight_conversions = weight_conversions[::-1]
    reverse_weight_conversions = [conversion.reverse_transform() for conversion in weight_conversions]
    renamings = [entry for entry in reverse_weight_conversions if is_weight_renaming(entry)]
    converters = [entry for entry in reverse_weight_conversions if is_weight_converter(entry)]
    pattern_to_converter = {key: converter for converter in converters for key in converter.source_patterns}

    conversion_mapping = {}
    for original_key, tensor in sorted(state_dict.items(), key=lambda kv: dot_natural_key(kv[0])):
        renamed_key, source_pattern = apply_converters(original_key, converters)
        if source_pattern is not None:
            new_converter = copy.deepcopy(pattern_to_converter[source_pattern])
            mapping = conversion_mapping.setdefault(renamed_key, new_converter)
        else:
            renamed_key = apply_renamings(original_key, renamings)
            mapping = conversion_mapping.setdefault(renamed_key, WeightRenaming(original_key, renamed_key))
            source_pattern = original_key
        mapping.add_tensor(renamed_key, original_key, source_pattern, tensor)

    new_state_dict = {}
    for first_param_name, reversed_converter in conversion_mapping.items():
        realized_value = reversed_converter.convert(first_param_name, model=model, config=model.config)
        for target_name, param in realized_value.items():
            param = param[0] if isinstance(param, list) else param
            if is_weight_converter(reversed_converter):
                target_name = apply_renamings(target_name, renamings)
            new_state_dict[target_name] = param
    return new_state_dict


def _collect_checkpoint_keys(state_dict, checkpoint_files) -> set[str]:
    if state_dict is not None:
        return set(state_dict.keys())
    keys: set[str] = set()
    for file in checkpoint_files or ():
        path = str(file)
        if path.endswith(".safetensors"):
            from ....weight_loader import safe_open

            with safe_open(path, framework="pt", device="cpu") as handle:
                keys.update(handle.keys())
        elif path.endswith((".bin", ".pt", ".pth")):
            loaded = torch.load(path, map_location="meta", weights_only=True)
            if isinstance(loaded, dict):
                keys.update(loaded.keys())
    return keys


def _existing_converter_matches(existing, target_key: str, source_suffixes: tuple[str, ...]) -> bool:
    for transform in existing or ():
        if not is_weight_converter(transform):
            continue
        targets = transform.target_patterns
        if isinstance(targets, str):
            targets = [targets]
        if not any(target_key == pat or target_key.endswith(f".{pat}") or target_key.endswith(pat) for pat in targets):
            continue
        sources = transform.source_patterns
        if isinstance(sources, str):
            sources = [sources]
        if len(sources) == len(source_suffixes) and all(
            src.endswith(suffix) for src, suffix in zip(sources, source_suffixes)
        ):
            return True
    return False


def _candidate_prefixes(prefix: str, base_prefix: str) -> tuple[str, ...]:
    if base_prefix and prefix.startswith(f"{base_prefix}."):
        return (prefix, prefix[len(base_prefix) + 1 :])
    return (prefix,)


def _renamed_checkpoint_keys(checkpoint_keys: set[str], existing_mapping) -> set[str]:
    renamings = [entry for entry in existing_mapping or () if is_weight_renaming(entry)]
    if not renamings:
        return checkpoint_keys
    # Match the load pass: renamings run before converters, and some renamings
    # keep per-key state. Probe a copy in the engine's sorted key order.
    probe = copy.deepcopy(renamings)
    return {apply_renamings(key, probe) for key in sorted(checkpoint_keys, key=dot_natural_key)}


_GATED_BANKS = ("gate_up_proj", "fused_gate_up")
_SINGLE_BANKS = (
    ("down_proj", ("down", "down_proj", "w2"), expert_projection_bias_candidates("down_proj")),
    ("down", ("down", "down_proj", "w2"), expert_projection_bias_candidates("down")),
    ("up", ("up", "up_proj"), expert_projection_bias_candidates("up")),
    ("up_proj", ("up", "up_proj"), expert_projection_bias_candidates("up_proj")),
)
_GATED_SPLIT_PAIRS = (("gate", "up"), ("gate_proj", "up_proj"), ("w1", "w3"))


def _split_expert_weight_converters(model, state_dict, checkpoint_files, existing_mapping):
    """Build WeightConverters to pack defused/split per-expert checkpoints into fused MoE banks."""

    fused_modules = []
    for prefix, module in model.named_modules():
        if not prefix:
            continue
        params = dict(module.named_parameters(recurse=False))
        if any(
            name in params and params[name].dim() == 3
            for name in (*_GATED_BANKS, *(entry[0] for entry in _SINGLE_BANKS))
        ):
            fused_modules.append((prefix, module, params))
    if not fused_modules:
        return []

    checkpoint_keys = _collect_checkpoint_keys(state_dict, checkpoint_files)
    if not checkpoint_keys:
        return []
    checkpoint_keys = _renamed_checkpoint_keys(checkpoint_keys, existing_mapping)

    base_prefix = getattr(model, "base_model_prefix", "") or ""
    converters = []
    for prefix, module, params in fused_modules:
        is_transposed = bool(getattr(module, "is_transposed", False))
        is_concatenated = bool(getattr(module, "is_concatenated", True))
        prefixes = _candidate_prefixes(prefix, base_prefix)

        for bank_name in _GATED_BANKS:
            bank = params.get(bank_name)
            if bank is None or bank.dim() != 3:
                continue
            target_key = f"{prefix}.{bank_name}"
            if any(f"{cand}.{bank_name}" in checkpoint_keys for cand in prefixes):
                continue
            num_experts = bank.shape[0]
            matched_pair = None
            matched_prefix = None
            for cand in prefixes:
                for gate_leaf, up_leaf in _GATED_SPLIT_PAIRS:
                    if all(
                        f"{cand}.{i}.{gate_leaf}.weight" in checkpoint_keys
                        and f"{cand}.{i}.{up_leaf}.weight" in checkpoint_keys
                        for i in range(num_experts)
                    ):
                        matched_pair = (gate_leaf, up_leaf)
                        matched_prefix = cand
                        break
                if matched_pair is not None:
                    break
            if matched_pair is None:
                continue
            gate_leaf, up_leaf = matched_pair
            if not _existing_converter_matches(
                existing_mapping, target_key, (f".{gate_leaf}.weight", f".{up_leaf}.weight")
            ):
                ops = [MergeModulelist(dim=0), Concatenate(dim=1)]
                if not is_concatenated:
                    ops.append(Interleave(dim=1, inverse=True))
                if is_transposed:
                    ops.append(Transpose(dim0=1, dim1=2))
                converters.append(
                    WeightConverter(
                        source_patterns=[
                            f"{matched_prefix}.*.{gate_leaf}.weight",
                            f"{matched_prefix}.*.{up_leaf}.weight",
                        ],
                        target_patterns=target_key,
                        operations=ops,
                    )
                )
            bias_name = f"{bank_name}_bias"
            bias_param = params.get(bias_name)
            if (
                bias_param is not None
                and bias_param.dim() == 2
                and not any(f"{cand}.{bias_name}" in checkpoint_keys for cand in prefixes)
                and all(
                    f"{matched_prefix}.{i}.{gate_leaf}.bias" in checkpoint_keys
                    and f"{matched_prefix}.{i}.{up_leaf}.bias" in checkpoint_keys
                    for i in range(num_experts)
                )
            ):
                bias_target = f"{prefix}.{bias_name}"
                if not _existing_converter_matches(
                    existing_mapping, bias_target, (f".{gate_leaf}.bias", f".{up_leaf}.bias")
                ):
                    bias_ops = [MergeModulelist(dim=0), Concatenate(dim=1)]
                    if not is_concatenated:
                        bias_ops.append(Interleave(dim=1, inverse=True))
                    converters.append(
                        WeightConverter(
                            source_patterns=[
                                f"{matched_prefix}.*.{gate_leaf}.bias",
                                f"{matched_prefix}.*.{up_leaf}.bias",
                            ],
                            target_patterns=bias_target,
                            operations=bias_ops,
                        )
                    )

        for bank_name, leaf_candidates, bias_names in _SINGLE_BANKS:
            bank = params.get(bank_name)
            if bank is None or bank.dim() != 3:
                continue
            target_key = f"{prefix}.{bank_name}"
            if any(f"{cand}.{bank_name}" in checkpoint_keys for cand in prefixes):
                continue
            num_experts = bank.shape[0]
            matched_leaf = None
            matched_prefix = None
            for cand in prefixes:
                for leaf in leaf_candidates:
                    if all(f"{cand}.{i}.{leaf}.weight" in checkpoint_keys for i in range(num_experts)):
                        matched_leaf = leaf
                        matched_prefix = cand
                        break
                if matched_leaf is not None:
                    break
            if matched_leaf is None:
                continue
            if not _existing_converter_matches(existing_mapping, target_key, (f".{matched_leaf}.weight",)):
                ops = [MergeModulelist(dim=0)]
                if is_transposed:
                    ops.append(Transpose(dim0=1, dim1=2))
                converters.append(
                    WeightConverter(
                        source_patterns=f"{matched_prefix}.*.{matched_leaf}.weight",
                        target_patterns=target_key,
                        operations=ops,
                    )
                )
            for bias_name in bias_names:
                bias_param = params.get(bias_name)
                if (
                    bias_param is not None
                    and bias_param.dim() == 2
                    and not any(f"{cand}.{bias_name}" in checkpoint_keys for cand in prefixes)
                    and all(f"{matched_prefix}.{i}.{matched_leaf}.bias" in checkpoint_keys for i in range(num_experts))
                ):
                    bias_target = f"{prefix}.{bias_name}"
                    if not _existing_converter_matches(existing_mapping, bias_target, (f".{matched_leaf}.bias",)):
                        converters.append(
                            WeightConverter(
                                source_patterns=f"{matched_prefix}.*.{matched_leaf}.bias",
                                target_patterns=bias_target,
                                operations=[MergeModulelist(dim=0)],
                            )
                        )
                    break
    return converters


def _load_parameter_into_model(model, param_name: str, tensor: torch.Tensor) -> None:
    module_path, _, attr = param_name.rpartition(".")
    parent = model.get_submodule(module_path) if module_path else model
    if attr in parent._parameters and not isinstance(tensor, nn.Parameter):
        tensor = nn.Parameter(tensor, requires_grad=tensor.is_floating_point())
    setattr(parent, attr, tensor)


def _read_checkpoint_state_dict(files, weights_only: bool) -> dict:
    state_dict = {}
    for file in files:
        if str(file).endswith(".safetensors"):
            from ....weight_loader import safe_open

            with safe_open(file, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    state_dict[key] = handle.get_slice(key)
        else:
            loaded = torch.load(file, map_location="cpu", weights_only=weights_only)
            if isinstance(loaded, dict):
                state_dict.update(loaded)
    return state_dict


def load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
    """Load a checkpoint's tensors into ``model`` through the conversion engine."""

    extra_files = getattr(load_config, "extra_checkpoint_files", ())
    extra_converters = _split_expert_weight_converters(
        model,
        state_dict,
        [*(checkpoint_files or ()), *extra_files],
        getattr(load_config, "weight_mapping", None),
    )
    if extra_converters:
        load_config = replace(
            load_config,
            weight_mapping=[*(load_config.weight_mapping or ()), *extra_converters],
        )

    if state_dict is None:
        if checkpoint_files is None:
            raise ValueError("Neither a state dict nor checkpoint files were found.")
        state_dict = _read_checkpoint_state_dict(checkpoint_files, load_config.weights_only)
        state_dict = model._normalize_checkpoint_state_dict(state_dict)
        if extra_files:
            extra_state_dict = model._normalize_checkpoint_state_dict(
                _read_checkpoint_state_dict(extra_files, load_config.weights_only)
            )
            # Sidecar files only fill keys the primary checkpoint omits; a saved
            # checkpoint's own head weights must win over a stale sidecar.
            for key, value in extra_state_dict.items():
                state_dict.setdefault(key, value)
    else:
        state_dict = model._normalize_checkpoint_state_dict(state_dict)

    loading_info, disk_offload_index = convert_and_load_state_dict_in_model(
        model=model,
        state_dict=state_dict,
        load_config=load_config,
        disk_offload_index=None,
        ordered_converters=extra_converters,
    )
    return loading_info, disk_offload_index


def _mark_tied_weights_as_initialized(model, loading_info) -> None:
    tied = getattr(model, "all_tied_weights_keys", {}) or {}
    for tied_param in tied:
        param = model.get_parameter(tied_param)
        setattr(param, "_is_hf_initialized", True)
    if model.is_custom_code():
        loading_info.missing_keys = {
            key
            for key in loading_info.missing_keys
            if key in tied or not getattr(model.get_parameter_or_buffer(key), "_is_hf_initialized", False)
        }


def _is_non_persistent_buffer(model, name: str) -> bool:
    module_path, _, attr = name.rpartition(".")
    try:
        parent = model.get_submodule(module_path) if module_path else model
    except AttributeError:
        return False
    return attr in getattr(parent, "_non_persistent_buffers_set", ())


def _materialize_non_persistent_buffers(model) -> None:
    """Move meta non-persistent buffers to CPU with their owner's values.

    The model is built on ``meta``, so buffers computed in ``__init__`` (for
    example CLIP ``position_ids``) have no storage. Rebuild the owning module
    through the shared resolver, which prefers an explicit owner factory and
    falls back to the existing constructor template. Already materialized
    buffers are preserved. A buffer that cannot be resolved fails with its
    owner path and buffer name instead of leaving arbitrary memory behind.
    """

    from ....utils.structure import (
        NonPersistentBufferRequest,
        resolve_non_persistent_buffers,
    )

    fallback_config = getattr(model, "config", None)
    requests = []
    targets = []
    for module_path, module in model.named_modules():
        non_persistent = getattr(module, "_non_persistent_buffers_set", None)
        if not non_persistent:
            continue
        for name, buffer in module._buffers.items():
            if name not in non_persistent:
                continue
            if not isinstance(buffer, torch.Tensor) or not buffer.is_meta:
                continue
            requests.append(
                NonPersistentBufferRequest(
                    owner_path=module_path,
                    owner_module=module,
                    name=name,
                    buffer=buffer,
                )
            )
            targets.append((module, name))

    if not requests:
        return

    values = resolve_non_persistent_buffers(
        requests,
        target_model=model,
        fallback_config=fallback_config,
        device=torch.device("cpu"),
    )
    for (module, name), value in zip(targets, values):
        module.register_buffer(name, value, persistent=False)


def _move_missing_keys_from_meta_to_device(model, missing_keys) -> None:
    tied_keys = getattr(model, "all_tied_weights_keys", {}) or {}
    for key in missing_keys - tied_keys.keys():
        if _is_non_persistent_buffer(model, key):
            continue
        param = model.get_parameter_or_buffer(key)
        _load_parameter_into_model(model, key, torch.empty_like(param, device="cpu"))
    _materialize_non_persistent_buffers(model)


def _adjust_missing_and_unexpected_keys(model, loading_info) -> None:
    has_inv_freq_buffers = any(name.endswith("rotary_emb.inv_freq") for name, _ in model.named_buffers())
    has_position_ids_buffers = any(name.endswith("position_ids") for name, _ in model.named_buffers())
    additional_unexpected_patterns = set()
    if has_inv_freq_buffers:
        additional_unexpected_patterns.add(r"rotary_emb\.inv_freq")
    if has_position_ids_buffers:
        additional_unexpected_patterns.add(r"(^|\.)position_ids$")

    missing_patterns = model._keys_to_ignore_on_load_missing or set()
    unexpected_patterns = (model._keys_to_ignore_on_load_unexpected or set()) | additional_unexpected_patterns
    if missing_patterns:
        regex = pcre.compile("|".join(f"({pattern})" for pattern in missing_patterns))
        loading_info.missing_keys = {
            key for key in loading_info.missing_keys if regex.search(key) is None
        }
    if unexpected_patterns:
        regex = pcre.compile("|".join(f"({pattern})" for pattern in unexpected_patterns))
        loading_info.unexpected_keys = {
            key for key in loading_info.unexpected_keys if regex.search(key) is None
        }


def _log_loading_report(model, pretrained_model_name_or_path, ignore_mismatched_sizes, loading_info) -> None:
    """Log a compact load report and raise on unconvertible or mismatched weights."""

    if loading_info.error_msgs:
        error_msg = "\n\t".join(loading_info.error_msgs)
        if "size mismatch" in error_msg:
            error_msg += (
                "\n\tYou may consider adding `ignore_mismatched_sizes=True` to `from_pretrained(...)` if appropriate."
            )
        raise RuntimeError(f"Error(s) in loading state_dict for {model.__class__.__name__}:\n\t{error_msg}")

    lines = []
    if loading_info.unexpected_keys:
        lines.append("UNEXPECTED (checkpoint keys absent from the model):")
        lines.extend(f"  {key}" for key in sorted(loading_info.unexpected_keys))
    if loading_info.missing_keys:
        lines.append("MISSING (model keys absent from the checkpoint):")
        lines.extend(f"  {key}" for key in sorted(loading_info.missing_keys))
    if loading_info.mismatched_keys:
        lines.append("MISMATCH (reinitialized due to a shape mismatch):")
        for key, checkpoint_shape, model_shape in sorted(loading_info.mismatched_keys):
            lines.append(f"  {key}: checkpoint {tuple(checkpoint_shape)} vs model {tuple(model_shape)}")
    if loading_info.conversion_errors:
        lines.append("CONVERSION errors:")
        for key, error in sorted(loading_info.conversion_errors.items()):
            lines.append(f"  {key}: {error}")
    if lines:
        logger.warning(
            "%s LOAD REPORT from: %s\n%s",
            model.__class__.__name__,
            pretrained_model_name_or_path,
            "\n".join(lines),
        )

    if loading_info.conversion_errors:
        raise RuntimeError(
            "We encountered some issues during automatic conversion of the weights. For details look at the "
            "`CONVERSION` entries of the above report!"
        )
    if not ignore_mismatched_sizes and loading_info.mismatched_keys:
        raise RuntimeError(
            "You set `ignore_mismatched_sizes` to `False`, thus raising an error. For details look at the above report!"
        )


def _finalize_model_loading(model, load_config, loading_info):
    try:
        _mark_tied_weights_as_initialized(model, loading_info)
        _move_missing_keys_from_meta_to_device(model, loading_info.missing_and_mismatched())
        model.initialize_weights()
        model.tie_weights(missing_keys=loading_info.missing_keys, recompute_mapping=False)
        _adjust_missing_and_unexpected_keys(model, loading_info)
    finally:
        _log_loading_report(
            model,
            load_config.pretrained_model_name_or_path,
            load_config.ignore_mismatched_sizes,
            loading_info,
        )
    return loading_info


def from_pretrained(
    cls,
    pretrained_model_name_or_path,
    *model_args,
    config=None,
    cache_dir=None,
    ignore_mismatched_sizes=False,
    force_download=False,
    local_files_only=False,
    token=None,
    revision="main",
    use_safetensors=None,
    weights_only=True,
    fusion_config=None,
    disable_mmap=None,
    **kwargs,
):
    """Instantiate ``cls`` and load a local or hub checkpoint into it."""

    state_dict = kwargs.pop("state_dict", None)
    proxies = kwargs.pop("proxies", None)
    kwargs.pop("tqdm_class", None)
    output_loading_info = kwargs.pop("output_loading_info", False)
    kwargs.pop("_from_pipeline", None)
    kwargs.pop("_from_auto", None)
    dtype = kwargs.pop("dtype", None)
    device_map = kwargs.pop("device_map", None)
    kwargs.pop("max_memory", None)
    kwargs.pop("offload_folder", None)
    kwargs.pop("offload_buffers", False)
    quantization_config = kwargs.pop("quantization_config", None)
    subfolder = kwargs.pop("subfolder", "")
    kwargs.pop("_commit_hash", None)
    variant = kwargs.pop("variant", None)
    kwargs.pop("adapter_kwargs", None)
    kwargs.pop("adapter_name", None)
    generation_config = kwargs.pop("generation_config", None)
    gguf_file = kwargs.pop("gguf_file", None)
    distributed_config = kwargs.pop("distributed_config", None)
    device_mesh = kwargs.pop("device_mesh", None)
    tp_plan = kwargs.pop("tp_plan", None)
    tp_size = kwargs.pop("tp_size", None)
    kwargs.pop("trust_remote_code", None)
    kwargs.pop("code_revision", None)
    kwargs.pop("allow_all_kernels", False)
    use_kernels = kwargs.pop("use_kernels", None)
    kwargs.pop("kernel_config", None)
    kwargs.pop("kernels_mode", None)
    key_mapping = kwargs.pop("key_mapping", None)
    for name in ("mirror", "_fast_init", "low_cpu_mem_usage", "from_tf", "from_flax", "offload_state_dict"):
        kwargs.pop(name, None)

    if device_map is not None:
        raise ValueError(
            "GPT-QModel does not pass `device_map` to model loading; use a placement or `device`."
        )

    mesh_manager = None
    has_standalone_tp_args = tp_plan is not None or tp_size is not None
    if distributed_config is not None and has_standalone_tp_args:
        raise ValueError(
            "Pass either `distributed_config` or the standalone `tp_plan`/`tp_size` arguments, not both. "
            "Set tensor-parallel options on `DistributedConfig` when using it."
        )
    if has_standalone_tp_args:
        distributed_config = DistributedConfig(tp_plan=tp_plan, tp_size=tp_size)
    elif isinstance(distributed_config, dict):
        distributed_config = DistributedConfig.from_dict(distributed_config)
    if distributed_config is not None:
        distributed_config, device_map, mesh_manager = prepare_distribute_model(
            distributed_config, device_map=device_map
        )
        if device_map is not None:
            device_map = {"": device_map}
        if mesh_manager is not None:
            device_mesh = mesh_manager.get_mesh(("pp", "fsdp", "tp"))
    if quantization_config is not None:
        raise ValueError("GPT-QModel does not support Transformers `quantization_config` loading.")
    if use_kernels:
        raise ValueError("GPT-QModel does not support Transformers hub kernelization.")

    if dtype is None:
        dtype = "auto"

    download_kwargs = {
        "cache_dir": cache_dir,
        "force_download": force_download,
        "proxies": proxies,
        "local_files_only": local_files_only,
        "token": token,
        "revision": revision,
        "subfolder": subfolder,
    }

    from .configuration import PreTrainedConfig

    if not isinstance(config, PreTrainedConfig):
        config_path = config if config is not None else pretrained_model_name_or_path
        config_class = cls.config_class
        if config_class is None:
            raise ValueError(
                f"{cls.__name__} does not define `config_class`; pass an explicit config to `from_pretrained`."
            )
        config, model_kwargs = config_class.from_pretrained(
            config_path, return_unused_kwargs=True, **download_kwargs, **kwargs
        )
    else:
        config = copy.deepcopy(config)
        model_kwargs = kwargs

    if "attn_implementation" in kwargs:
        config._attn_implementation = kwargs.pop("attn_implementation")
    if "experts_implementation" in kwargs:
        config._experts_implementation = kwargs.pop("experts_implementation")

    checkpoint_files, sharded_metadata = _resolve_checkpoint_files(
        pretrained_model_name_or_path,
        variant=variant,
        gguf_file=gguf_file,
        use_safetensors=use_safetensors,
        subfolder=subfolder,
        download_kwargs=download_kwargs,
    )
    extra_checkpoint_files = _resolve_extra_files(
        pretrained_model_name_or_path,
        getattr(type(config), "extra_files", ()),
        subfolder=subfolder,
        download_kwargs=download_kwargs,
    )

    hf_quantizer = None
    if gguf_file is not None:
        hf_quantizer, config = get_gguf_quantizer(config, gguf_file, checkpoint_files[0], weights_only)
        hf_quantizer.read_header(checkpoint_files[0])

    config, dtype = _resolve_dtype(
        dtype, checkpoint_files, config, sharded_metadata, state_dict, weights_only
    )
    config.name_or_path = str(pretrained_model_name_or_path) if pretrained_model_name_or_path is not None else ""
    if fusion_config is not None:
        config.fusion_config = copy.deepcopy(fusion_config)

    if distributed_config is not None:
        config.distributed_config = distributed_config

    config = copy.deepcopy(config)
    with _construction_context(dtype, cls.__name__):
        with torch.device("meta"):
            model = cls(config, *model_args, **model_kwargs)
        if hf_quantizer is not None:
            hf_quantizer.preprocess_model(
                model=model, dtype=dtype, device_map=None, checkpoint_files=checkpoint_files
            )
        if mesh_manager is not None:
            model = maybe_distribute_model(model, distributed_config, mesh_manager)

    if gguf_file is not None:
        state_dict = hf_quantizer.get_state_dict(checkpoint_files[0], model)

    dtype_plan = _get_dtype_plan(model, dtype)
    weight_conversions = get_model_conversion_mapping(model, key_mapping, hf_quantizer)
    load_config = LoadStateDictConfig(
        pretrained_model_name_or_path=(
            str(pretrained_model_name_or_path) if pretrained_model_name_or_path is not None else None
        ),
        ignore_mismatched_sizes=ignore_mismatched_sizes,
        sharded_metadata=sharded_metadata,
        dtype=dtype,
        dtype_plan=dtype_plan,
        hf_quantizer=hf_quantizer,
        device_map=device_map,
        device_mesh=device_mesh,
        weights_only=weights_only,
        weight_mapping=weight_conversions,
        use_safetensors=use_safetensors,
        disable_mmap=disable_mmap,
        extra_checkpoint_files=extra_checkpoint_files,
    )
    loading_info, _disk_offload_index = cls._load_pretrained_model(
        model, state_dict, checkpoint_files, load_config
    )
    loading_info = _finalize_model_loading(model, load_config, loading_info)
    model.eval()
    model.use_kernels = False

    if model.can_generate() and hasattr(model, "adjust_generation_fn") and gguf_file is None:
        model.adjust_generation_fn(
            generation_config,
            False,
            False,
            pretrained_model_name_or_path,
            **download_kwargs,
            trust_remote_code=False,
        )

    if hf_quantizer is not None:
        model.hf_quantizer = hf_quantizer
        if getattr(hf_quantizer, "supported", False):
            hf_quantizer.postprocess_model(model)
        else:
            model.config.quantization_config = hf_quantizer.quantization_config
            if getattr(hf_quantizer.quantization_config, "dequantize", False):
                model.config.__dict__.pop("quantization_config", None)
            else:
                from .model_base import PreTrainedModel

                for module in model.modules():
                    if isinstance(module, PreTrainedModel):
                        module.config._is_quantized = True

    if output_loading_info:
        return model, loading_info.to_dict()
    return model


def _init_added_embeddings_weights_with_mean(old_embeddings, new_embeddings, old_num_tokens, added_num_tokens):
    old_weight = old_embeddings.weight.data.to(torch.float32)
    mean_embeddings = torch.mean(old_weight, axis=0)
    centered = old_weight - mean_embeddings
    covariance = centered.T @ centered / old_num_tokens
    epsilon = 1e-9
    _, info = torch.linalg.cholesky_ex(epsilon * covariance)
    if bool((info == 0).all()):
        distribution = torch.distributions.multivariate_normal.MultivariateNormal(
            mean_embeddings, covariance_matrix=epsilon * covariance
        )
        new_embeddings.weight.data[-added_num_tokens:, :] = distribution.sample(
            sample_shape=(added_num_tokens,)
        ).to(old_embeddings.weight.dtype)
    else:
        new_embeddings.weight.data[-added_num_tokens:, :] = mean_embeddings[None, :].repeat(
            added_num_tokens, 1
        ).to(old_embeddings.weight.dtype)


def _init_added_lm_head_weights_with_mean(
    old_lm_head, new_lm_head, old_lm_head_dim, old_num_tokens, added_num_tokens, transposed=False
):
    if transposed:
        new_lm_head.weight.data = new_lm_head.weight.data.T
        old_lm_head.weight.data = old_lm_head.weight.data.T
    _init_added_embeddings_weights_with_mean(old_lm_head, new_lm_head, old_num_tokens, added_num_tokens)
    if transposed:
        new_lm_head.weight.data = new_lm_head.weight.data.T
        old_lm_head.weight.data = old_lm_head.weight.data.T


def _init_added_lm_head_bias_with_mean(old_lm_head, new_lm_head, added_num_tokens):
    bias_mean = torch.mean(old_lm_head.bias.data, axis=0, dtype=torch.float32)
    bias_std = torch.std(old_lm_head.bias.data, axis=0).to(torch.float32)
    new_lm_head.bias.data[-added_num_tokens:].normal_(mean=bias_mean, std=1e-9 * bias_std)


def _copy_lm_head_original_to_resized(
    new_lm_head, old_lm_head, num_tokens_to_copy, transposed, has_new_lm_head_bias
):
    if not transposed:
        new_lm_head.weight.data[:num_tokens_to_copy, :] = old_lm_head.weight.data[:num_tokens_to_copy, :]
    else:
        new_lm_head.weight.data[:, :num_tokens_to_copy] = old_lm_head.weight.data[:, :num_tokens_to_copy]
    if has_new_lm_head_bias:
        new_lm_head.bias.data[:num_tokens_to_copy] = old_lm_head.bias.data[:num_tokens_to_copy]


def _get_resized_embeddings(
    model, old_embeddings, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True
):
    if pad_to_multiple_of is not None:
        if not isinstance(pad_to_multiple_of, int):
            raise ValueError(
                f"Asking to pad the embedding matrix to a multiple of `{pad_to_multiple_of}`, which is not an integer."
            )
        if new_num_tokens is None:
            new_num_tokens = old_embeddings.weight.shape[0]
        new_num_tokens = ((new_num_tokens + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    if new_num_tokens is None:
        return old_embeddings

    old_num_tokens, old_embedding_dim = old_embeddings.weight.size()
    if old_num_tokens == new_num_tokens:
        old_embeddings.num_embeddings = new_num_tokens
        return old_embeddings
    if not isinstance(old_embeddings, nn.Embedding):
        raise TypeError(
            f"Old embeddings are of type {type(old_embeddings)}, which is not an instance of {nn.Embedding}. "
            "You should either use a different resize function or make sure that `old_embeddings` are an instance of `nn.Embedding`."
        )

    new_embeddings = nn.Embedding(
        new_num_tokens,
        old_embedding_dim,
        device=old_embeddings.weight.device,
        dtype=old_embeddings.weight.dtype,
    )
    if new_num_tokens > old_num_tokens and not mean_resizing:
        model._init_weights(new_embeddings)
    elif new_num_tokens > old_num_tokens and mean_resizing:
        added_num_tokens = new_num_tokens - old_num_tokens
        _init_added_embeddings_weights_with_mean(old_embeddings, new_embeddings, old_num_tokens, added_num_tokens)

    n = min(old_num_tokens, new_num_tokens)
    new_embeddings.weight.data[:n, :] = old_embeddings.weight.data[:n, :]
    old_embeddings.weight.data = new_embeddings.weight.data
    old_embeddings.num_embeddings = new_embeddings.weight.data.shape[0]
    if old_embeddings.padding_idx is not None and (new_num_tokens - 1) < old_embeddings.padding_idx:
        old_embeddings.padding_idx = None
    return old_embeddings


def _get_resized_lm_head(
    model, old_lm_head, new_num_tokens=None, transposed=False, mean_resizing=True
):
    if new_num_tokens is None:
        return old_lm_head
    old_num_tokens, old_lm_head_dim = (
        old_lm_head.weight.size() if not transposed else old_lm_head.weight.t().size()
    )
    if old_num_tokens == new_num_tokens:
        old_lm_head.out_features = new_num_tokens
        return old_lm_head
    if not isinstance(old_lm_head, nn.Linear):
        raise TypeError(
            f"Old language model head is of type {type(old_lm_head)}, which is not an instance of {nn.Linear}. "
            "You should either use a different resize function or make sure that `old_lm_head` are an instance of `nn.Linear`."
        )

    new_lm_head_shape = (old_lm_head_dim, new_num_tokens) if not transposed else (new_num_tokens, old_lm_head_dim)
    has_new_lm_head_bias = old_lm_head.bias is not None
    new_lm_head = nn.Linear(
        *new_lm_head_shape,
        bias=has_new_lm_head_bias,
        device=old_lm_head.weight.device,
        dtype=old_lm_head.weight.dtype,
    )
    if new_num_tokens > old_num_tokens and not mean_resizing:
        model._init_weights(new_lm_head)
    elif new_num_tokens > old_num_tokens and mean_resizing:
        added_num_tokens = new_num_tokens - old_num_tokens
        _init_added_lm_head_weights_with_mean(
            old_lm_head, new_lm_head, old_lm_head_dim, old_num_tokens, added_num_tokens, transposed
        )
        if has_new_lm_head_bias:
            _init_added_lm_head_bias_with_mean(old_lm_head, new_lm_head, added_num_tokens)

    num_tokens_to_copy = min(old_num_tokens, new_num_tokens)
    _copy_lm_head_original_to_resized(
        new_lm_head, old_lm_head, num_tokens_to_copy, transposed, has_new_lm_head_bias
    )
    setattr(new_lm_head, "_is_hf_initialized", True)
    return new_lm_head


def _reattach_hook(module, hook):
    from ....weight_loader.hooks import add_hook_to_module

    add_hook_to_module(module, hook)
    return module


def _resize_token_embeddings(model, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True):
    old_embeddings = model.get_input_embeddings()
    new_embeddings = _get_resized_embeddings(
        model, old_embeddings, new_num_tokens, pad_to_multiple_of, mean_resizing
    )
    if hasattr(old_embeddings, "_hf_hook"):
        _reattach_hook(new_embeddings, old_embeddings._hf_hook)
    old_embeddings_requires_grad = old_embeddings.weight.requires_grad
    new_embeddings.requires_grad_(old_embeddings_requires_grad)
    model.set_input_embeddings(new_embeddings)

    if pad_to_multiple_of is not None:
        new_num_tokens = new_embeddings.weight.shape[0]
    if model.get_output_embeddings() is not None:
        old_lm_head = model.get_output_embeddings()
        if isinstance(old_lm_head, nn.Embedding):
            new_lm_head = _get_resized_embeddings(
                model, old_lm_head, new_num_tokens, mean_resizing=mean_resizing
            )
        else:
            new_lm_head = _get_resized_lm_head(
                model, old_lm_head, new_num_tokens, mean_resizing=mean_resizing
            )
        if hasattr(old_lm_head, "_hf_hook"):
            _reattach_hook(new_lm_head, old_lm_head._hf_hook)
        old_lm_head_requires_grad = old_lm_head.weight.requires_grad
        new_lm_head.requires_grad_(old_lm_head_requires_grad)
        model.set_output_embeddings(new_lm_head)
    return model.get_input_embeddings()


def resize_token_embeddings(model, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True):
    """Resize input (and untied output) token embeddings and keep config in sync."""

    model_embeds = _resize_token_embeddings(model, new_num_tokens, pad_to_multiple_of, mean_resizing)
    if new_num_tokens is None and pad_to_multiple_of is None:
        return model_embeds
    vocab_size = model_embeds.weight.shape[0]
    model.config.get_text_config().vocab_size = vocab_size
    model.vocab_size = vocab_size
    model.tie_weights()
    return model_embeds


def save_pretrained(
    model,
    save_directory,
    is_main_process=True,
    state_dict=None,
    push_to_hub=False,
    max_shard_size="50GB",
    variant=None,
    token=None,
    save_peft_format=True,
    save_original_format=True,
    distributed_checkpoint=False,
    **kwargs,
):
    """Save the model's config, generation config and safetensors weights."""

    if push_to_hub:
        raise NotImplementedError("GPT-QModel does not upload checkpoints from `save_pretrained`.")
    if distributed_checkpoint:
        raise NotImplementedError("GPT-QModel does not write distributed checkpoints from `save_pretrained`.")
    save_directory = os.fspath(save_directory)
    if os.path.isfile(save_directory):
        raise ValueError(f"Provided path ({save_directory}) should be a directory, not a file")
    os.makedirs(save_directory, exist_ok=True)

    model.config.dtype = str(model.dtype).split(".")[1]
    model.config.architectures = [model.__class__.__name__]
    model.config.save_pretrained(save_directory)
    if model.can_generate():
        model.generation_config.save_pretrained(save_directory)

    if state_dict is None:
        state_dict = model.state_dict()
    else:
        state_dict = dict(state_dict)
    if model._keys_to_ignore_on_save:
        for ignore_key in model._keys_to_ignore_on_save:
            state_dict.pop(ignore_key, None)

    state_dict = remove_tied_weights_from_state_dict(state_dict, model)
    if save_original_format:
        state_dict = revert_weight_conversion(model, state_dict)

    weights_name = _add_variant("model.safetensors", variant)
    filename_pattern = weights_name.replace(".safetensors", "{suffix}.safetensors")
    from huggingface_hub import split_torch_state_dict_into_shards

    state_dict_split = split_torch_state_dict_into_shards(
        state_dict, filename_pattern=filename_pattern, max_shard_size=max_shard_size
    )

    weights_no_suffix = weights_name.replace(".safetensors", "")
    shard_pattern = pcre.compile(r"(.*?)-\d{5}-of-\d{5}")
    for filename in os.listdir(save_directory):
        full_filename = os.path.join(save_directory, filename)
        filename_no_suffix = filename.replace(".safetensors", "")
        if (
            filename.startswith(weights_no_suffix)
            and os.path.isfile(full_filename)
            and filename not in state_dict_split.filename_to_tensors
            and shard_pattern.fullmatch(filename_no_suffix) is not None
        ):
            os.remove(full_filename)

    metadata = {"format": "pt"}
    for shard_file, tensor_names in state_dict_split.filename_to_tensors.items():
        shard_state_dict = {}
        for tensor_name in tensor_names:
            tensor = state_dict.pop(tensor_name)
            shard_state_dict[tensor_name] = tensor.detach().contiguous()
        _save_safetensors(shard_state_dict, os.path.join(save_directory, shard_file), metadata=metadata)

    if state_dict_split.is_sharded:
        index = {
            "metadata": {
                "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
                **state_dict_split.metadata,
            },
            "weight_map": state_dict_split.tensor_to_filename,
        }
        save_index_file = os.path.join(save_directory, _add_variant("model.safetensors.index.json", variant))
        with open(save_index_file, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(index, indent=2, sort_keys=True) + "\n")


def _save_safetensors(tensors: dict, filename: str, metadata=None) -> None:
    from ....utils.safe import safetensors_save_file

    safetensors_save_file(tensors, filename, metadata=metadata)
