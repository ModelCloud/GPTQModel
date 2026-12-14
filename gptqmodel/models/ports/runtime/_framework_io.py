# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-boundary bridge to the framework model loader and saver.

Ports inherit the package-owned base in ``model_base.py``. Weight load/save is
still framework work, so it stays here, behind the boundary: the bridge class
mixes the framework loader machinery under the package class, runs the load,
then restores the package class on the returned instance. Nothing in the
modeling forward path touches this module.
"""

from __future__ import annotations

from copy import copy
from dataclasses import replace

import pcre
import torch
from transformers.core_model_loading import (
    Concatenate,
    Interleave,
    MergeModulelist,
    Transpose,
    WeightConverter,
    WeightRenaming,
    apply_renamings,
)
from transformers.modeling_utils import PreTrainedModel as _FrameworkModel

from gptqmodel.weight_loader import safe_open
from gptqmodel_torch.checkpoint_keys import expert_projection_bias_candidates, native_checkpoint_key_mapping


_GATED_BANKS = ("gate_up_proj", "fused_gate_up")
_SINGLE_BANKS = (
    ("down_proj", ("down", "down_proj", "w2"), expert_projection_bias_candidates("down_proj")),
    ("down", ("down", "down_proj", "w2"), expert_projection_bias_candidates("down")),
    ("up", ("up", "up_proj"), expert_projection_bias_candidates("up")),
    ("up_proj", ("up", "up_proj"), expert_projection_bias_candidates("up_proj")),
)
_GATED_SPLIT_PAIRS = (("gate", "up"), ("gate_proj", "up_proj"), ("w1", "w3"))


def _checkpoint_keys(state_dict, checkpoint_files, *, read_legacy=False):
    if state_dict is not None:
        yield from state_dict
        return
    for file in checkpoint_files or ():
        path = str(file)
        if path.endswith(".safetensors"):
            with safe_open(path, framework="pt") as handle:
                yield from handle.keys()
        elif read_legacy and path.endswith((".bin", ".pt", ".pth")):
            loaded = torch.load(path, map_location="meta", weights_only=True)
            if isinstance(loaded, dict):
                yield from loaded


class _CheckpointAlias(WeightRenaming):
    """An exact key alias that reverses to a literal checkpoint name."""

    def __init__(self, source, target):
        self.source = source
        super().__init__(f"^{pcre.escape(source)}$", target)

    def reverse_transform(self):
        return _CheckpointAlias(self.target_patterns[0], self.source)


def canonical_checkpoint_renamings(runtime, state_dict, checkpoint_files, conversions):
    """Resolve aliases against their runtime owners after structural key renames."""
    renamings = [copy(conversion) for conversion in conversions if isinstance(conversion, WeightRenaming)]
    structural_keys = {
        apply_renamings(key, renamings)
        for key in _checkpoint_keys(state_dict, checkpoint_files)
    }
    names = native_checkpoint_key_mapping(runtime, structural_keys - runtime)
    return [_CheckpointAlias(source, target) for source, target in sorted(names.items())]


def _existing_converter_matches(existing, target_key: str, source_suffixes: tuple[str, ...]) -> bool:
    for transform in existing or ():
        if not isinstance(transform, WeightConverter):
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

    checkpoint_keys = set(_checkpoint_keys(state_dict, checkpoint_files, read_legacy=True))
    if not checkpoint_keys:
        return []

    base_prefix = getattr(model, "base_model_prefix", "") or ""
    converters = []
    for prefix, module, params in fused_modules:
        is_transposed = bool(getattr(module, "is_transposed", False))
        is_concatenated = bool(getattr(module, "is_concatenated", True))
        prefixes = _candidate_prefixes(prefix, base_prefix)

        # 1. Gated fused banks (gate_up_proj / fused_gate_up) + optional 2D bias.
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

        # 2. Single-projection 3D banks (down_proj / down / up / up_proj) + optional 2D bias.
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


def _bridge(cls: type) -> type:
    if issubclass(cls, _FrameworkModel):
        return cls
    return type(cls.__name__, (cls, _FrameworkModel), {"__module__": cls.__module__})


def _proxy(model):
    bridge = _bridge(type(model))
    proxy = bridge.__new__(bridge)
    object.__setattr__(proxy, "__dict__", model.__dict__)
    return proxy


def _restore(result, cls):
    """Return ``result`` wearing the package class again."""
    if isinstance(result, tuple):
        model, *rest = result
        if model.__class__ is not cls:
            model.__class__ = cls
        return (model, *rest)
    if result.__class__ is not cls:
        result.__class__ = cls
    return result


def from_pretrained(cls, *args, **kwargs):
    bridge = _bridge(cls)
    return _restore(_FrameworkModel.from_pretrained.__func__(bridge, *args, **kwargs), cls)


def from_config(cls, config, **kwargs):
    bridge = _bridge(cls)
    return _restore(_FrameworkModel._from_config.__func__(bridge, config, **kwargs), cls)


def save_pretrained(model, *args, **kwargs):
    return _FrameworkModel.save_pretrained(_proxy(model), *args, **kwargs)


def resize_token_embeddings(model, *args, **kwargs):
    return _FrameworkModel.resize_token_embeddings(_proxy(model), *args, **kwargs)


def load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
    extra_converters = _split_expert_weight_converters(
        model, state_dict, checkpoint_files, getattr(load_config, "weight_mapping", None)
    )
    if extra_converters:
        load_config = replace(
            load_config,
            weight_mapping=[*(load_config.weight_mapping or ()), *extra_converters],
        )
    return _FrameworkModel._load_pretrained_model(
        model, state_dict, checkpoint_files, load_config, expected_keys
    )
