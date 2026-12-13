# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize framework conversion destinations at the native checkpoint boundary."""

from copy import copy
from dataclasses import replace

import pcre
from transformers.core_model_loading import WeightConverter, WeightRenaming, apply_renamings

from gptqmodel.weight_loader import safe_open
from gptqmodel_torch.attention_keys import ATTENTION_PROJECTION_ALIASES
from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping


def _checkpoint_keys(state_dict, checkpoint_files):
    if state_dict is not None:
        yield from state_dict
        return
    for path in checkpoint_files or ():
        if str(path).endswith(".safetensors"):
            with safe_open(path, framework="pt") as checkpoint:
                yield from checkpoint.keys()


def _scoped_attention_target(suffix, scope, runtime):
    # A scoped QKV split may specify only q_proj.weight. Recover the missing
    # attention container from the receiver before canonicalizing that suffix.
    projection, _, parameter = suffix.partition(".")
    if not scope or projection not in ATTENTION_PROJECTION_ALIASES or parameter not in {"weight", "bias"}:
        return None
    source = f".{suffix}"
    canonical = f"{ATTENTION_PROJECTION_ALIASES[projection]}.{parameter}"
    scoped = [name for name in runtime if f".{scope}." in f".{name}"]
    if any(name.endswith(source) for name in scoped):
        return None
    if any(name.endswith(f".self_attn.{canonical}") or name.endswith(f".cross_attn.{canonical}") for name in scoped):
        return canonical
    return None


def _canonical_converter_targets(conversions, runtime):
    # Framework converter destinations are literal suffixes of the receiving
    # parameter paths. Use the same vocabulary as source-key normalization.
    target_groups = {}
    for conversion in conversions:
        if isinstance(conversion, WeightConverter):
            for pattern in conversion.target_patterns:
                suffix = pattern.lstrip(".")
                if all(part.isidentifier() for part in suffix.split(".")):
                    target_groups.setdefault(suffix.count(".") + 1, set()).add(suffix)

    mapping = {}
    for width, targets in target_groups.items():
        suffixes = {".".join(path.split(".")[-width:]) for path in runtime}
        mapping.update(native_checkpoint_key_mapping(suffixes, targets - suffixes))

    for conversion in conversions:
        if not isinstance(conversion, WeightConverter):
            yield conversion
            continue
        targets = []
        for pattern in conversion.target_patterns:
            suffix = pattern.lstrip(".")
            separator = pattern[:len(pattern) - len(suffix)]
            target = mapping.get(suffix)
            if target is None:
                target = _scoped_attention_target(suffix, conversion.scope_prefix, runtime)
            targets.append(separator + (target or suffix))
        if targets == conversion.target_patterns:
            yield conversion
        else:
            yield conversion.copy(conversion.source_patterns, targets, operations=conversion.operations)


def canonical_checkpoint_load_config(model, state_dict, checkpoint_files, load_config):
    if not load_config.weight_mapping:
        return load_config
    runtime = set(model.state_dict())
    conversions = list(_canonical_converter_targets(load_config.weight_mapping, runtime))
    renamings = [copy(conversion) for conversion in conversions if isinstance(conversion, WeightRenaming)]
    structural_keys = {
        apply_renamings(key, renamings)
        for key in _checkpoint_keys(state_dict, checkpoint_files)
    }
    names = native_checkpoint_key_mapping(runtime, structural_keys - runtime)
    conversions.extend(WeightRenaming(f"^{pcre.escape(source)}$", target)
                       for source, target in sorted(names.items()))
    return replace(load_config, weight_mapping=conversions)
