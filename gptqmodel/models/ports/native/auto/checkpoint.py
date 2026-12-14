# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize framework conversion destinations at the native checkpoint boundary."""

from collections import defaultdict
from copy import copy
from dataclasses import replace

from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import PermuteForRope, WeightConverter

from gptqmodel_torch.attention_keys import ATTENTION_PROJECTION_ALIASES, canonicalize_attention_key
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, native_checkpoint_key_mapping

from ...runtime._framework_io import canonical_checkpoint_renamings
from ...runtime.model_base import PreTrainedModel as _PortModel


def _scoped_attention_target(suffix, runtime):
    # A QKV split may name only the projection and parameter. Check whether
    # the receiving scope owns the corresponding canonical attention leaf.
    projection, _, parameter = suffix.partition(".")
    if projection not in ATTENTION_PROJECTION_ALIASES or parameter not in {"weight", "bias"}:
        return None
    canonical = f"{ATTENTION_PROJECTION_ALIASES[projection]}.{parameter}"
    if any(name.endswith(f".self_attn.{canonical}") or name.endswith(f".cross_attn.{canonical}") for name in runtime):
        return canonical
    return None


def _literal_canonical_target(suffix, runtime, modules):
    """Canonical runtime spelling of one literal converter destination.

    Framework converters name their destination with the released spelling
    (``mlp.gate_proj.weight``), while the ports receive the canonical one
    (``mlp.gate.weight``). Resolve the released leaf lexically and only adopt
    the result when the runtime actually has that module: a family whose
    released ``gate_proj`` is a MoE router keeps its ``router`` leaf, because
    the lexical ``gate`` does not exist there.
    """
    if not suffix or any(character in suffix for character in "\\[](){}*+?|^$"):
        return None
    has_context = "." in suffix
    for container, canonicalize in (
        ("mlp", canonicalize_checkpoint_leaf),
        ("self_attn", canonicalize_attention_key),
    ):
        candidate = canonicalize(suffix if has_context else f"{container}.{suffix}")
        if candidate == suffix:
            continue
        if has_context:
            if any(path == candidate or path.endswith(f".{candidate}") for path in runtime):
                return candidate
            continue
        prefix = f"{container}."
        if not candidate.startswith(prefix):
            continue
        leaf = candidate[len(prefix):]
        if any(module.endswith(f".{leaf}") for module in modules):
            return leaf
    return None


def _canonical_converter_targets(conversions, runtime):
    # A sibling can use the same released destination for a different role.
    # Resolve each suffix against the converter's own receiving subtree.
    scopes = {}
    suffixes_by_scope = {}
    for conversion in conversions:
        if not isinstance(conversion, WeightConverter):
            yield conversion
            continue

        scope = (conversion.base_model_prefix, conversion.scope_prefix)
        if scope not in scopes:
            base, prefix = scope
            if prefix is None:
                scoped = runtime
            else:
                owners = [".".join(part for part in scope if part)]
                if prefix and prefix != owners[0]:
                    owners.append(prefix)
                scoped = {name for name in runtime if any(name.startswith(f"{owner}.") for owner in owners)}
                if prefix == "" and not base:
                    scoped = runtime
            scopes[scope] = scoped, {name.rpartition(".")[0] for name in scoped}
        scoped, modules = scopes[scope]

        targets = []
        for pattern in conversion.target_patterns:
            suffix = pattern.lstrip(".")
            if not all(part.isidentifier() or part.isdecimal() for part in suffix.split(".")):
                targets.append(pattern)
                continue
            width = suffix.count(".") + 1
            if (scope, width) not in suffixes_by_scope:
                suffixes_by_scope[scope, width] = {
                    ".".join(path.split(".")[-width:]) for path in scoped | modules
                }
            suffixes = suffixes_by_scope[scope, width]
            if suffix in suffixes:
                targets.append(pattern)
                continue
            target = _literal_canonical_target(suffix, scoped, modules)
            if target is None:
                target = native_checkpoint_key_mapping(suffixes, (suffix,)).get(suffix)
            if target is None and conversion.scope_prefix is not None:
                target = _scoped_attention_target(suffix, scoped)
            separator = pattern[:len(pattern) - len(suffix)]
            targets.append(separator + (target or suffix))

        if targets == conversion.target_patterns:
            yield conversion
        else:
            operations = []
            for operation in conversion.operations:
                if isinstance(operation, PermuteForRope) and operation.permute_layer_names is not None:
                    operation = copy(operation)
                    names = operation.permute_layer_names
                    operation.permute_layer_names = [
                        *names,
                        *(target for released, target in zip(conversion.target_patterns, targets)
                          if released != target and any(name in released for name in names)),
                    ]
                operations.append(operation)
            yield conversion.copy(conversion.source_patterns.copy(), targets, operations=operations)


def _scoped_submodule_conversions(model):
    """Framework conversions that only apply inside a nested port submodel.

    The framework walks every ``PreTrainedModel`` submodule and scopes its
    registered mapping to that submodule's prefix. The ports are not framework
    ``PreTrainedModel`` instances, so that walk skips them and a composite port
    (an omni thinker, a text decoder nested in a multimodal wrapper) loses the
    key renames and expert fusions its own ``model_type`` registers.
    """
    base_model_prefix = getattr(model, "base_model_prefix", None)
    if not isinstance(base_model_prefix, str):
        base_model_prefix = ""
    config = getattr(model, "config", None)
    root_type = getattr(config, "model_type", None)
    root_class = type(model).__name__

    seen = defaultdict(list)
    root_conversions = get_checkpoint_conversion_mapping(root_class)
    if root_conversions is None and root_type is not None:
        root_conversions = get_checkpoint_conversion_mapping(root_type)
        if root_conversions is not None:
            seen[root_type].append("")
    if root_conversions is not None:
        seen[root_class].append("")

    scoped = []
    for module_name, submodule in model.named_modules():
        if not module_name or not isinstance(submodule, _PortModel):
            continue
        sub_config = getattr(submodule, "config", None)
        if sub_config is None:
            continue
        class_name = type(submodule).__name__
        model_type = getattr(sub_config, "model_type", None)
        if any(seen_path == "" or module_name.startswith(seen_path + ".") for seen_path in seen[class_name]):
            continue
        conversions = get_checkpoint_conversion_mapping(class_name)
        found_via_class = conversions is not None
        if not found_via_class:
            if model_type and any(
                seen_path == "" or module_name.startswith(seen_path + ".")
                for seen_path in seen[model_type]
            ):
                continue
            if model_type is not None:
                conversions = get_checkpoint_conversion_mapping(model_type)
        if conversions is None:
            continue
        if module_name == base_model_prefix:
            scope_prefix = ""
        else:
            scope_prefix = module_name.removeprefix(f"{base_model_prefix}.")
        for transform in conversions:
            transform.scope_prefix = scope_prefix
            transform.base_model_prefix = base_model_prefix
        scoped.extend(conversions)
        seen[class_name].append(module_name)
        if not found_via_class and model_type:
            seen[model_type].append(module_name)
    return scoped


def canonical_checkpoint_load_config(model, state_dict, checkpoint_files, load_config):
    scoped = _scoped_submodule_conversions(model)
    if not load_config.weight_mapping and not scoped:
        return load_config
    runtime = set(model.state_dict())
    conversions = list(_canonical_converter_targets([*(load_config.weight_mapping or ()), *scoped], runtime))
    conversions.extend(canonical_checkpoint_renamings(runtime, state_dict, checkpoint_files, conversions))
    return replace(load_config, weight_mapping=conversions)
