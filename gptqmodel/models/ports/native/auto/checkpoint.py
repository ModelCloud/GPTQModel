# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize framework conversion destinations at the native checkpoint boundary."""

from collections import defaultdict
from copy import copy
from dataclasses import replace

from gptqmodel.weight_loader import safe_open
from gptqmodel_torch.attention_keys import ATTENTION_PROJECTION_ALIASES, canonicalize_attention_key
from gptqmodel_torch.checkpoint_keys import (
    canonicalize_checkpoint_leaf,
    canonicalize_container_key,
    native_checkpoint_key_mapping,
)

from ...runtime import (
    WeightRenaming,
    apply_renamings,
    get_checkpoint_conversion_mapping,
    is_weight_converter,
    is_weight_renaming,
)
from ...runtime.model_base import PreTrainedModel as _PortModel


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

    def module_exists(module_path):
        prefix = f"{module_path}."
        inner = f".{module_path}."
        return any(name.startswith(prefix) or inner in name for name in runtime)

    sources = [suffix]
    if has_context:
        # Framework converters may name a released container (``attn.q_proj``,
        # ``attention.k_proj``) while the port registers the canonical one
        # (``self_attn.q``). Try the canonical container only when the receiver
        # has that module, so a family that keeps ``attn`` resolves to its own
        # container instead.
        containerized = canonicalize_container_key(suffix, exists=module_exists)
        if containerized != suffix:
            sources.append(containerized)

    for source in sources:
        for container, canonicalize in (
            ("mlp", canonicalize_checkpoint_leaf),
            ("self_attn", canonicalize_attention_key),
        ):
            candidate = canonicalize(source if has_context else f"{container}.{source}")
            if candidate == suffix:
                continue
            if has_context:
                if module_exists(candidate) or any(path.endswith(f".{candidate}") for path in runtime) or any(
                    module.endswith(f".{candidate}") for module in modules
                ):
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
    # Framework converter destinations are literal suffixes of the receiving
    # parameter paths. Use the same vocabulary as source-key normalization.
    modules = {".".join(name.split(".")[:-1]) for name in runtime}
    target_groups = {}
    for conversion in conversions:
        if is_weight_converter(conversion):
            for pattern in conversion.target_patterns:
                suffix = pattern.lstrip(".")
                if all(part.isidentifier() for part in suffix.split(".")):
                    target_groups.setdefault(suffix.count(".") + 1, set()).add(suffix)

    mapping = {}
    for width, targets in target_groups.items():
        suffixes = {".".join(path.split(".")[-width:]) for path in runtime}
        mapping.update(native_checkpoint_key_mapping(suffixes, targets - suffixes))

    for conversion in conversions:
        if not is_weight_converter(conversion):
            yield conversion
            continue
        targets = []
        for pattern in conversion.target_patterns:
            suffix = pattern.lstrip(".")
            separator = pattern[:len(pattern) - len(suffix)]
            target = _literal_canonical_target(suffix, runtime, modules)
            if target is None:
                target = mapping.get(suffix)
            if target is None:
                target = _scoped_attention_target(suffix, conversion.scope_prefix, runtime)
            targets.append(separator + (target or suffix))
        if targets == conversion.target_patterns:
            yield conversion
        else:
            yield conversion.copy(conversion.source_patterns, targets, operations=conversion.operations)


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
        scope_prefix = module_name.removeprefix(base_model_prefix) if base_model_prefix else module_name
        scope_prefix = scope_prefix.removeprefix(".")
        for transform in conversions:
            transform.scope_prefix = scope_prefix
            transform.base_model_prefix = base_model_prefix
        scoped.extend(conversions)
        seen[class_name].append(module_name)
        if not found_via_class and model_type:
            seen[model_type].append(module_name)
    return scoped


def canonical_checkpoint_load_config(
    model, state_dict, checkpoint_files, load_config, *, include_scoped_submodules=True
):
    scoped = _scoped_submodule_conversions(model) if include_scoped_submodules else []
    if not load_config.weight_mapping and not scoped:
        return load_config
    runtime = set(model.state_dict())
    conversions = list(_canonical_converter_targets([*(load_config.weight_mapping or ()), *scoped], runtime))
    renamings = [copy(conversion) for conversion in conversions if is_weight_renaming(conversion)]
    structural_keys = {
        apply_renamings(key, renamings)
        for key in _checkpoint_keys(state_dict, checkpoint_files)
    }
    names = native_checkpoint_key_mapping(
        runtime,
        structural_keys - runtime,
        base_model_prefix=getattr(model, "base_model_prefix", None),
    )
    # Keep the rename reversible: ``save_pretrained`` swaps the patterns, so
    # anchored regex spellings would be written back as literal key suffixes.
    conversions.extend(WeightRenaming(source, target) for source, target in sorted(names.items()))
    return replace(load_config, weight_mapping=conversions)
