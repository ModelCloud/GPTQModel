# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ fold declarations and the role-derived default fold set of a layer.

``AWQFoldDeclaration`` is the one relation format between an AWQ scale source
and the modules that read its output. ``canonical_awq_folds`` derives the
default set for one constructed decoder layer from the module plan and the
definition's declared blocks, without a "previous module" fallback:

1. **norm -> block.** The nearest norm declared in an all-non-quantized block
   before a block of quantized projections feeds the projections whose input
   width matches it. A present quantized block in between stops the search; an
   absent one (an alternative mixer this layer does not own) does not. A
   width-matching norm that is ``nosrc`` or not foldable leaves the block
   unscaled; a ``postnorm`` norm is skipped.
2. **MoE.** A MoE gate/up block reads the norm before the MoE root even across
   a parallel branch. Routers, shared-expert gates and dense (``:!``) expert
   gate/up projections under the root are compensated consumers.
3. **``:in=`` siblings.** A block whose search is blocked reuses the norm of an
   earlier block with the same ``:in=<tag>``; both merge into one group.
4. **v -> o and up -> down** between quantized siblings of one parent, gated
   by width and by the legacy GQA shape gate.
5. **Declared data.** A definition's ``awq_folds`` adds the folds these rules
   cannot name (a projection without a v/o/up/down role, or a norm the block
   walk does not reach). A declared fold applies to the layers that own its
   source and is emitted after the block holding its first target.

Folds are emitted in block order and merged by source, so one source has one
group.

``BaseQModel.awq_fold_declarations`` returns this set by default and
``awq_get_modules_for_scaling`` builds the AWQ scaling groups from it; a
definition with ``awq_groups_from_tree_order`` still uses the tree tracker.
``tests/module_tree/test_awq_fold_inventory.py`` pins both against every
``MODEL_MAP`` type's effective plan.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from gptqmodel_torch.layout import is_transformers_conv1d

from ..quantization.awq.fold_rules import gain_width
from ..quantization.awq.quantize.scale import is_foldable_source
from ..quantization.norm_tuning import norm_type_of
from .module_plan import ModulePlan, ModuleSpec


# The AWQ folds of a concrete layer variant: the role-derived default plus
# ``awq_folds`` data, or a definition's ``awq_fold_declarations`` override. The
# declaration is resolved against the constructed layer before scale search or
# any weight mutation; a malformed path is rejected with the layer and path.
# ``[]`` declares that no fold is qualified, so the layer is quantized plainly.
@dataclass(frozen=True)
class AWQFoldDeclaration:
    """One qualified AWQ fold for a concrete layer variant.

    Paths are relative to the decoder layer. ``source`` is divided by the
    searched channel scale, ``targets`` are the quantized projections that read
    that output and receive the scale, and ``consumers`` are additional
    non-quantized modules that read the same output and must be compensated.

    ``boundary`` is the module whose forward scores a candidate scale and
    ``span_roots`` marks a group whose targets live in sibling branches the
    boundary cannot replay; those are folded but not scored. ``merge_by_source``
    fills both: ``None`` becomes ``_default_boundary`` (``None`` there means the
    single target itself). A ``span_roots`` fold needs a ``boundary``.
    ``partial_replay`` marks a fold whose targets or consumers the boundary
    replay may not execute (phi4mm's modality adapters): the members that run
    are scored and every member is folded.
    """

    source: str
    targets: Tuple[str, ...]
    consumers: Tuple[str, ...] = ()
    boundary: Optional[str] = None
    span_roots: bool = False
    partial_replay: bool = False

    def __post_init__(self):
        object.__setattr__(self, "targets", _awq_fold_paths(self.targets))
        object.__setattr__(self, "consumers", _awq_fold_paths(self.consumers))


def _awq_fold_paths(value) -> Tuple[str, ...]:
    """Normalize one declared path or a sequence of paths to a tuple.

    A declaration accepts either spelling, so the length is intentionally
    caller-defined: ``"a.b"`` and ``["a.b"]`` both mean one path.
    """

    if isinstance(value, str):
        return (value,)
    if value is None:
        return ()
    try:
        return tuple(value)
    except TypeError:
        return (value,)


def _awq_common_parent(paths: Sequence[str]) -> str:
    """Deepest module path that contains every declared target path."""

    if not paths:
        return ""
    split = [path.split(".") for path in paths]
    common = []
    for parts in zip(*split):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    return ".".join(common)


def _default_boundary(source: str, targets: Sequence[str]) -> Optional[str]:
    """Replay module of a fold that declares none.

    A source outside the first target's top-level block (a norm feeding
    ``attn.*``) replays that block; several targets replay their deepest common
    parent; a single sibling target (``v -> o``) replays itself (``None``).
    """

    first = targets[0]
    if _top(source) != _top(first) and "." in first:
        return _top(first)
    if len(targets) > 1:
        return _awq_common_parent(targets) or None
    return None


def _in_tags(spec: Optional[ModuleSpec]) -> Tuple[str, ...]:
    return () if spec is None else tuple(flag[3:] for flag in spec.flags if flag.startswith("in="))


def _top(path: str) -> str:
    return path.split(".", 1)[0]


def _parent(path: str) -> str:
    return path.rsplit(".", 1)[0] if "." in path else ""


def _input_width(module: nn.Module) -> Optional[int]:
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return None
    return int(weight.shape[0 if is_transformers_conv1d(module) else 1])


def _norm_width(module: nn.Module) -> Optional[int]:
    """Width of a per-channel norm, else ``None`` (not a norm, or no 1-D gain)."""

    return gain_width(module) if norm_type_of(module) is not None else None


def _block_entries(plan: ModulePlan, modules: Dict[str, nn.Module], block: Sequence[str]):
    """Resolved ``(path, spec, quantized)`` entries of one declared block."""

    entries = []
    for raw in block:
        path = raw.split(":", 1)[0]
        module = modules.get(path)
        if module is None:
            continue
        spec = plan.find(path)
        quantized = ":" not in raw and spec is not None and spec.quantize and _input_width(module) is not None
        entries.append((path, spec, quantized))
    return entries


def _find_norm(history, modules, block_paths, *, moe_gate_up: bool):
    """Nearest declared norm before a block, plus the non-quantized run after it.

    Walk back over earlier blocks. Only an all-non-quantized block (a declared
    norm/router run) can hold the source; a block with a present quantized
    projection stops the walk, because that projection produces this block's
    input. A MoE gate/up block is the exception: the routed and shared experts
    of every branch read the norm before the MoE root (sequential or parallel
    decoder), so it walks past quantized blocks. A width-matching norm is the
    producer: it is the fold source unless it is ``nosrc`` or not foldable,
    which leaves the block unscaled. ``postnorm`` norms consume the block
    output and are skipped.
    """

    run = []
    widths = {_input_width(modules[path]) for path in block_paths}
    for entries in reversed(history):
        if any(quantized for _, _, quantized in entries):
            if moe_gate_up:
                continue
            return None, run
        for path, spec, _ in reversed(entries):
            module = modules[path]
            flags = set(spec.flags) if spec is not None else set()
            width = _norm_width(module)
            if width is None or "postnorm" in flags or width not in widths:
                run.insert(0, path)
                continue
            if "nosrc" in flags or not is_foldable_source(module):
                return None, run
            return (path, width), run
    return None, run


def _linear_edges(entries, layer_entries, modules, gqa_shape_gate) -> List[AWQFoldDeclaration]:
    """``v -> o`` and ``up -> down`` folds onto ``entries`` from a quantized sibling."""

    folds = []
    for path, spec, quantized in entries:
        target = modules[path]
        if not quantized or not isinstance(target, nn.Linear):
            continue
        for target_role, source_role in (("o", "v"), ("down", "up")):
            if target_role not in spec.roles:
                continue
            sources = [
                source_path
                for source_path, source_spec, source_quantized in layer_entries
                if source_quantized
                and source_path != path
                and _parent(source_path) == _parent(path)
                and source_role in source_spec.roles
                and "nosrc" not in source_spec.flags
                and isinstance(modules[source_path], nn.Linear)
                and modules[source_path].out_features == target.in_features
            ]
            if not sources:
                continue
            source = modules[sources[-1]]
            if spec.template in gqa_shape_gate and source.weight.shape != target.weight.shape:
                continue
            folds.append(AWQFoldDeclaration(sources[-1], (path,)))
    return folds


def canonical_awq_folds(
    plan: ModulePlan,
    layer: nn.Module,
    blocks: Sequence[Sequence[str]],
    *,
    gqa_shape_gate: Sequence[str] = (),
    declared: Sequence[AWQFoldDeclaration] = (),
) -> List[AWQFoldDeclaration]:
    """Derive the default AWQ folds of ``layer`` from module-plan roles.

    ``blocks`` are the definition's declared quantization blocks for AWQ
    (``full_layer_modules(config, is_awq_quantize=True, include_capture_only=True)``):
    they fix stage order and the routed-expert expansion. ``gqa_shape_gate``
    lists ``o`` templates whose ``v -> o`` fold also needs equal weight shapes
    (``awq_scale_optimize_shape_dependent_modules``, the llm-awq GQA gate).
    ``declared`` is the definition's ``awq_folds``: a fold whose source this
    layer does not own is skipped, and every other declared path must resolve.
    The result is merged by source, in block order.
    """

    modules = dict(layer.named_modules())
    explicit_folds = [fold for fold in declared if fold.source in modules]
    declared = explicit_folds
    for fold in declared:
        missing = [path for path in fold.targets + fold.consumers if path not in modules]
        if missing:
            raise ValueError(f"awq_folds `{fold.source}`: {missing} do not resolve on {type(layer).__name__}")
    gqa_shape_gate = set(gqa_shape_gate or ())
    layer_entries = [entry for block in blocks for entry in _block_entries(plan, modules, block)]
    norm_by_tag: Dict[str, Tuple[str, int]] = {}
    blocked_sources: Dict[str, str] = {}
    history = []
    folds: List[AWQFoldDeclaration] = []
    for block in blocks:
        entries = _block_entries(plan, modules, block)
        members = [path for path, _, quantized in entries if quantized]
        # A dense sibling can follow its tagged producer in a separate
        # block with no quantized members to trigger the norm search.
        for path, spec, quantized in entries:
            if quantized or spec is None or {"noconsumer", "postnorm"} & set(spec.flags):
                continue
            for tag in _in_tags(spec):
                shared = norm_by_tag.get(tag)
                if shared is not None and is_transformers_conv1d(modules[path]) and _input_width(modules[path]) == shared[1]:
                    blocked_sources.setdefault(shared[0], path)
        if members:
            tags = {tag for path in members for tag in _in_tags(plan.find(path))}
            moe_gate_up = any(
                plan.is_moe(path) and {"gate", "up"} & set(plan.roles(path)) for path in members
            )
            norm, run = _find_norm(history, modules, members, moe_gate_up=moe_gate_up)
            if norm is None and len(tags) == 1:
                norm, run = norm_by_tag.get(next(iter(tags))), []
            if norm is not None:
                source, width = norm
                if len(tags) == 1:
                    norm_by_tag[next(iter(tags))] = norm
                targets = tuple(path for path in members if _input_width(modules[path]) == width)
                consumers = [
                    path
                    for path, spec, quantized in [e for block_entries in history for e in block_entries if e[0] in run] + entries
                    if not quantized
                    and (spec is None or not ({"noconsumer", "postnorm"} & set(spec.flags)))
                    and _input_width(modules[path]) == width
                ]
                for root in plan.moe_roots():
                    owner = modules.get(root.template)
                    if owner is None or not any(path.startswith(f"{root.template}.") for path in targets):
                        continue
                    # Every branch of the MoE root reads its input: routers and
                    # shared-expert gates (direct children with a 2-D weight),
                    # and the gate/up of an expert family kept dense (`:!`).
                    readers = [(f"{root.template}.{name}", child) for name, child in owner.named_children()]
                    readers += [
                        (path, module)
                        for path, module in modules.items()
                        if path.startswith(f"{root.template}.")
                        and (spec := plan.find(path)) is not None
                        and not spec.quantize
                        and {"gate", "up"} & set(spec.roles)
                    ]
                    for child_path, child in readers:
                        child_spec = plan.find(child_path)
                        if (child_spec is None or not child_spec.quantize) and child_path not in consumers and _input_width(child) == width:
                            consumers.append(child_path)
                transposed_reader = next(
                    (path for path in (*targets, *consumers) if is_transformers_conv1d(modules[path])), None
                )
                if transposed_reader is not None:
                    # A fold would change the shared norm for every branch, including
                    # ones discovered in other blocks with the same input tag.
                    blocked_sources.setdefault(source, transposed_reader)
                elif targets:
                    folds.append(AWQFoldDeclaration(source, targets, tuple(consumers)))
        folds.extend(_linear_edges(entries, layer_entries, modules, gqa_shape_gate))
        placed = [fold for fold in declared if fold.targets[0] in members]
        folds.extend(placed)
        declared = [fold for fold in declared if fold not in placed]
        history.append(entries)
    if declared:
        raise ValueError(f"awq_folds {[fold.source for fold in declared]}: first target is not a quantized block member")
    for fold in explicit_folds:
        if fold.source in blocked_sources:
            reader = blocked_sources[fold.source]
            raise ValueError(f"awq_folds `{fold.source}`: reader `{reader}` has an [in, out] weight")
    return merge_by_source([fold for fold in folds if fold.source not in blocked_sources])


def merge_by_source(folds: Sequence[AWQFoldDeclaration]) -> List[AWQFoldDeclaration]:
    """Merge folds that share a source into one group, keeping first-seen order.

    One source is divided once, so it has one group. A fold without a boundary
    gets ``_default_boundary``. The first fold keeps its boundary; when the
    merged targets leave it (parallel branches of one norm), the group spans
    roots: the boundary's members are scored and the rest are folded with the
    same scale. A fold that adds only consumers keeps the group's boundary.
    """

    merged: Dict[str, AWQFoldDeclaration] = {}
    for fold in folds:
        if fold.boundary is None:
            fold = replace(fold, boundary=_default_boundary(fold.source, fold.targets))
        base = merged.get(fold.source)
        if base is None:
            merged[fold.source] = fold
            continue
        added = tuple(path for path in fold.targets if path not in base.targets)
        targets = base.targets + added
        consumers = base.consumers + tuple(path for path in fold.consumers if path not in base.consumers)
        boundary, span_roots = base.boundary, base.span_roots
        if added:
            boundary = _awq_common_parent(targets) or base.boundary
            span_roots = boundary is not None and any(
                path != boundary and not path.startswith(f"{boundary}.") for path in targets
            )
        partial_replay = base.partial_replay or fold.partial_replay
        merged[fold.source] = AWQFoldDeclaration(base.source, targets, consumers, boundary, span_roots, partial_replay)
    return list(merged.values())


__all__ = ["AWQFoldDeclaration", "canonical_awq_folds", "merge_by_source"]
