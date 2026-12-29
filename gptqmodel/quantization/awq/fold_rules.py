# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""One fold-legality rule set for AWQ scaling groups.

A group divides its source's output channels by a searched scale and multiplies
every module reading that output by it. These pure functions decide whether it
may, and return a ``Verdict``; each caller keeps its outcome and its place in
the pipeline (table in docs/awq-scaling-groups.md): the planner filter drops,
declared folds and layer conflicts raise, and the replay check falls back.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import torch
from torch import nn

from gptqmodel_torch.layout import is_transformers_conv1d

from .quantize.scale import is_foldable_source
from .utils.module import get_op_by_name, get_op_name


OK, DROP, FALLBACK, RAISE = "ok", "drop", "fallback", "raise"
# Module-tree flag: the leaf's output does not feed the next consumer directly.
NO_SCALE_SOURCE = "nosrc"


class Verdict(NamedTuple):
    kind: str = OK
    reason: str = ""
    path: str = ""  # the offending layer-relative path, for declared folds


def source_width(module) -> Optional[int]:
    """Channels a fold source produces: a 1-D gain's length or a Linear's rows."""

    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    if weight.ndim == 1:
        return int(weight.numel())
    if weight.ndim == 2 and isinstance(module, nn.Linear):
        return int(weight.shape[0])
    return None


def gain_width(module) -> Optional[int]:
    """A 1-D ``nn.Parameter`` gain's length, else ``None`` (unlike ``source_width``: no plain tensor or Linear)."""

    weight = getattr(module, "weight", None)
    return int(weight.numel()) if isinstance(weight, nn.Parameter) and weight.ndim == 1 else None


def weight_reads(module, width: int) -> bool:
    """Whether ``module`` owns a 2-D parameter with ``width`` input channels."""

    weight = getattr(module, "weight", None)
    input_axis = 0 if is_transformers_conv1d(module) else 1
    return isinstance(weight, nn.Parameter) and weight.ndim == 2 and weight.shape[input_axis] == width


def reads_width(module, width: int) -> bool:
    """``weight_reads``, except that an ``nn.Linear`` is judged by ``in_features``."""

    return module.in_features == width if isinstance(module, nn.Linear) else weight_reads(module, width)


def source_problem(module, spec, *, foldable: bool = False) -> Optional[str]:
    """Why the module plan forbids ``module`` as a fold source, else ``None``.

    ``nosrc`` declares a residual add, a non-homogeneous activation or a second
    reader after the leaf. Nothing multiplies back the rows of a 2-D source the
    plan does not quantize (#4651: Jamba's excluded ``mamba.dt_proj``).
    ``foldable`` (declared folds) also requires a gain ``apply_scale`` can
    divide; for planner groups ``apply_scale`` skips such a source itself.
    """

    if NO_SCALE_SOURCE in spec.flags:
        return "source is declared `nosrc` and cannot absorb a fold"
    if foldable and not is_foldable_source(module):
        return f"source {type(module).__name__} is not a foldable scale source"
    weight = getattr(module, "weight", None)
    if not spec.quantize and isinstance(weight, torch.Tensor) and weight.ndim == 2:
        return "non-quantized Linear source would not be compensated"
    return None


def width_mismatch(source, target) -> bool:
    """Whether ``source`` provably produces another width than Linear ``target`` reads."""

    width = source_width(source)
    return (
        source is not target
        and isinstance(target, nn.Linear)
        and width is not None
        and width != target.weight.shape[1]
    )


def _name(layer, module, default=None):
    try:
        return get_op_name(layer, module)
    except Exception:  # noqa: BLE001 - an unresolvable module has no plan spec
        return default


def planned_group(layer, plan, node) -> Verdict:
    """``DROP`` a planner node whose source the plan forbids or whose gain norm
    cannot feed its first target. A Linear source's width is checked by
    ``check_layer``, after the conflict check."""

    source = node.get("prev_op")
    name = _name(layer, source) if source is not None else None
    spec = plan.find(name) if name else None
    weight = getattr(source, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.numel() == 0:
        # A config-disabled projection (for example Klear's shared experts with
        # `n_shared_experts=0`) is materialized as a zero-sized Linear. It has
        # no output to divide and no weight to absorb a scale, so the declared
        # fold is not a scaling group.
        return Verdict(DROP, "source owns no weight elements", name or "")
    problem = source_problem(source, spec) if spec is not None else None
    targets = node.get("layers") or []
    if problem is None and targets and not isinstance(source, nn.Linear) and width_mismatch(source, targets[0]):
        problem = f"gain width {source_width(source)} does not match the first target's input"
    return Verdict(DROP, problem, name or "") if problem else Verdict()


def _declared_module(layer, path, kind: str, index: int):
    if not isinstance(path, str) or not path:
        shown = path if isinstance(path, str) else f"<declaration {index}>.{kind}"
        return None, Verdict(RAISE, f"{kind} must be a non-empty layer-relative path", shown)
    try:
        return layer.get_submodule(path), None
    except AttributeError:
        return None, Verdict(RAISE, f"{kind} does not resolve on this layer", path)


def declared_fold(layer, plan, fold, index: int, claimed) -> Verdict:
    """``RAISE`` at the first rule declaration ``index`` breaks (source, then
    targets, then consumers), else ``OK``. ``claimed`` maps each target and
    consumer path of the layer's earlier declarations to its source."""

    source_path = fold.source
    if not isinstance(source_path, str) or not source_path:
        return Verdict(RAISE, "source must be a non-empty layer-relative path", f"<declaration {index}>.source")
    # Every accepted declaration claimed at least one target.
    if source_path in claimed.values():
        return Verdict(RAISE, "source is declared more than once", source_path)
    source, failed = _declared_module(layer, source_path, "source", index)
    if failed:
        return failed
    spec = plan.find(source_path)
    width = source_width(source)
    problem = "source is not declared by the module tree" if spec is None else (
        source_problem(source, spec, foldable=True)
    )
    if problem is None and width is None:
        problem = "source has no per-channel gain width"
    if problem is None and not fold.targets:
        problem = "declaration has no targets"
    if problem:
        return Verdict(RAISE, problem, source_path)

    owners = dict(claimed)
    for path in fold.targets:
        target, failed = _declared_module(layer, path, "target", index)
        if failed:
            return failed
        spec = plan.find(path)
        previous = owners.get(path)
        if spec is None or not spec.quantize:
            reason = "target is not a quantized module in the module tree"
        elif is_transformers_conv1d(target) or getattr(getattr(target, "weight", None), "ndim", 0) != 2:
            # A quantized router (Qwen3-Next's AWQ tree) applies its 2-D weight as a Linear does.
            reason = f"target {type(target).__name__} has no [out, in] weight"
        elif path == source_path:
            reason = "target is the fold source"
        elif previous is not None:
            reason = "target is declared twice" if previous == source_path else (
                f"target is already scaled by source `{previous}`"
            )
        elif int(target.weight.shape[1]) != width:
            reason = f"target input width {int(target.weight.shape[1])} does not match source width {width}"
        else:
            owners[path] = source_path
            continue
        return Verdict(RAISE, reason, path)
    # One forward must score every target (the common parent is the replay),
    # unless the fold spans sibling branches of its declared boundary.
    if not (fold.span_roots and fold.boundary) and len({path.split(".", 1)[0] for path in fold.targets}) > 1:
        return Verdict(RAISE, "multi-target fold has no common parent module for search replay", fold.targets[0])

    for path in fold.consumers:
        consumer, failed = _declared_module(layer, path, "consumer", index)
        if failed:
            return failed
        spec = plan.find(path)
        previous = owners.get(path)
        weight = getattr(consumer, "weight", None)
        if spec is not None and spec.quantize:
            reason = "consumer is a quantized module; declare it in targets"
        elif path == source_path:
            reason = "consumer is the fold source"
        elif previous is not None:
            reason = f"consumer is already claimed by source `{previous}`"
        elif is_transformers_conv1d(consumer):
            reason = f"consumer {type(consumer).__name__} has no [out, in] weight"
        elif not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            reason = "consumer has no 2-D weight to compensate"
        elif int(weight.shape[1]) != width:
            reason = f"consumer input width {int(weight.shape[1])} does not match source width {width}"
        else:
            owners[path] = source_path
            continue
        return Verdict(RAISE, reason, path)
    return Verdict()


def _weight_key(module) -> int:
    weight = getattr(module, "weight", None)
    return id(weight) if isinstance(weight, torch.Tensor) else id(module)


def check_layer(layer, groups) -> List[Verdict]:
    """One verdict per planned group, before any data-dependent filtering.

    A source with two groups, or a target/consumer weight in two groups (or
    tied), makes every verdict ``RAISE``. Otherwise a Linear->Linear group whose
    widths differ is ``DROP`` (clip plus plain quantization, no scale).
    """

    sources, members = set(), set()
    for group in groups:
        source = group.get("prev_op")
        if _weight_key(source) in sources:
            reason = f"AWQ: source `{get_op_name(layer, source)}` has multiple scaling groups; merge them first."
            return [Verdict(RAISE, reason)] * len(groups)
        sources.add(_weight_key(source))
        targets = list(group.get("layers") or [])
        targets.extend(get_op_by_name(layer, name) for name in group.get("_scale_consumers") or [])
        for target in targets:
            if _weight_key(target) in members:
                reason = f"AWQ: target `{get_op_name(layer, target)}` has overlapping scaling groups or tied weights."
                return [Verdict(RAISE, reason)] * len(groups)
            members.add(_weight_key(target))

    verdicts = []
    for group in groups:
        source, first = group.get("prev_op"), (group.get("layers") or [None])[0]
        if isinstance(source, nn.Linear) and width_mismatch(source, first):
            verdicts.append(Verdict(DROP, (
                f"dimension mismatch prev_op={_name(layer, source, str(source))} shape={tuple(source.weight.shape)} "
                f"first_layer={_name(layer, first, str(first))} shape={tuple(first.weight.shape)}"
            )))
        else:
            verdicts.append(Verdict())
    return verdicts


def check_replay(
    layer, source, layers, inp, boundary, consumers=None, *, fold_layers=None, span_roots=False,
) -> Tuple[Verdict, list]:
    """``(FALLBACK, [])`` unless live bindings, widths and the replay boundary
    fit, else ``(OK, replayed (name, module) pairs)``.

    ``fold_layers`` are folded but not scored; they must still bind and match
    the width. ``span_roots`` lets them and the consumers sit outside the
    boundary: sibling branches of one norm read the same tensor (Falcon-H1
    attention and Mamba, #4741; a Cohere2-MoE router beside ``self_attn``,
    #4898), and ``apply_scale`` compensates consumers through its consumer map.
    """

    def fallback(reason):
        return Verdict(FALLBACK, reason), []

    try:
        source_name = get_op_name(layer, source)
        boundary_name = get_op_name(layer, boundary)
        targets = [(get_op_name(layer, target), target) for target in layers]
        readers = [(name, get_op_by_name(layer, name)) for name in consumers or ()]
    except ValueError as exc:
        return fallback(f"AWQ: scaling group does not resolve on the live layer: {exc}")
    if not targets or not isinstance(inp, torch.Tensor) or inp.ndim < 2 or inp.numel() == 0:
        return fallback(f"AWQ: source `{source_name}` requires targets and nonempty replay features.")
    if is_transformers_conv1d(source):
        return fallback(f"AWQ: source `{source_name}` has an [in, out] weight and cannot absorb a scale.")
    width = inp.shape[-1]
    seen = {id(target) for target in layers}
    extra = []
    for target in fold_layers or ():
        if id(target) not in seen:
            seen.add(id(target))
            extra.append((get_op_name(layer, target), target))
    weights = set()
    for name, target in targets + extra + readers:
        if is_transformers_conv1d(target):
            return fallback(f"AWQ: reader `{name}` has an [in, out] weight and cannot absorb a scale.")
        weight = getattr(target, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.shape[1] != width:
            return fallback(f"AWQ: target `{name}` does not accept the {width}-channel source input.")
        if id(weight) in weights:
            return fallback(f"AWQ: duplicate or tied target `{name}` in one scaling group.")
        weights.add(id(weight))
    source_weight = getattr(source, "weight", None)
    if isinstance(source_weight, torch.Tensor) and source is not layers[0]:
        if source_weight.ndim in (1, 2) and source_weight.shape[0] != width:
            return fallback(f"AWQ: source `{source_name}` cannot produce {width} channels.")
    inside = {id(child) for child in boundary.modules()}
    checked = targets if span_roots else targets + extra + readers
    outside = [name for name, target in checked if id(target) not in inside]
    if outside:
        return fallback(
            f"AWQ: replay boundary `{boundary_name}` does not contain targets {outside} for source "
            f"`{source_name}`; a matching replay input and boundary are required."
        )
    if span_roots:
        # Consumers outside the boundary are folded, not replayed.
        readers = [(name, reader) for name, reader in readers if id(reader) in inside]
    return Verdict(), targets + readers

