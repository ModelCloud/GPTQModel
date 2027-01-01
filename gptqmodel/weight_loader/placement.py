# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""``Placement``: the explicit language that binds module weights to devices.

A placement is a set of rules ``module-path -> target``::

    Placement({
        "":                       "cuda:0",       # everything not named below
        "model.layers.[0:16]":    "cuda:0",       # layers 0..15
        "model.layers.[16:32]":   "cuda:1",       # layers 16..31
        "model.norm":             "cuda:1",
        "lm_head":                "cuda:1",
        "model.vision_tower":     "cpu>cuda:0",   # stored on CPU, runs on cuda:0
        "model.audio_tower":      "disk>cuda:1",  # stored on disk, runs on cuda:1
    })

Paths
    Dotted module paths. ``""`` is the root. A segment ``[a:b]`` matches the
    integer child names ``a <= i < b`` (``[a:]`` is open ended), so a layer
    stack is written once instead of once per layer.

Targets
    ``"accel"`` / ``"accel:auto"``  the ``accel:auto`` policy (below)
    ``"<device>"``            weights live on and execute on ``<device>``
    ``"cpu>" + "<device>"``   weights live on CPU, execute on ``<device>``
    ``"disk>" + "<device>"``  weights live in the offload dir, execute on ``<device>``

    Devices are ``"accel:N"`` (recommended), torch device strings
    (``"cuda:1"``, ``"xpu:0"``, ``"mps"``, ``"cpu"``) or :class:`torch.device`.
    ``accel:N`` is the N-th device of whatever accelerator backend this host
    runs (CUDA, ROCm, XPU, NPU, MPS, ...), so prefer it: the same placement
    config then works on every backend. A bare ``int`` is rejected.

``accel:auto``
    The subtree of the rule is placed over every visible accelerator:
    *balanced* first (contiguous runs sized in proportion to each device's
    free memory, which is an even split on identical devices), then *best
    fit* (if a device cannot hold its run, units are re-packed first-fit in
    device order). It raises when the subtree does not fit at all; it never
    spills to CPU or disk on its own. Rules more specific than the auto rule
    keep their explicit targets. On a host without a visible accelerator the
    policy binds the subtree to CPU. An auto placement is bound to a concrete
    one with :meth:`Placement.bind` (``WeightLoader`` does that itself).

Resolution
    A tensor uses the most specific matching rule (most path segments). Two
    equally specific matches are an error, a tensor that matches no rule is an
    error, and a rule that matches no module of the model is an error. Apart
    from the opt-in ``accel:auto`` policy there is no memory probing and no
    silent default device; Accelerate's ``"auto"`` / ``"balanced"`` keywords
    are rejected.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from os import fspath
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import pcre
import torch
from torch import nn

from .device import ACCEL, accelerator_device


__all__ = ["Placement", "PlacementError", "Target"]

DISK = "disk"
_RANGE = pcre.compile(r"^\[(\d*):(\d*)\]$")
AUTO = "auto"
BUDGET = "budget"
_DEVICE_MAP_KEYWORDS = frozenset({"auto", "balanced", "balanced_low_0", "sequential"})

TargetLike = Union[str, torch.device, "Target"]


class PlacementError(ValueError):
    """An invalid or ambiguous placement."""


# Families with one device per process: ``cpu`` / ``cpu:0`` and ``mps`` /
# ``mps:0`` name the same device and must compare equal (#5713).
_SINGLE_DEVICE_TYPES = frozenset({"cpu", "mps"})


def _canonical(device: torch.device) -> torch.device:
    if device.type in _SINGLE_DEVICE_TYPES and device.index == 0:
        return torch.device(device.type)
    return device


def _reject_non_executable(device: torch.device, *, where: str, text=None) -> torch.device:
    """A storage-only device type can never execute a module."""

    if device.type == "meta":
        shown = text if text is not None else str(device)
        raise PlacementError(f"{where}: {shown!r} cannot execute; use 'disk>accel:0' style targets.")
    return device


def _device(value: Union[str, torch.device], *, where: str) -> torch.device:
    if isinstance(value, torch.device):
        return _reject_non_executable(_canonical(value), where=where)
    if isinstance(value, bool) or isinstance(value, int):
        raise PlacementError(
            f"{where}: bare ordinal {value!r} is ambiguous; write the device out, e.g. 'cuda:{value}'."
        )
    if not isinstance(value, str) or not value.strip():
        raise PlacementError(f"{where}: invalid device {value!r}.")
    text = value.strip()
    if text.lower() in _DEVICE_MAP_KEYWORDS:
        raise PlacementError(
            f"{where}: {text!r} is not a device. Placement is explicit: name a device per module path."
        )
    if text == DISK or text == "meta":
        raise PlacementError(f"{where}: {text!r} cannot execute; use 'disk>accel:0' style targets.")
    family, _, index = text.partition(":")
    if family == ACCEL:
        if index == AUTO or not index:
            raise PlacementError(f"{where}: {text!r} is a policy; it cannot be an offload execution device.")
        if not index.isdigit():
            raise PlacementError(f"{where}: invalid accelerator {text!r}; use 'accel:N' or 'accel:auto'.")
        try:
            return accelerator_device(int(index))
        except ValueError as exc:
            raise PlacementError(f"{where}: {exc}") from None
    try:
        device = _canonical(torch.device(text))
    except (RuntimeError, ValueError) as exc:
        raise PlacementError(f"{where}: invalid device {value!r}: {exc}") from None
    return _reject_non_executable(device, where=where, text=text)


@dataclass(frozen=True)
class Target:
    """Where a tensor is stored and where its module executes.

    Policy targets -- ``accel:auto`` (``"accel"`` / ``"accel:auto"``) and
    budgets (:meth:`Placement.budget`) -- are unresolved until the placement
    is bound to a model.
    """

    storage: Union[torch.device, str]  # torch.device, "disk", "auto" or "budget"
    execution: Optional[torch.device]
    # (device label, bytes) pairs for a budget policy, in packing order.
    budgets: Tuple[Tuple[str, int], ...] = ()

    @classmethod
    def parse(cls, value: TargetLike, *, where: str = "placement") -> "Target":
        if isinstance(value, Target):
            return value
        if isinstance(value, torch.device):
            device = _device(value, where=where)
            return cls(device, device)
        if isinstance(value, str) and value.strip() in (ACCEL, f"{ACCEL}:{AUTO}"):
            return AUTO_TARGET
        if isinstance(value, str) and ">" in value:
            storage_text, execution_text = (part.strip() for part in value.split(">", 1))
            execution = _device(execution_text, where=where)
            if storage_text == DISK:
                return cls(DISK, execution)
            storage = _device(storage_text, where=where)
            if storage.type != "cpu":
                raise PlacementError(f"{where}: only 'cpu>' and 'disk>' offload storage exist, got {value!r}.")
            if execution.type == "cpu":
                return cls(storage, storage)
            return cls(storage, execution)
        device = _device(value, where=where)
        return cls(device, device)

    @property
    def is_auto(self) -> bool:
        return self.storage == AUTO

    @property
    def is_budget(self) -> bool:
        return self.storage == BUDGET

    @property
    def is_policy(self) -> bool:
        """Resolved only by :meth:`Placement.bind` (``accel:auto`` or a budget)."""

        return self.storage in (AUTO, BUDGET)

    @property
    def offloaded(self) -> bool:
        if self.is_policy:
            return False
        return self.storage == DISK or self.storage != self.execution

    @property
    def on_disk(self) -> bool:
        return self.storage == DISK

    def __str__(self) -> str:
        if self.is_auto:
            return f"{ACCEL}:{AUTO}"
        if self.is_budget:
            return "budget(" + ", ".join(f"{device}={size}" for device, size in self.budgets) + ")"
        if not self.offloaded:
            return str(self.execution)
        return f"{self.storage}>{self.execution}"


AUTO_TARGET = Target(AUTO, None)


@dataclass(frozen=True)
class _Rule:
    key: str
    segments: Tuple[Union[str, Tuple[int, Optional[int]]], ...]
    target: Target

    @property
    def depth(self) -> int:
        return len(self.segments)

    def matches(self, parts: Sequence[str]) -> bool:
        if len(parts) < len(self.segments):
            return False
        for segment, part in zip(self.segments, parts):
            if isinstance(segment, tuple):
                if not part.isdigit():
                    return False
                index = int(part)
                start, stop = segment
                if index < start or (stop is not None and index >= stop):
                    return False
            elif segment != part:
                return False
        return True


def _parse_key(key: str) -> Tuple[Union[str, Tuple[int, Optional[int]]], ...]:
    if not isinstance(key, str):
        raise PlacementError(f"Placement keys are module paths (str), got {key!r}.")
    if key == "":
        return ()
    segments: List[Union[str, Tuple[int, Optional[int]]]] = []
    for part in key.split("."):
        if not part:
            raise PlacementError(f"Placement key {key!r} has an empty path segment.")
        match = _RANGE.match(part)
        if match is None:
            if "[" in part or "]" in part:
                raise PlacementError(f"Placement key {key!r}: ranges are written '[start:stop]'.")
            segments.append(part)
            continue
        start = int(match.group(1)) if match.group(1) else 0
        stop = int(match.group(2)) if match.group(2) else None
        if stop is not None and stop <= start:
            raise PlacementError(f"Placement key {key!r}: empty range [{start}:{stop}].")
        segments.append((start, stop))
    return tuple(segments)


def _split(name: str) -> List[str]:
    return name.split(".") if name else []


class Placement:
    """Explicit module-path -> :class:`Target` rules. See the module docstring."""

    def __init__(self, rules: Mapping[str, TargetLike], *, offload_dir=None):
        self.offload_dir = fspath(offload_dir) if offload_dir is not None else None
        if not isinstance(rules, Mapping) or not rules:
            raise PlacementError("A Placement needs at least one rule.")
        parsed = []
        for key, value in rules.items():
            parsed.append(_Rule(key, _parse_key(key), Target.parse(value, where=f"placement[{key!r}]")))
        self._rules: Tuple[_Rule, ...] = tuple(parsed)

    # ----------------------------------------------------------------- builders
    @classmethod
    def single(cls, device: TargetLike, *, offload_dir=None) -> "Placement":
        """The whole model on one target."""

        return cls({"": device}, offload_dir=offload_dir)

    @classmethod
    def split(
        cls,
        stack: str,
        count: int,
        devices: Sequence[TargetLike],
        *,
        rest: Optional[TargetLike] = None,
        overrides: Optional[Mapping[str, TargetLike]] = None,
        offload_dir=None,
    ) -> "Placement":
        """Split ``stack.[0:count]`` into contiguous, near-equal runs over ``devices``.

        Layer ``i`` goes to ``devices[i * len(devices) // count]``. Everything
        else goes to ``rest`` (default: the first device); ``overrides`` adds
        more rules (for example ``{"lm_head": "cuda:1"}``).
        """

        if count < 1:
            raise PlacementError(f"Placement.split: `count` must be >= 1, got {count}.")
        if not devices:
            raise PlacementError("Placement.split: `devices` is empty.")
        rules: Dict[str, TargetLike] = {"": rest if rest is not None else devices[0]}
        start = 0
        slots = len(devices)
        for slot, device in enumerate(devices):
            # First layer that maps past this slot under i -> i * slots // count.
            stop = next((i for i in range(start, count) if i * slots // count > slot), count)
            if stop > start:
                rules[f"{stack}.[{start}:{stop}]"] = device
            start = stop
        for key, value in (overrides or {}).items():
            rules[key] = value
        return cls(rules, offload_dir=offload_dir)

    @classmethod
    def budget(cls, budgets: Mapping[str, Union[int, str]], *, offload_dir=None) -> "Placement":
        """Pack the model into explicit per-device byte budgets, in the given order.

        ``Placement.budget({"accel:0": "20GiB", "accel:1": "20GiB", "cpu": "64GiB"})``
        binds (:meth:`bind`) to :func:`.planner.plan_budget`: units are packed
        in module order, never split, never over a budget; a ``"cpu"`` budget
        means CPU offload executing on the first accelerator and ``"disk"``
        disk offload. A model that does not fit raises.
        """

        from .device import convert_file_size_to_int

        if not isinstance(budgets, Mapping) or not budgets:
            raise PlacementError("Placement.budget needs a non-empty mapping of device -> size.")
        pairs = []
        for key, size in budgets.items():
            if not isinstance(key, str):
                raise PlacementError(f"Placement.budget keys are device strings ('accel:0', 'cpu', 'disk'), got {key!r}.")
            label = key.strip()
            if label not in ("cpu", DISK):
                _device(label, where=f"budget[{key!r}]")
            pairs.append((label, convert_file_size_to_int(size)))
        return cls({"": Target(BUDGET, None, tuple(pairs))}, offload_dir=offload_dir)

    # --------------------------------------------------------------- resolving
    @property
    def rules(self) -> Dict[str, Target]:
        return {rule.key: rule.target for rule in self._rules}

    def _match(self, name: str) -> Optional[_Rule]:
        parts = _split(name)
        best: Optional[_Rule] = None
        tied: List[_Rule] = []
        for rule in self._rules:
            if not rule.matches(parts):
                continue
            if best is None or rule.depth > best.depth:
                best, tied = rule, []
            elif rule.depth == best.depth:
                tied.append(rule)
        if tied and any(other.target != best.target for other in tied):
            keys = ", ".join(repr(rule.key) for rule in [best, *tied])
            raise PlacementError(f"`{name}` matches equally specific rules with different targets: {keys}.")
        return best

    def resolve(self, name: str) -> Target:
        """Target of a tensor or module path. Raises when nothing matches."""

        rule = self._match(name)
        if rule is None:
            raise PlacementError(f"No placement rule covers `{name}` (add a rule or a '' root rule).")
        if rule.target.is_policy:
            raise PlacementError(
                f"`{name}` uses the {rule.target} policy (rule {rule.key!r}); bind the placement to a model first."
            )
        return rule.target

    def _direct_tensor_targets(self, model: nn.Module, name: str) -> List[Target]:
        module = model if not name else model.get_submodule(name)
        targets = []
        for tensor_name, _ in module.named_parameters(recurse=False):
            targets.append(self.resolve(f"{name}.{tensor_name}" if name else tensor_name))
        for tensor_name, _ in module.named_buffers(recurse=False):
            targets.append(self.resolve(f"{name}.{tensor_name}" if name else tensor_name))
        return targets

    def module_target(self, model: nn.Module, name: str) -> Target:
        """Most specific target for a module's own tensors.

        Tensor rules outrank the module and root rules, exactly as they do
        during ``WeightLoader.load``. A module can execute on only one device,
        so if its own tensors resolve to different targets the placement cannot
        be honoured and this raises instead of silently picking one.
        """

        targets = self._direct_tensor_targets(model, name)
        if not targets:
            return self.resolve(name)
        unique = list(dict.fromkeys(targets))
        if len(unique) > 1:
            raise PlacementError(
                f"`{name}` has its own tensors placed on different targets "
                f"({', '.join(str(target) for target in unique)}); a module executes on one device."
            )
        return unique[0]

    @property
    def is_bound(self) -> bool:
        """``False`` while any rule is a policy (``accel:auto`` or a budget)."""

        return not any(rule.target.is_policy for rule in self._rules)

    def bind(
        self,
        model: nn.Module,
        *,
        dtype: Optional[torch.dtype] = None,
        tied_groups: Iterable[Sequence[str]] = (),
    ) -> "Placement":
        """Resolve every policy rule against ``model``; returns a concrete placement.

        ``dtype`` is the floating dtype the tensors will have after loading
        (sizes of a meta-built model are measured at that width). A tied-weight
        group can only hold one tensor, so every member follows the group's
        first registered member (the input embedding of a tied head) -- also
        for explicit rules that split it (#4866). ``tied_groups`` names groups
        of parameter names that will be tied but are not shared yet (an untied
        meta shell, #6513). Returns ``self`` when nothing had to change.
        """

        from .planner import _co_locate_ties, plan_auto, plan_budget

        tied_groups = tuple(tied_groups)
        if self.is_bound:
            ordered = OrderedDict((rule.key, rule.target) for rule in self._rules)
            _co_locate_ties(model, ordered, tied_groups)
            if ordered == OrderedDict((rule.key, rule.target) for rule in self._rules):
                return self
            return Placement(ordered, offload_dir=self.offload_dir)

        rules: Dict[str, TargetLike] = {rule.key: rule.target for rule in self._rules}
        for rule in self._rules:
            if rule.target.is_budget:
                if rule.key != "":
                    raise PlacementError(f"A budget policy applies to the whole model ('' rule), not {rule.key!r}.")
                rules.update(
                    plan_budget(model, dict(rule.target.budgets), dtype=dtype, tied_groups=tied_groups).rules
                )
                continue
            if not rule.target.is_auto:
                continue
            owned = lambda name, _rule=rule: self._match(name) is _rule  # noqa: E731
            for key, target in plan_auto(model, rule.key, owned, dtype=dtype).items():
                rules[key] = target

        ordered = OrderedDict(rules)
        _co_locate_ties(model, ordered, tied_groups)
        return Placement(ordered, offload_dir=self.offload_dir)

    def check_rules(self, model: nn.Module) -> None:
        """Every non-root rule must name a module, parameter or buffer of ``model``.

        This is the typo check: a rule that matches nothing would otherwise be
        silently ignored. It does not require every tensor to be covered, so a
        partial ``WeightLoader.load(..., modules=[...])`` can validate the
        rules it declares without demanding a complete placement.
        """

        module_parts = [_split(name) for name, _ in model.named_modules()]
        tensor_parts = [_split(name) for name, _ in model.named_parameters(remove_duplicate=False)]
        tensor_parts += [_split(name) for name, _ in model.named_buffers()]
        for rule in self._rules:
            if rule.depth == 0:
                continue
            if not any(len(parts) >= rule.depth and rule.matches(parts) for parts in module_parts + tensor_parts):
                raise PlacementError(f"Placement rule {rule.key!r} matches no module or tensor of the model.")

    def check(self, model: nn.Module) -> None:
        """Every rule must match ``model`` and every tensor must resolve."""

        self.check_rules(model)
        for name, _ in model.named_parameters():
            self.resolve(name)
        for name, _ in model.named_buffers():
            self.resolve(name)

    def module_targets(self, model: nn.Module) -> Dict[str, Target]:
        """Concrete ``module name -> Target`` entries, one per rule match.

        Range rules expand to every matching module at the rule's depth, so the
        result is a plain legacy-style map that also loaders and savers can read.
        """

        entries: Dict[str, Target] = {}
        names = [name for name, _ in model.named_modules()]
        for rule in sorted(self._rules, key=lambda r: r.depth):
            if rule.depth == 0:
                entries[""] = rule.target
                continue
            for name in names:
                parts = _split(name)
                if len(parts) == rule.depth and rule.matches(parts):
                    entries[name] = self.resolve(name)
        return entries

    def concrete_rules(self, model: nn.Module) -> Dict[str, Target]:
        """Rules with every ``[a:b]`` range expanded to matching module and tensor names.

        Plain keys (module or tensor paths) are kept verbatim; resolution is
        unchanged because an expanded key has the range rule's depth.
        """

        if not self.is_bound:
            raise PlacementError("Bind the placement to the model before expanding it.")
        names = None
        expanded: Dict[str, Target] = {}
        for rule in self._rules:
            if not any(isinstance(segment, tuple) for segment in rule.segments):
                expanded[rule.key] = rule.target
                continue
            if names is None:
                # Match the tensor paths accepted by check_rules, including
                # tied parameter names, without scanning tensors for plain plans.
                names = [name for name, _ in model.named_modules()]
                names.extend(name for name, _ in model.named_parameters(remove_duplicate=False))
                names.extend(name for name, _ in model.named_buffers(remove_duplicate=False))
            for name in names:
                parts = _split(name)
                if len(parts) == rule.depth and rule.matches(parts):
                    expanded[name] = rule.target
        return expanded

    def storage_map(self, model: nn.Module) -> Dict[str, Union[str, torch.device]]:
        """``module -> storage`` (``torch.device`` or ``"disk"``), as published in ``hf_device_map``."""

        return {name: target.storage for name, target in self.module_targets(model).items()}

    def execution_devices(self) -> List[torch.device]:
        """Distinct execution devices, in rule order."""

        seen: List[torch.device] = []
        for rule in self._rules:
            if rule.target.is_policy:
                continue
            if rule.target.execution not in seen:
                seen.append(rule.target.execution)
        return seen

    def rule_for(self, name: str):
        """The rule that decides ``name`` (internal; may be an auto rule)."""

        return self._match(name)

    @property
    def needs_offload_dir(self) -> bool:
        return any(rule.target.on_disk for rule in self._rules)

    def describe(self) -> str:
        width = max(len(rule.key or "<root>") for rule in self._rules)
        lines = [f"  {(rule.key or '<root>').ljust(width)}  ->  {rule.target}" for rule in self._rules]
        return "Placement:\n" + "\n".join(lines)

    def __repr__(self) -> str:
        body = ", ".join(f"{rule.key!r}: {str(rule.target)!r}" for rule in self._rules)
        return f"Placement({{{body}}})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Placement) and self.rules == other.rules

    def __iter__(self) -> Iterable[Tuple[str, Target]]:
        return iter((rule.key, rule.target) for rule in self._rules)
