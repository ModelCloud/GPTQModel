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
    keep their explicit targets. An auto placement is bound to a concrete one
    with :meth:`Placement.bind` (``WeightLoader`` does that itself).

Resolution
    A tensor uses the most specific matching rule (most path segments). Two
    equally specific matches are an error, a tensor that matches no rule is an
    error, and a rule that matches no module of the model is an error. Apart
    from the opt-in ``accel:auto`` policy there is no memory probing and no
    silent default device; Accelerate's ``"auto"`` / ``"balanced"`` keywords
    are rejected.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from .device import ACCEL, accelerator_device


__all__ = ["Placement", "PlacementError", "Target"]

DISK = "disk"
_RANGE = re.compile(r"^\[(\d*):(\d*)\]$")
AUTO = "auto"
_DEVICE_MAP_KEYWORDS = frozenset({"auto", "balanced", "balanced_low_0", "sequential"})

TargetLike = Union[str, torch.device, "Target"]


class PlacementError(ValueError):
    """An invalid or ambiguous placement."""


def _device(value: Union[str, torch.device], *, where: str) -> torch.device:
    if isinstance(value, torch.device):
        return value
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
        return torch.device(text)
    except (RuntimeError, ValueError) as exc:
        raise PlacementError(f"{where}: invalid device {value!r}: {exc}") from None


@dataclass(frozen=True)
class Target:
    """Where a tensor is stored and where its module executes.

    ``Target.AUTO`` (``"accel"`` / ``"accel:auto"``) is unresolved until the
    placement is bound to a model.
    """

    storage: Union[torch.device, str]  # torch.device, "disk", or "auto"
    execution: Optional[torch.device]

    @classmethod
    def parse(cls, value: TargetLike, *, where: str = "placement") -> "Target":
        if isinstance(value, Target):
            return value
        if isinstance(value, torch.device):
            return cls(value, value)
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
    def offloaded(self) -> bool:
        if self.is_auto:
            return False
        return self.storage == DISK or self.storage != self.execution

    @property
    def on_disk(self) -> bool:
        return self.storage == DISK

    def __str__(self) -> str:
        if self.is_auto:
            return f"{ACCEL}:{AUTO}"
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

    def __init__(self, rules: Mapping[str, TargetLike]):
        if not isinstance(rules, Mapping) or not rules:
            raise PlacementError("A Placement needs at least one rule.")
        parsed = []
        for key, value in rules.items():
            parsed.append(_Rule(key, _parse_key(key), Target.parse(value, where=f"placement[{key!r}]")))
        self._rules: Tuple[_Rule, ...] = tuple(parsed)

    # ----------------------------------------------------------------- builders
    @classmethod
    def single(cls, device: TargetLike) -> "Placement":
        """The whole model on one target."""

        return cls({"": device})

    @classmethod
    def split(
        cls,
        stack: str,
        count: int,
        devices: Sequence[TargetLike],
        *,
        rest: Optional[TargetLike] = None,
        overrides: Optional[Mapping[str, TargetLike]] = None,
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
        return cls(rules)

    @classmethod
    def from_device_map(
        cls,
        device_map: Mapping[str, Union[int, str, torch.device]],
        *,
        offload_execution: Optional[Union[str, torch.device]] = None,
        cpu_offload: bool = False,
    ) -> "Placement":
        """Convert an explicit legacy ``device_map`` dict.

        Integer values are ordinals of ``offload_execution``'s family when
        given, else of CUDA. ``"disk"`` entries become ``disk><offload_execution>``
        and, with ``cpu_offload=True``, ``"cpu"`` entries become
        ``cpu><offload_execution>``. Keyword maps (``"auto"``...) are rejected.
        """

        if isinstance(device_map, str):
            raise PlacementError(
                f"device_map={device_map!r} is a placement policy, not a placement. "
                "Pass an explicit Placement / dict of module path -> device."
            )
        family = torch.device(offload_execution).type if offload_execution is not None else "cuda"
        rules: Dict[str, TargetLike] = {}
        for key, value in device_map.items():
            if isinstance(value, int) and not isinstance(value, bool):
                value = torch.device(family, value)
            if isinstance(value, str) and value == DISK:
                if offload_execution is None:
                    raise PlacementError(f"device_map[{key!r}] = 'disk' needs an `offload_execution` device.")
                value = f"disk>{torch.device(offload_execution)}"
            elif cpu_offload and offload_execution is not None and str(value) == "cpu":
                value = f"cpu>{torch.device(offload_execution)}"
            rules[key] = value
        return cls(rules)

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
        if rule.target.is_auto:
            raise PlacementError(
                f"`{name}` uses {ACCEL}:{AUTO} (rule {rule.key!r}); bind the placement to a model first."
            )
        return rule.target

    @property
    def is_bound(self) -> bool:
        """``False`` while any rule is ``accel:auto``."""

        return not any(rule.target.is_auto for rule in self._rules)

    def bind(self, model: nn.Module, *, dtype: Optional[torch.dtype] = None) -> "Placement":
        """Resolve every ``accel:auto`` rule against ``model``; returns a concrete placement.

        ``dtype`` is the floating dtype the tensors will have after loading
        (sizes of a meta-built model are measured at that width).
        """

        if self.is_bound:
            return self
        from .planner import plan_auto

        rules: Dict[str, TargetLike] = {rule.key: rule.target for rule in self._rules}
        for rule in self._rules:
            if not rule.target.is_auto:
                continue
            owned = lambda name, _rule=rule: self._match(name) is _rule  # noqa: E731
            for key, target in plan_auto(model, rule.key, owned, dtype=dtype).items():
                rules[key] = target
        from .planner import _co_locate_ties

        ordered = OrderedDict(rules)
        _co_locate_ties(model, ordered)
        return Placement(ordered)

    def check(self, model: nn.Module) -> None:
        """Every rule must name a module of ``model``; every tensor must resolve."""

        module_parts = [_split(name) for name, _ in model.named_modules()]
        tensor_parts = [_split(name) for name, _ in model.named_parameters()]
        tensor_parts += [_split(name) for name, _ in model.named_buffers()]
        for rule in self._rules:
            if rule.depth == 0:
                continue
            if not any(len(parts) >= rule.depth and rule.matches(parts) for parts in module_parts + tensor_parts):
                raise PlacementError(f"Placement rule {rule.key!r} matches no module or tensor of the model.")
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

    def device_map(self, model: nn.Module) -> Dict[str, Union[str, torch.device]]:
        """Legacy storage map (``"disk"`` / ``torch.device``) for ``model``."""

        return {name: target.storage for name, target in self.module_targets(model).items()}

    def execution_devices(self) -> List[torch.device]:
        """Distinct execution devices, in rule order."""

        seen: List[torch.device] = []
        for rule in self._rules:
            if rule.target.is_auto:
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
