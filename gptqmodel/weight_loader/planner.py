# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Build a :class:`Placement` for a concrete model with a named, explicit policy.

Two policies never read device memory; they are deterministic and logged by
the caller. The third, ``accel:auto``, is the only one that looks at free
memory, and only when a placement asks for it:

``plan_layers(model, devices)``
    Decoder blocks are split into contiguous, near-equal runs over
    ``devices``. Modules before the first block (embeddings, vision towers)
    go to the first device; modules after the last block (final norm, head)
    go to the last device.

``plan_budget(model, budgets)``
    Units (decoder blocks and every other top-level tensor owner) are packed
    in module order onto ``budgets`` (``{device: bytes or "10GiB"}``, in the
    given order), never splitting a unit and never exceeding a budget. A
    ``"cpu"`` budget becomes ``cpu><first accelerator>`` offload and
    ``"disk"`` becomes ``disk><first accelerator>``. A model that does not fit
    raises.

``plan_auto(model, key, ...)`` (the ``accel`` / ``accel:auto`` target)
    Balanced, then best fit, over every visible accelerator. Units are
    assigned in module order to contiguous runs whose sizes are proportional
    to each device's free memory (times ``headroom``); when a run does not fit
    its device, the units are re-packed first-fit in device order. Raises when
    nothing fits.

All keep every tied-weight group on one device (the device of the group's
first member), because a tie can only hold one tensor.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple, Union

import torch
from torch import nn

from .device import accelerator_count, accelerator_device, accelerator_free_memory, convert_file_size_to_int
from .placement import DISK, Placement, PlacementError, Target
from .tensors import find_tied_parameters


__all__ = ["placement_units", "plan_auto", "plan_budget", "plan_layers"]

# Fraction of free accelerator memory ``accel:auto`` may fill with weights; the
# rest is left for activations, KV cache and kernel workspaces.
AUTO_HEADROOM = 0.9

DeviceLike = Union[str, torch.device]


def _block_classes(model: nn.Module) -> set:
    names = getattr(model, "_no_split_modules", None) or ()
    return {str(name) for name in names}


def _owns_tensors(module: nn.Module) -> bool:
    return next(iter(module.parameters(recurse=False)), None) is not None or next(
        iter(module.buffers(recurse=False)), None
    ) is not None


def _tensor_bytes(tensor: torch.Tensor, dtype=None) -> int:
    # One-byte float slots hold packed values and retain their storage width.
    if dtype is not None and tensor.is_floating_point() and tensor.element_size() > 1:
        return tensor.numel() * torch.empty((), dtype=dtype).element_size()
    return tensor.numel() * tensor.element_size()


def _subtree_bytes(module: nn.Module, dtype=None) -> int:
    total = 0
    seen = set()
    for tensor in list(module.parameters()) + list(module.buffers()):
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        total += _tensor_bytes(tensor, dtype)
    return total


def _unit_bytes(model: nn.Module, name: str, dtype=None) -> int:
    obj = model
    try:
        for part in name.split("."):
            obj = getattr(obj, part)
    except AttributeError:
        return 0
    if isinstance(obj, nn.Module):
        return _subtree_bytes(obj, dtype)
    if isinstance(obj, torch.Tensor):
        return _tensor_bytes(obj, dtype)
    return 0


def _largest_module_list(model: nn.Module) -> str:
    best, best_size = None, -1
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 1:
            size = _subtree_bytes(module)
            if size > best_size:
                best, best_size = name, size
    return best


def placement_units(model: nn.Module) -> List[Tuple[str, bool]]:
    """Ordered ``(module name, is_block)`` units that cover every tensor once.

    A *block* is a module whose class is in ``model._no_split_modules`` or,
    when the model declares none, a child of its largest ``ModuleList``.
    Every other unit is the smallest subtree that holds no block.
    """

    block_classes = _block_classes(model)
    stack = None if block_classes else _largest_module_list(model)
    units: List[Tuple[str, bool]] = []

    def is_block(name: str, module: nn.Module) -> bool:
        if module.__class__.__name__ in block_classes:
            return True
        return stack is not None and name.rsplit(".", 1)[0] == stack and name != stack

    def contains_block(name: str, module: nn.Module) -> bool:
        return any(
            is_block(f"{name}.{sub}" if name else sub, child)
            for sub, child in module.named_modules()
            if sub
        )

    def visit(name: str, module: nn.Module) -> None:
        if name and is_block(name, module):
            units.append((name, True))
            return
        if name and not contains_block(name, module):
            if _subtree_bytes(module) or _owns_tensors(module):
                units.append((name, False))
            return
        for tensor_name, _ in list(module.named_parameters(recurse=False)) + list(module.named_buffers(recurse=False)):
            units.append((f"{name}.{tensor_name}" if name else tensor_name, False))
        for child_name, child in module.named_children():
            visit(f"{name}.{child_name}" if name else child_name, child)

    visit("", model)
    return units


def _connected_groups(groups: Iterable[Sequence[str]]) -> Iterable[set[str]]:
    """Combine overlapping ties or placement units into disjoint groups."""

    by_member: Dict[str, set[str]] = {}
    for group in groups:
        connected = set(group)
        for name in group:
            connected.update(by_member.get(name, ()))
        for name in connected:
            by_member[name] = connected
    return {id(group): group for group in by_member.values()}.values()


def _budget_unit_groups(model, sizes, dtype, tied_groups):
    """Merge units linked by a tie, with each tied tensor counted once."""

    groups = _connected_groups([*find_tied_parameters(model), *tied_groups])
    group_for = {name: name for name in sizes}
    if not groups:
        return group_for

    params = dict(model.named_parameters(remove_duplicate=False))
    owners = {}
    for group in groups:
        for name in group:
            if name not in params:
                continue
            unit = name
            while unit not in sizes and "." in unit:
                unit = unit.rsplit(".", 1)[0]
            if unit in sizes:
                owners[name] = unit

    # Each unit already counts a parameter object only once. Deduct later
    # copies across units or on a still-untied checkpoint shell.
    for group in groups:
        counted = {(owners[name], id(params[name])): params[name] for name in group if name in owners}
        for (unit, _), param in list(counted.items())[1:]:
            sizes[unit] -= _tensor_bytes(param, dtype)

    components = _connected_groups([tuple(owners[name] for name in group if name in owners) for group in groups])
    positions = {name: index for index, name in enumerate(sizes)}
    for component in components:
        first = min(component, key=positions.__getitem__)
        for name in component:
            group_for[name] = first
    return group_for


def _co_locate_ties(
    model: nn.Module,
    rules: "OrderedDict[str, object]",
    tied_groups: Iterable[Sequence[str]] = (),
) -> None:
    """Give every tied group one target (``rules`` is mutated).

    ``tied_groups`` adds groups the model does not share yet: a meta shell is
    built untied and tied only after its checkpoint load, so a caller binding
    before that load passes the declared pairs here (#6513).
    """

    groups = _connected_groups([*find_tied_parameters(model), *tied_groups])
    if not groups:
        return
    order = {name: index for index, (name, _) in enumerate(model.named_parameters(remove_duplicate=False))}
    placement = Placement(rules)
    for group in groups:
        # Anchor on the first registered member that runs resident on an
        # accelerator (#4866: a tie follows its GPU member), else the first
        # registered one -- the input embedding of a tied LM head, so a tie
        # never drags the embedding to the last device.
        group = sorted(group, key=lambda name: order.get(name, len(order)))
        targets = [placement.resolve(name) for name in group]
        anchor = next(
            (target for target in targets if not target.offloaded and target.execution.type != "cpu"),
            targets[0],
        )
        for name in group:
            if placement.resolve(name) != anchor:
                module_name = name.rsplit(".", 1)[0] if "." in name else name
                rules[module_name] = anchor
                if name in rules:
                    rules[name] = anchor
        placement = Placement(rules)


def plan_layers(model: nn.Module, devices: Sequence[DeviceLike]) -> Placement:
    """Contiguous even split of decoder blocks over ``devices`` (see module docs)."""

    if not devices:
        raise PlacementError("plan_layers needs at least one device.")
    targets = [Target.parse(device) for device in devices]
    units = placement_units(model)
    blocks = [name for name, is_block in units if is_block]
    rules: "OrderedDict[str, object]" = OrderedDict({"": targets[0]})
    if len(targets) == 1 or not blocks:
        return Placement(rules)
    slots = len(targets)
    for position, name in enumerate(blocks):
        rules[name] = targets[position * slots // len(blocks)]
    first_block = next(i for i, (_, is_block) in enumerate(units) if is_block)
    last_block = max(i for i, (_, is_block) in enumerate(units) if is_block)
    for index, (name, is_block) in enumerate(units):
        if not is_block and index > last_block:
            rules[name] = targets[-1]
        elif not is_block and index < first_block:
            rules[name] = targets[0]
    _co_locate_ties(model, rules)
    return Placement(rules)


def plan_budget(
    model: nn.Module, budgets: Mapping[DeviceLike, Union[int, str]], *, dtype=None,
    tied_groups: Iterable[Sequence[str]] = (),
) -> Placement:
    """Pack units in module order into explicit per-device byte budgets (see module docs).

    ``dtype`` is the floating dtype the tensors will have after loading, so a
    meta-built shell is sized at the width it will actually occupy. Units
    linked by a tied parameter are reserved together using one copy of that
    parameter. A caller with an untied shell can supply its declared ties.
    """

    if not budgets:
        raise PlacementError("plan_budget needs at least one device budget.")
    devices: List[Union[torch.device, str]] = []
    limits: List[int] = []
    for key, budget in budgets.items():
        if key == DISK:
            device = DISK
        elif isinstance(key, torch.device):
            device = key
        elif isinstance(key, str):
            device = Target.parse(key).execution  # "accel:N", "cuda:N", "cpu", ...
        else:
            raise PlacementError(f"Budget keys are device strings ('accel:0', 'cpu', 'disk'), got {key!r}.")
        devices.append(device)
        limits.append(convert_file_size_to_int(budget))
    accelerators = [d for d in devices if d != DISK and d.type != "cpu"]
    execution = accelerators[0] if accelerators else torch.device("cpu")

    def target_for(device) -> Target:
        if device == DISK:
            return Target(DISK, execution)
        if device.type == "cpu":
            return Target(device, execution)
        return Target(device, device)

    units = placement_units(model)
    sizes: Dict[str, int] = {name: _unit_bytes(model, name, dtype) for name, _ in units}
    group_for = _budget_unit_groups(model, sizes, dtype, tied_groups)
    group_sizes: Dict[str, int] = {}
    for name, size in sizes.items():
        group = group_for[name]
        group_sizes[group] = group_sizes.get(group, 0) + size

    rules: "OrderedDict[str, object]" = OrderedDict({"": target_for(devices[0])})
    slot, used = 0, 0
    for name, size in group_sizes.items():
        while slot < len(devices) and used + size > limits[slot]:
            slot, used = slot + 1, 0
        if slot == len(devices):
            raise PlacementError(
                f"Model does not fit the budgets {dict(budgets)}: `{name}` ({size} bytes) has no device left."
            )
        rules[name] = target_for(devices[slot])
        used += size
    for name, first in group_for.items():
        rules[name] = rules[first]
    return Placement(rules)


def _gib(value: int) -> str:
    return f"{value / 2**30:.2f} GiB"


def plan_auto(
    model: nn.Module,
    key: str,
    owned=None,
    *,
    dtype=None,
    devices: Sequence[DeviceLike] = None,
    headroom: float = AUTO_HEADROOM,
) -> Dict[str, Target]:
    """Concrete rules for one ``accel:auto`` rule (see module docs).

    ``owned(name)`` tells whether the auto rule (and not a more specific
    explicit rule) decides ``name``; only those units are planned.
    """

    if devices is None:
        count = accelerator_count()
        if count == 0:
            # No visible accelerator: the auto policy runs on CPU (#6165). An
            # explicit ``accel:N`` still fails loudly; only the policy falls back.
            return {key: Target.parse("cpu")}
        devices = [accelerator_device(index) for index in range(count)]
    devices = [torch.device(device) for device in devices]
    prefix = f"{key}." if key else ""
    units = [
        name for name, _ in placement_units(model)
        if (not key or name == key or name.startswith(prefix)) and (owned is None or owned(name))
    ]
    sizes = [_unit_bytes(model, name, dtype) for name in units]
    capacity = [int(accelerator_free_memory(device) * headroom) for device in devices]
    total = sum(sizes)
    if total > sum(capacity):
        raise PlacementError(
            f"`accel:auto` for {key or '<root>'!r}: {_gib(total)} of weights exceed the usable free memory "
            f"{_gib(sum(capacity))} of {[str(d) for d in devices]}. Add 'cpu>accel:N' / 'disk>accel:N' rules."
        )

    # Balanced: contiguous runs proportional to capacity.
    bounds, running = [], 0
    for cap in capacity:
        running += cap
        bounds.append(total * running / sum(capacity))
    assignment, load, cumulative = [], [0] * len(devices), 0
    for size in sizes:
        midpoint = cumulative + size / 2
        slot = next((i for i, bound in enumerate(bounds) if midpoint <= bound), len(devices) - 1)
        assignment.append(slot)
        load[slot] += size
        cumulative += size

    if any(used > cap for used, cap in zip(load, capacity)):
        # Best fit: first-fit in device order, still contiguous.
        assignment, load, slot = [], [0] * len(devices), 0
        for name, size in zip(units, sizes):
            while slot < len(devices) and load[slot] + size > capacity[slot]:
                slot += 1
            if slot == len(devices):
                raise PlacementError(
                    f"`accel:auto` for {key or '<root>'!r}: `{name}` ({_gib(size)}) fits no remaining device."
                )
            assignment.append(slot)
            load[slot] += size

    rules: Dict[str, Target] = {key: Target.parse(devices[assignment[0]] if assignment else devices[0])}
    for name, slot in zip(units, assignment):
        rules[name] = Target.parse(devices[slot])
    return rules
