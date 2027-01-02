# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inspect the local decoder partition on a meta or resident model without mutating it."""

from dataclasses import dataclass

from gptqmodel_torch.stage_traits import ResidualLayout

from .topology import ParallelTopology


@dataclass(frozen=True, slots=True)
class ProjectionSlice:
    path: str
    axis: int
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class ResolvedParallelPlan:
    topology: ParallelTopology
    layer_range: range
    owns_embedding: bool
    owns_head: bool
    kv_heads: tuple[int, ...]
    projections: tuple[ProjectionSlice, ...]
    residual: ResidualLayout | None = None


def resolve_inference_plan(model, topology: ParallelTopology) -> ResolvedParallelPlan:
    """Resolve logical projection ranges before allocating or modifying weights."""
    from .pipeline import stage_layers
    from .tensor import _plan

    layout = getattr(model, "residual_layout", None)
    if layout is not None:
        from .residual import residual_plan

        return residual_plan(model, topology, layout)
    decoder = model.base_model
    local = stage_layers(len(decoder.layers), topology.pp_size, topology.pp_rank)
    projections = []
    if topology.tp_size > 1:
        shards, experts, heads = _plan(model, topology)
        paths = {module: path for path, module in model.named_modules()}
        local_owners = {module for i in local for module in decoder.layers[i].modules()}
        for shard in shards:
            if shard.owner not in local_owners:
                continue
            module = getattr(shard.owner, shard.field)
            extent = module.in_features if shard.axis == 1 else module.out_features
            width = extent // shard.size
            projections.append(ProjectionSlice(
                f"{paths[module]}.weight", shard.axis, width * shard.rank, width * (shard.rank + 1)
            ))
        for bank in experts:
            if bank not in local_owners:
                continue
            width = bank.down.shape[-1] // topology.tp_size
            offset = width * topology.tp_rank
            for name, axis, base in (("gate_up_proj", 1, 0), ("gate_up_proj", 1, bank.down.shape[-1]), ("down", 2, 0)):
                start = base + offset
                projections.append(ProjectionSlice(f"{paths[bank]}.{name}", axis, start, start + width))
        counts = tuple(heads[i] for i in local)
    else:
        counts = tuple(c.num_key_value_heads for i, c in enumerate(decoder.config.per_layer_config) if i in local)
    return ResolvedParallelPlan(topology, local, topology.pp_rank == 0,
                                topology.pp_rank == topology.pp_size - 1, counts, tuple(projections))
