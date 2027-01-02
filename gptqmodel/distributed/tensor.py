# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inference tensor partitioning for split GQA and gated decoder projections.

Each rank receives identical hidden states. Queries and intermediate channels
are local until their row-parallel projection. Experts share routing decisions
and reduce once after combining routed contributions. Endpoints stay replicated.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn


@dataclass(frozen=True)
class _Shard:
    owner: nn.Module
    field: str
    axis: int
    rank: int
    size: int

    def options(self):
        return {"axis": self.axis, "rank": self.rank, "size": self.size}


# Required role declarations on the native decoder. Endpoint and norm rules
# remain replicated because the public forward returns complete logits.
_GQA = {"q": "colwise", "k": "colwise", "v": "colwise", "out": "rowwise"}
_GATED = {"gate": "colwise", "up": "colwise", "down": "rowwise"}


def _require_rules(plan, index, owner, roles):
    for role, style in roles.items():
        key = f"layers.{index}.{owner}.{role}"
        if plan.get(key, plan.get(f"layers.*.{owner}.{role}")) != style:
            raise ValueError(f"Tensor parallelism requires {style} for {key}")


def _layout(model, rank, size):
    decoder = getattr(model, "model", model)
    shards, routed, heads = [], [], {}
    if not hasattr(decoder, "layers"):
        raise ValueError("Tensor parallelism requires an ordered decoder")
    plan = getattr(decoder, "parallel_plan", None)
    if plan is None:
        raise ValueError("Tensor parallelism requires a decoder parallel plan")
    for index, layer in enumerate(decoder.layers):
        if isinstance(layer, nn.Identity):
            continue
        _require_rules(plan.tp, index, "self_attn", _GQA)
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if not all(hasattr(attn, name) for name in ("q", "k", "v", "out", "head_dim", "kv_groups")):
            raise ValueError(f"Layer {index} requires separate Q/K/V and output projections")
        q, rem = divmod(attn.q.out_features, attn.head_dim)
        kv, tail = divmod(attn.k.out_features, attn.head_dim)
        if (rem or tail or not kv or q != kv * attn.kv_groups or q % size
                or attn.k.out_features != attn.v.out_features or attn.out.in_features != attn.q.out_features):
            raise ValueError(f"Layer {index} cannot assign whole query groups to {size} ranks")
        # If ranks outnumber KV heads, contiguous ranks share one KV head.
        splits = min(kv, size)
        if kv % splits or size % splits:
            raise ValueError(f"Layer {index} cannot distribute {kv} KV heads over {size} ranks")
        heads[index] = kv // splits
        shards.extend((_Shard(attn, "q", 0, rank, size), _Shard(attn, "out", 1, rank, size)))
        if splits > 1:
            shards.extend(_Shard(attn, key, 0, rank * splits // size, splits) for key in ("k", "v"))
        experts = getattr(mlp, "experts", None)
        if experts is not None:
            _require_rules(plan.ep, index, "mlp.experts", {"gate_up_proj": "grouped_gemm", "down": "grouped_gemm"})
            gate = getattr(experts, "gate_up_proj", None)
            down = getattr(experts, "down", None)
            if (not isinstance(gate, nn.Parameter) or not isinstance(down, nn.Parameter)
                    or down.ndim != 3 or gate.shape != (down.size(0), 2 * down.size(2), down.size(1))
                    or down.size(2) % size or not getattr(experts, "supports_device_routing", False)):
                raise ValueError(f"Layer {index} requires divisible fused gated experts")
            routed.append(experts)
        else:
            _require_rules(plan.tp, index, "mlp", _GATED)
            if (not all(hasattr(mlp, key) for key in ("gate", "up", "down"))
                    or mlp.gate.out_features != mlp.up.out_features
                    or mlp.gate.out_features != mlp.down.in_features or mlp.down.in_features % size):
                raise ValueError(f"Layer {index} requires a divisible gated MLP")
            shards.extend(_Shard(mlp, key, axis, rank, size) for key, axis in (("gate", 0), ("up", 0), ("down", 1)))
    return shards, routed, heads


def _plan(model, context):
    if getattr(model, "_tensor_partitioned", False):
        raise ValueError("Model already partitioned")
    topo = context.topology
    plan = _layout(model, topo.tp_rank, topo.tp_size)
    for shard in plan[0]:
        module = getattr(shard.owner, shard.field)
        if type(module) is not nn.Linear:
            from .packed import validate_projection

            validate_projection(module, **shard.options())
    return plan


def validate_tensor(model, context):
    """Check all participating layers before any parameter is replaced."""
    if context.topology.tp_size > 1:
        _plan(model, context)


def _reduce(group):
    def after_forward(module, args, output):
        dist.all_reduce(output, group=group)
        bias = getattr(module, "reduction_bias", None)
        return output if bias is None else output + bias

    return after_forward


def _dense(module, shard):
    width = module.weight.size(shard.axis) // shard.size
    # Clone even a contiguous view so the full parameter storage can be freed.
    module.weight = nn.Parameter(module.weight.narrow(shard.axis, width * shard.rank, width).clone(), requires_grad=False)
    if shard.axis == 0:
        module.out_features = width
        if module.bias is not None:
            module.bias = nn.Parameter(module.bias.narrow(0, width * shard.rank, width).clone(), requires_grad=False)
    else:
        module.in_features = width
    return module


@torch.no_grad()
def apply_tensor(model, context):
    """Partition loaded, stage-local inference weights in place."""
    topo = context.topology
    if topo.tp_size == 1:
        return model
    shards, routed, heads = _plan(model, context)
    reduce_output = _reduce(context.tp_group)
    for shard in shards:
        module = getattr(shard.owner, shard.field)
        if type(module) is nn.Linear:
            module = _dense(module, shard)
        else:
            from .packed import shard_projection

            module = shard_projection(module, **shard.options())
            setattr(shard.owner, shard.field, module)
        if shard.axis == 1:
            if getattr(module, "bias", None) is not None:
                module.reduction_bias = module.bias
                module.bias = None
            module.register_forward_hook(reduce_output)
    for experts in routed:
        gate, up = experts.gate_up_proj.chunk(2, dim=1)
        width = experts.down.size(2) // topo.tp_size
        start = topo.tp_rank * width
        packed = torch.cat([part.narrow(1, start, width) for part in (gate, up)], dim=1)
        experts.gate_up_proj = nn.Parameter(packed, requires_grad=False)
        experts.down = nn.Parameter(experts.down.narrow(2, start, width).clone(), requires_grad=False)
        experts.intermediate_dim = width
        experts.register_forward_hook(reduce_output)
        del gate, up
    decoder = getattr(model, "model", model)
    for index, count in heads.items():
        attn = decoder.layers[index].self_attn
        attn.kv_groups = attn.q.out_features // attn.head_dim // count
    model.local_kv_heads = heads
    model._tensor_partitioned = True
    return model
