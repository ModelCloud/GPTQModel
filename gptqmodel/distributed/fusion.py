# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bind one resident dense gate/up projection after stage and tensor partitioning."""

from collections import Counter

import torch
from torch import nn

from gptqmodel_torch.graph_workspace import GraphBindings


def _pack(gate, up, field):
    left, right = getattr(gate, field), getattr(up, field)
    if left is None:
        return None
    merged = nn.Parameter(torch.cat((left, right)), requires_grad=False)
    # Keep canonical checkpoint paths and make in-place updates visible to both
    # eager and captured projection calls. The two slices own no extra storage.
    for module, part in zip((gate, up), merged.chunk(2), strict=True):
        setattr(module, field, nn.Parameter(part, requires_grad=False))
    return merged


class _FusedPair(nn.Module):
    def __init__(self, gate, up, activation):
        super().__init__()
        self.gate, self.up, self.activation = gate, up, activation
        self.projection = nn.Linear(gate.in_features, 2 * gate.out_features, bias=gate.bias is not None,
                                    device="meta", dtype=gate.weight.dtype)
        self.projection.weight = _pack(gate, up, "weight")
        self.projection.bias = _pack(gate, up, "bias")
        self.eval()

    def forward(self, x):
        gate, up = self.projection(x).chunk(2, dim=-1)
        return self.activation(gate) * up


class _FusedForward:
    def __init__(self, mlp, names):
        self.mlp = mlp
        self.gated_projection_tail = names
        gate, up, activation, self.down = (getattr(mlp, name) for name in names)
        self.pair = _FusedPair(gate, up, activation)
        self.bindings = GraphBindings(self.pair)

    def __call__(self, x):
        if self.mlp.training or torch.is_grad_enabled():
            raise RuntimeError("Distributed fusion requires inference mode")
        modules = self.pair.gate, self.pair.up, self.pair.activation, self.down
        for name, module in zip(self.gated_projection_tail, modules, strict=True):
            if getattr(self.mlp, name) is not module:
                raise RuntimeError("Fused projection replaced. Rebuild the distributed stage.")
        self.bindings.check()
        # Preserve tensor-parallel all-reduce and bias hooks on the down projection.
        return self.down(self.pair(x))


@torch.no_grad()
def fuse_stage(stage):
    """Validate all local pairs before packing them one layer at a time."""
    uses = Counter(p.untyped_storage().data_ptr() for _, p in stage.model.named_parameters(remove_duplicate=False))
    plans = []
    for index in stage.layer_range:
        mlp = stage.decoder.layers[index].mlp
        names = getattr(mlp.forward, "gated_projection_tail", ())
        if len(names) != 4 or isinstance(mlp.forward, _FusedForward):
            raise ValueError("Fusion requires an unfused declared gated projection tail")
        gate, up, activation, _ = (getattr(mlp, name) for name in names)
        if type(gate) is not nn.Linear or type(up) is not nn.Linear:
            raise ValueError("Fusion requires dense gate and up projections")
        if mlp.training or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in (gate, up)):
            raise ValueError("Fusion requires eval-mode gate and up projections without hooks")
        if isinstance(activation, nn.Module) and any(
            m.training or m._forward_hooks or m._forward_pre_hooks for m in activation.modules()
        ):
            raise ValueError("Fusion requires an eval-mode activation without hooks")
        if gate.weight.shape != up.weight.shape or (gate.bias is None) != (up.bias is None):
            raise ValueError("Fusion requires matching gate and up shapes and biases")
        for module in (gate, up):
            for param in module.parameters():
                if (param.is_meta or param.device != gate.weight.device or param.dtype != gate.weight.dtype
                        or uses[param.untyped_storage().data_ptr()] != 1):
                    raise ValueError("Fusion requires resident, untied projections of the same dtype and device")
        plans.append((mlp, names))
    for mlp, names in plans:
        mlp.forward = _FusedForward(mlp, names)
