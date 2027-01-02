# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Optional local projection execution for serialized distributed inference."""

import torch
from torch import nn

from gptqmodel_torch.execution_traits import effective_compile_traits
from gptqmodel_torch.graph_workspace import BufferSpec, GraphBindings, GraphTraits, GraphWorkspace

from ..models.execution import OptimizationConfig


class _GateUp(nn.Module):
    """An explicitly declared projection pair. The down projection may contain a collective."""

    def __init__(self, gate, up, activation):
        super().__init__()
        self.gate = gate
        self.up = up
        self.activation = activation

    def forward(self, x):
        return self.activation(self.gate(x)) * self.up(x)


class _CapturedPair:
    """Keep one static allocation per phase. Other shapes execute eagerly."""

    def __init__(self, pair, x, workspaces, phase):
        self.bindings = GraphBindings(pair)
        self.bindings.check()
        self.stream = torch.cuda.current_stream(x.device)
        # Each stage runs its layers sequentially. Never share scratch between
        # streams or phases. The returned product is cloned before the next layer.
        inputs = BufferSpec(tuple(x.shape), x.dtype)
        result = BufferSpec((*x.shape[:-1], pair.gate.out_features), x.dtype)
        key = (self.stream, phase, inputs, result)
        if key not in workspaces:
            workspaces[key] = GraphWorkspace(
                x.device, GraphTraits(False, False, False, False), inputs=inputs, result=result,
            )
        self.workspace = workspaces[key]
        self.inputs = self.workspace.buffers["inputs"]
        self.inputs.copy_(x)
        result = self.workspace.buffers["result"]
        self.graph = self.workspace.capture(lambda: result.copy_(pair(self.inputs)))

    def run(self, pair, x):
        self.bindings.check()
        if (x.shape != self.inputs.shape or x.dtype != self.inputs.dtype
                or self.stream != torch.cuda.current_stream(x.device)):
            return pair(x)
        self.inputs.copy_(x)
        return self.workspace.replay(self.graph, "result")


class _PhaseForward:
    def __init__(self, mlp, policy, context, workspaces):
        self.workspaces = workspaces
        self.original = mlp.forward
        names = getattr(self.original, "gated_projection_tail", ())
        if len(names) != 4:
            raise ValueError("Distributed compilation requires a declared gated projection tail")
        gate, up, activation, self.down = (getattr(mlp, name) for name in names)
        if type(gate) is not nn.Linear or type(up) is not nn.Linear:
            raise ValueError("Distributed compilation currently requires dense gate and up projections")
        self.device = context.device
        self.pair = self.original.pair if policy.fusion else _GateUp(gate, up, activation)
        self.pair.training = mlp.training
        self.mlp = mlp
        self.names = names
        self.policy = policy
        self.routes = {}
        if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in self.pair.modules()):
            raise ValueError("Distributed compilation requires eval-mode projections without hooks")
        if any(p.device != self.device for p in self.pair.parameters()):
            raise ValueError("Distributed projections must be resident on the execution device")

    def __call__(self, x):
        decode = x.ndim == 3 and x.size(1) == 1
        enabled = self.policy.compile_decode if decode else self.policy.compile_prefill
        if not enabled or x.ndim != 3 or torch.is_grad_enabled() or self.mlp.training:
            return self.original(x)
        components = self.pair.gate, self.pair.up, self.pair.activation, self.down
        if any(getattr(self.mlp, name) is not value for name, value in zip(self.names, components, strict=True)):
            raise RuntimeError("Projection bindings changed. Rebuild the distributed stage.")
        if self.policy.fusion:
            self.original.bindings.check()
        phase = "decode" if decode else "prefill"
        route = self.routes.get(phase)
        if self.policy.backend == "cudagraphs":
            if (x.device != self.device or x.dtype != self.pair.gate.weight.dtype
                    or torch.is_autocast_enabled("cuda") or torch.cuda.is_current_stream_capturing()):
                return self.original(x)
            if route is None:
                route = self.routes[phase] = _CapturedPair(self.pair, x, self.workspaces, phase)
            product = route.run(self.pair, x)
        else:
            if route is None:
                route = self.routes[phase] = torch.compile(
                    self.pair, backend=self.policy.backend, fullgraph=self.policy.fullgraph, dynamic=not decode,
                )
            product = route(x)
        return self.down(product)


def configure_stage(stage, optimization: OptimizationConfig | None, context):
    """Install phase routes atomically after partitioning. Only single-token inputs use decode.

    The cudagraphs backend owns two static shapes per layer at most. Eager
    compilation traces through Dynamo without generating external kernels.
    Both routes leave KV writes, reductions and transport outside the region.
    """
    if optimization is None:
        return
    if not isinstance(optimization, OptimizationConfig):
        raise TypeError("Expected OptimizationConfig")
    from .fusion import fuse_stage

    if optimization.trace_fusion or optimization.stream_workspace_bytes is not None:
        raise ValueError("Distributed stages do not support tracing or stream workspace overrides")
    if not (optimization.compile_prefill or optimization.compile_decode):
        if optimization.fusion:
            fuse_stage(stage)
        return
    if optimization.backend not in ("eager", "cudagraphs") or optimization.mode is not None:
        raise ValueError("Distributed compilation requires backend='eager' or 'cudagraphs' and no mode override")
    if optimization.backend == "cudagraphs" and context.device.type != "cuda":
        raise ValueError("CUDA graphs require a CUDA stage")
    traits = effective_compile_traits(stage.model)
    if ((optimization.compile_decode and not traits.decode) or (optimization.compile_prefill and not traits.prefill)
            or (optimization.fullgraph and not traits.fullgraph)):
        raise ValueError("Model execution traits prohibit the requested compilation policy")
    if optimization.fusion:
        fuse_stage(stage)
    routes = []
    workspaces = {}
    for index in stage.layer_range:
        mlp = stage.decoder.layers[index].mlp
        routes.append((mlp, _PhaseForward(mlp, optimization, context, workspaces)))
    for mlp, route in routes:
        mlp.forward = route
