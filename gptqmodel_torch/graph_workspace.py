# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dispatcher-local CUDA graph buffers. All consumers serialize on the dispatch stream."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GraphTraits:
    device_lengths: bool
    device_page_table: bool
    writes_kv: bool
    output_borrowed: bool
    fixed_kv: bool = False


@dataclass(frozen=True)
class BufferSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype

    def allocate(self, device):
        return torch.empty(self.shape, device=device, dtype=self.dtype)


class GraphBindings:
    """Lease weight storage and invalidate replays after model changes."""

    def __init__(self, model):
        self.modules = [(m, m._modules.copy()) for m in model.modules()]
        self.bindings = [(slots, name, tensor, tensor.data_ptr())
                         for m, _ in self.modules for slots in (m._buffers, m._parameters)
                         for name, tensor in slots.items() if tensor is not None]

    def check(self):
        for slots, name, tensor, pointer in self.bindings:
            if slots.get(name) is not tensor or tensor.data_ptr() != pointer:
                raise RuntimeError("Decode weight storage changed. Recreate the dispatcher.")
        for module, children in self.modules:
            if (module.training or module._forward_hooks or module._forward_pre_hooks
                    or module._modules != children):
                raise RuntimeError("Decode module tree changed. Recreate the dispatcher.")


class GraphWorkspace:
    """Allocate stable buffers before capture. Only ephemeral scratch shares a pool."""

    def __init__(self, device, traits, **specs):
        self.device = device
        self.traits = traits
        if traits.fixed_kv and traits.device_page_table:
            raise ValueError("Choose either fixed or paged KV storage")
        if traits.device_lengths and "inputs" not in specs:
            raise ValueError("Device lengths require a stable input buffer")
        if traits.device_page_table and "pages" not in specs:
            raise ValueError("Device paging requires a stable page table")
        if traits.writes_kv and not (traits.device_page_table or traits.fixed_kv):
            raise ValueError("Capture-safe KV writes require fixed or paged storage")
        self.buffers = {name: spec.allocate(device) for name, spec in specs.items()}
        self.pool = None
        self.stream = torch.cuda.Stream(device=device)
        self.captures = 0
        self.replays = 0

    def capture(self, launch):
        # Warm and capture on the same non-default stream. Captures sharing
        # a pool communicate only through external buffers, never pool tensors.
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cannot initialize a dispatcher graph during stream capture")
            current = torch.cuda.current_stream()
            side = self.stream
            side.wait_stream(current)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.stream(side):
                    launch()
                    graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")
                    try:
                        launch()
                    finally:
                        graph.capture_end()
            finally:
                current.wait_stream(side)
            self.pool = graph.pool()
            self.captures += 1
            return graph

    def replay(self, graph, result, *, destination=None):
        buffer = self.buffers[result]
        graph.replay()
        self.replays += 1
        if destination is not None:
            return destination.copy_(buffer)
        return buffer if self.traits.output_borrowed else buffer.clone()
