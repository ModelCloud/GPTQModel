# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Named LoRA bindings for synchronous eager requests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy

import torch

from .adapter import Lora


_selected = ContextVar("gptqmodel_lora", default={})


class ScopedAdapter:
    """Non-data descriptor shadowed by the ordinary instance field until registration."""

    def __get__(self, module, owner=None):
        if module is None:
            return self
        binding = vars(module).get("_adapter_binding")
        if binding is None:
            raise AttributeError("adapter")
        return _selected.get().get(binding, {}).get(module)


class AdapterManager:
    """Register after placement and before serving. Scope selection to the executing context.

    Registration is setup-only. Do not compile, move or replace projections once
    registered. A worker executing in another thread needs its own use() scope.
    """

    def __init__(self, model: torch.nn.Module):
        self._model = model
        self._binding = object()
        self._entries = {}

    def load(self, name: str, path: str, *, targets: Sequence[str], dtype: torch.dtype):
        """Bind a PEFT checkpoint to explicit runtime module paths using LoRA's alias resolver."""
        if isinstance(targets, str) or len(set(targets)) != len(targets):
            raise TypeError("targets must be a sequence of unique module paths")
        self.register(name, {target: Lora(rank=None, path=path) for target in targets}, dtype=dtype)

    def register(self, name: str, projections: Mapping[str, Lora], *, dtype: torch.dtype):
        """Prepare private projections in the model's activation dtype before publishing any."""
        from ..nn_modules.qlinear import BaseQuantLinear

        if not isinstance(name, str) or not name.strip() or name in self._entries:
            raise ValueError("Choose a unique nonempty adapter name")
        if not projections or not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError("Provide LoRA projections and a floating activation dtype")
        entries = {}
        for path, source in projections.items():
            module = self._model.get_submodule(path)
            if not isinstance(module, BaseQuantLinear) or Lora not in (module.SUPPORTS_ADAPTERS or ()):
                raise TypeError(f"{path} does not support quantized LoRA")
            if type(source) is not Lora or module in entries:
                raise ValueError(f"Expected a single LoRA for {path}")
            state = vars(module)
            if state.get("_adapter_binding", self._binding) is not self._binding or state.get("adapter") is not None:
                raise ValueError(f"{path} already has another adapter binding")
            if getattr(module, "_forward_dtype_lock", None) not in (None, dtype):
                raise ValueError(f"{path} has already locked a different activation dtype")
            device = module.runtime_device()
            if device is None or device.type == "meta":
                raise ValueError(f"Materialize {path} before registering adapters")
            adapter = copy(source)
            if adapter.lora_A is None and adapter.lora_B is None and adapter.path:
                adapter.post_init(weight_key=path, device=device, dtype=dtype)
            if not isinstance(adapter.rank, int) or adapter.rank <= 0:
                raise ValueError(f"{path} requires a positive LoRA rank")
            for field, shape in (
                ("lora_A", (module.in_features, adapter.rank)),
                ("lora_B", (adapter.rank, module.out_features)),
            ):
                tensor = getattr(adapter, field)
                if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or tensor.shape != shape:
                    raise ValueError(f"{path}.{field} must be a floating tensor of shape {shape}")
                setattr(adapter, field, tensor.detach().to(device=device, copy=True))
            adapter.align_forward_dtype(dtype)
            entries[module] = adapter

        for module in entries:
            module._adapter_binding = self._binding
            vars(module).pop("adapter", None)
        self._entries[name] = entries

    def unload(self, name: str):
        """Drop the registration. Active contexts retain their own snapshot."""
        del self._entries[name]

    @contextmanager
    def use(self, name: str | None):
        """Select one named adapter or disable it for a nested scope."""
        entries = {} if name is None else self._entries[name]
        token = _selected.set({**_selected.get(), self._binding: entries})
        try:
            yield
        finally:
            _selected.reset(token)

    @torch.no_grad()
    def project_segments(self, path: str, x: torch.Tensor, segments: Sequence[tuple[str | None, int]]):
        """Run one eager Torch projection on contiguous request rows with a shared base GEMM."""
        from ..nn_modules.qlinear.torch import TorchLinear

        module = self._model.get_submodule(path)
        if type(module) is not TorchLinear or module.training or vars(module).get("_adapter_binding") is not self._binding:
            raise ValueError("Segmented inference requires a registered TorchLinear in eval mode")
        if x.ndim != 2 or x.shape[1] != module.in_features:
            raise ValueError("Expected flattened [rows, in_features] activations")
        runs = []
        count = 0
        for name, length in segments:
            if type(length) is not int or length <= 0:
                raise ValueError("Each segment requires a positive integer row count")
            adapter = None if name is None else self._entries[name].get(module)
            if runs and runs[-1][0] is adapter:
                runs[-1] = (adapter, runs[-1][1] + length)
            else:
                runs.append((adapter, length))
            count += length
        if count != x.shape[0]:
            raise ValueError("Segment lengths must match the activation row count")
        selected = _SegmentedLora(runs) if len(runs) > 1 else (runs[0][0] if runs else None)
        token = _selected.set({**_selected.get(), self._binding: {module: selected}})
        try:
            return module(x)
        finally:
            _selected.reset(token)


class _SegmentedLora:
    """One base projection, then one low-rank update per contiguous adapter run."""

    def __init__(self, runs):
        self.runs = runs

    def apply(self, x, out):
        results = []
        start = 0
        for adapter, length in self.runs:
            base = out.narrow(0, start, length)
            if adapter is not None:
                base = adapter.apply(x=x.narrow(0, start, length), out=base)
            results.append(base.to(x.dtype))
            start += length
        return torch.cat(results, dim=0)
