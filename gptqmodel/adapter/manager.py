# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Named LoRA bindings for eager and paged text requests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy

import torch

from .adapter import Lora


_selected = ContextVar("gptqmodel_lora", default={})


class _AdapterSnapshot:
    """One immutable registration. Prefix indexes keep only the lightweight key."""

    def __init__(self, binding, entries):
        self.binding = binding
        self.entries = entries
        self.cache_key = object() if entries else None
        devices = {adapter.lora_A.device for adapter in entries.values() if adapter.lora_A.is_cuda}
        self.ready = {device: torch.cuda.current_stream(device).record_event() for device in devices}

    def prepare_stream(self):
        """Order registration before decode and protect pending kernels after unload."""
        for device, event in self.ready.items():
            stream = torch.cuda.current_stream(device)
            stream.wait_event(event)
            for adapter in self.entries.values():
                if adapter.lora_A.device == device:
                    adapter.lora_A.record_stream(stream)
                    adapter.lora_B.record_stream(stream)

    @contextmanager
    def use(self):
        token = _selected.set({**_selected.get(), self.binding: self.entries})
        try:
            yield
        finally:
            _selected.reset(token)


class _WeightedLora:
    """Add every low-rank contribution to a single wide base, then narrow once."""

    def __init__(self, terms):
        self.terms = terms

    def apply(self, x, out):
        result_dtype = torch.promote_types(out.dtype, x.dtype)
        result = out.to(torch.promote_types(result_dtype, torch.float32))
        for adapter, coefficient in self.terms:
            result = adapter.apply(x=x, out=result, coefficient=coefficient)
        return result.to(result_dtype)


class _MixtureSnapshot(_AdapterSnapshot):
    """Borrow projections from registrations without storing them in the prefix index."""

    def __init__(self, binding, components):
        self.binding = binding
        self.components = components
        self.cache_key = tuple((entry.cache_key, weight) for entry, weight in components)
        self.ready = any(entry.ready for entry, _ in components)
        terms = {}
        for entry, weight in components:
            for module, adapter in entry.entries.items():
                terms.setdefault(module, []).append((adapter, weight))
        self.entries = {module: _WeightedLora(group) for module, group in terms.items()}

    def prepare_stream(self):
        for entry, _ in self.components:
            entry.prepare_stream()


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
        self._base = _AdapterSnapshot(self._binding, {})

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
            if not isinstance(module, BaseQuantLinear) or Lora not in (module.CONSTRAINTS.adapters or ()):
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

        snapshot = _AdapterSnapshot(self._binding, entries)
        for module in entries:
            module._adapter_binding = self._binding
            vars(module).pop("adapter", None)
        self._entries[name] = snapshot

    def unload(self, name: str):
        """Drop the registration. Active contexts retain their own snapshot."""
        del self._entries[name]

    def snapshot(self, name):
        """Capture once at submission, before queueing or crossing a worker boundary."""
        if isinstance(name, _AdapterSnapshot):
            if name.binding is not self._binding:
                raise ValueError("Adapter belongs to another model")
            return name
        if name is None:
            return self._base
        if isinstance(name, Mapping):
            if not name or not all(isinstance(key, str) for key in name):
                raise ValueError("Expected a nonempty mapping of registered names to weights")
            # Resolve in a fixed order so equivalent requests can safely share
            # pages and cohorts, even across unload and same-name replacement.
            registrations = self._entries.copy()
            components = []
            for key, weight in sorted(name.items()):
                entry = registrations[key]
                if type(weight) not in (int, float) or not (
                    weight == 0 or 2.0**-149 <= abs(weight) <= torch.finfo(torch.float32).max
                ):
                    raise ValueError("Adapter weights must be finite numbers within the FP32 range")
                if weight:
                    components.append((entry, float(weight)))
            if not components:
                return self._base
            if len(components) == 1 and components[0][1] == 1:
                return components[0][0]
            return _MixtureSnapshot(self._binding, tuple(components))
        if not isinstance(name, str):
            raise TypeError("Expected a registered adapter name or weight mapping")
        return self._entries[name]

    def use(self, name: str | Mapping[str, float] | None):
        """Select a registration, a weighted sum, or the unadapted base."""
        return self.snapshot(name).use()

    def row_preserving_targets(self, forward):
        """Audit the native one-token projections once while building the scheduler."""
        from ..models.dispatch import DispatchModel

        model = self._model
        if type(forward) is not DispatchModel or forward.model is not model or model.training:
            return frozenset()
        # Keep the check exact. In particular, the corresponding MoE and
        # multimodal variants can route, duplicate or reorder projection rows.
        if forward.family == "llama":
            from ..models.ports.native.llama import modeling_llama as llama

            head, decoder, layer = llama.LlamaForCausalLM, llama.LlamaModel, llama.LlamaDecoderLayer
            attn, mlp = llama.LlamaAttn, llama.LlamaMLP
        elif forward.family == "gemma":
            from ..models.ports.native.gemma import modeling_gemma as gemma

            head, decoder, layer = gemma.GemmaForCausalLM, gemma.GemmaModel, gemma.GemmaDecoderLayer
            attn, mlp = gemma.GemmaAttn, gemma.GemmaMLP
        elif forward.family == "mistral":
            from ..models.ports.native.mistral import modeling_mistral as mistral

            head, decoder, layer = mistral.MistralForCausalLM, mistral.MistralModel, mistral.MistralDecoderLayer
            attn, mlp = mistral.MistralAttn, mistral.MistralMLP
        elif forward.family == "qwen2":
            from ..models.ports.native.qwen2 import modeling_qwen2 as qwen2

            head, decoder, layer = qwen2.Qwen2ForCausalLM, qwen2.Qwen2Model, qwen2.Qwen2DecoderLayer
            attn, mlp = qwen2.Qwen2Attn, qwen2.Qwen2MLP
        elif forward.family == "qwen3":
            from ..models.ports.native.qwen3 import modeling_qwen3 as qwen3

            head, decoder, layer = qwen3.Qwen3ForCausalLM, qwen3.Qwen3Model, qwen3.Qwen3DecoderLayer
            attn, mlp = qwen3.Qwen3Attn, qwen3.Qwen3MLP
        else:
            return frozenset()
        from ..nn_modules.qlinear.torch import TorchLinear
        from ..nn_modules.qlinear.torch_awq import AwqTorchLinear

        if type(model) is not head or type(model.model) is not decoder:
            return frozenset()
        if "forward" in vars(model) or "forward" in vars(model.model):
            return frozenset()
        allowed = set()
        for block in model.model.layers:
            if type(block) is not layer or "forward" in vars(block):
                return frozenset()
            for owner, kind, names in (
                (block.self_attn, attn, ("q", "k", "v", "out")),
                (block.mlp, mlp, ("gate", "up", "down")),
            ):
                if type(owner) is not kind or "forward" in vars(owner):
                    continue
                for name in names:
                    target = getattr(owner, name, None)
                    if type(target) in (TorchLinear, AwqTorchLinear) and not target.training and "forward" not in vars(target):
                        allowed.add(target)
        # Shared projections may have an additional caller that reorders the rows.
        seen = set()
        for _, module in model.named_modules(remove_duplicate=False):
            if module in seen:
                allowed.discard(module)
            seen.add(module)
        return frozenset(allowed)

    @contextmanager
    def _use_rows(self, selections):
        """Apply per-request deltas to a batch with exactly one row per request."""
        targets = {}
        for row, selection in enumerate(selections):
            for module, adapter in selection.entries.items():
                if module not in targets:
                    targets[module] = [None] * len(selections)
                targets[module][row] = adapter
        entries = {}
        for module, adapters in targets.items():
            runs = []
            for adapter in adapters:
                if runs and runs[-1][0] is adapter:
                    runs[-1] = (adapter, runs[-1][1] + 1)
                else:
                    runs.append((adapter, 1))
            entries[module] = _SegmentedLora(runs)
        token = _selected.set({**_selected.get(), self._binding: entries})
        try:
            yield
        finally:
            _selected.reset(token)

    def project_segments(self, path: str, x: torch.Tensor, segments: Sequence[tuple[str | Mapping[str, float] | None, int]]):
        """Run one eager Torch projection on contiguous request rows with a shared base GEMM."""
        from ..nn_modules.qlinear.torch import TorchLinear
        from ..nn_modules.qlinear.torch_awq import AwqTorchLinear

        module = self._model.get_submodule(path)
        if (type(module) not in (TorchLinear, AwqTorchLinear) or module.training
                or vars(module).get("_adapter_binding") is not self._binding):
            raise ValueError("Segmented inference requires a registered TorchLinear or AwqTorchLinear in eval mode")
        if x.ndim != 2 or x.shape[1] != module.in_features:
            raise ValueError("Expected flattened [rows, in_features] activations")
        runs = []
        count = 0
        for name, length in segments:
            if type(length) is not int or length <= 0:
                raise ValueError("Each segment requires a positive integer row count")
            adapter = self.snapshot(name).entries.get(module)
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
        rows = sum(length for _, length in self.runs)
        if x.ndim != 2 or x.shape[0] != rows or out.shape[0] != rows or out.numel() != rows * out.shape[-1]:
            raise ValueError("Expected one contiguous projection row per adapter segment row")
        results = []
        start = 0
        for adapter, length in self.runs:
            base = out.narrow(0, start, length)
            if adapter is not None:
                base = adapter.apply(x=x.narrow(0, start, length), out=base)
            results.append(base.to(x.dtype))
            start += length
        return torch.cat(results, dim=0)
