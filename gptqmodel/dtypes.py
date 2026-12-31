# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dtype requests and their per-model resolution for native dense weights."""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from types import MappingProxyType
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


_DENSE = (torch.float16, torch.bfloat16, torch.float32)


def _parameter_ties(model):
    """Map each alias to one representative across declared and object-identity ties."""
    parents = {}

    def root(key):
        while key in parents:
            parent = parents[key]
            parents[key] = parents.get(parent, parent)
            key = parents[key]
        return key

    def link(left, right):
        left, right = root(left), root(right)
        if left != right:
            parents[left] = right

    for dst, src in (getattr(model, "all_tied_weights_keys", None) or {}).items():
        link(dst, src)
    # Unrelated meta parameters have no storage, so compare object identity.
    owners = {}
    for key, parameter in model.named_parameters(remove_duplicate=False):
        owner = owners.setdefault(id(parameter), key)
        if key != owner:
            link(key, owner)
    return {key: root(key) for key in parents}


def _shared_dtype(names, values, default=None):
    distinct = {value for value in values if value is not None}
    if len(distinct) > 1:
        raise ValueError(f"Conflicting storage dtypes for shared module paths {names}")
    return next(iter(distinct), default)


def _checkpoint_dtype(value):
    if hasattr(value, "get_dtype"):
        return {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}.get(value.get_dtype())
    return getattr(value, "dtype", None)


class _DtypeMap(Mapping[str, torch.dtype]):
    """Read-only dtype snapshot supporting copies and serialization."""

    __slots__ = ("_data",)

    def __init__(self, entries):
        self._data = MappingProxyType(dict(entries))

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __hash__(self):
        return hash(frozenset(self.items()))

    def __reduce__(self):
        return type(self), (dict(self),)

    def __repr__(self):
        return repr(dict(self))


class _DtypeRules(_DtypeMap):
    """Rule order matters because the first match wins."""

    __slots__ = ()

    def __eq__(self, other):
        if isinstance(other, _DtypeRules):
            return tuple(self.items()) == tuple(other.items())
        if isinstance(other, _DtypeMap):
            return False
        return super().__eq__(other)

    def __hash__(self):
        return hash(tuple(self.items()))


@dataclass(frozen=True, kw_only=True)
class DtypeConfig:
    """Select compute and dense storage independently. Dynamic globs match module paths."""

    compute: torch.dtype | None = None
    weights: torch.dtype | None = None
    dynamic: Mapping[str, torch.dtype] | None = None

    @classmethod
    def from_compute(cls, value: str | torch.dtype | None):
        """Parse a command-line precision, including automatic selection."""
        from .utils.loading import normalize_dtype

        dtype = normalize_dtype(value)
        return cls(compute=None if dtype == "auto" else dtype)

    def __post_init__(self):
        if self.dynamic is not None and not isinstance(self.dynamic, Mapping):
            raise TypeError("DtypeConfig.dynamic must map module paths to torch dtypes")
        if self.dynamic is not None:
            object.__setattr__(self, "dynamic", _DtypeRules(self.dynamic))
        for key, value in (self.dynamic or {}).items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("DtypeConfig.dynamic needs nonempty module paths")
            self._validate(key, value)
        for key in ("weights", "compute"):
            if (value := getattr(self, key)) is not None:
                self._validate(key, value)

    @staticmethod
    def _validate(key, value):
        if not isinstance(value, torch.dtype) or value not in _DENSE:
            raise TypeError(f"DtypeConfig.{key} requires torch.float16, torch.bfloat16 or torch.float32")


class _ComputeLinear(nn.Linear):
    """Keep the parameter in storage precision and cast only for this operation."""

    def forward(self, input):
        bias = self.bias.to(input.dtype) if self.bias is not None else None
        return F.linear(input, self.weight.to(input.dtype), bias)


class _ComputeLayerNorm(nn.LayerNorm):
    """Cast low-precision affine parameters for the current input only."""

    def forward(self, input):
        bias = self.bias.to(input.dtype) if self.bias is not None else None
        return F.layer_norm(input, self.normalized_shape, self.weight.to(input.dtype), bias, self.eps)


def _cast_output(module, args, output):
    return output.to(module._output_dtype)


@dataclass(frozen=True)
class DtypePlan:
    """Resolved compute dtype and storage exceptions keyed by canonical parameter name."""

    compute: torch.dtype
    parameters: Mapping[str, torch.dtype]
    buffers: Mapping[str, torch.dtype] | None = None

    def __post_init__(self):
        object.__setattr__(self, "parameters", _DtypeMap(self.parameters))
        if self.buffers is not None:
            object.__setattr__(self, "buffers", _DtypeMap(self.buffers))

    def for_tensor(self, name: str) -> torch.dtype:
        """Return the storage dtype of a parameter or buffer, defaulting to compute."""
        return self.parameters.get(name, (self.buffers or {}).get(name, self.compute))

    def for_module(self, name: str) -> torch.dtype:
        return self.for_tensor(f"{name}.weight")

    @classmethod
    def from_model(cls, model, compute):
        """Describe existing storage without touching tensors owned by a specialized loader."""
        return cls(
            compute,
            {name: tensor.dtype for name, tensor in model.named_parameters(remove_duplicate=False) if tensor.dtype != compute},
            {name: tensor.dtype for name, tensor in model.named_buffers(remove_duplicate=False) if tensor.dtype != compute},
        )

    @classmethod
    def resolve(cls, model, config, compute, state_dict=None):
        from .utils.loading import _checkpoint_exact_dtype_parameter_names, _compile_keep_in_fp32_matcher

        protected = _checkpoint_exact_dtype_parameter_names(model)
        keep = _compile_keep_in_fp32_matcher(model)
        rules = config.dynamic or {}
        unused = set(rules)
        targets = {}
        ties = _parameter_ties(model)
        stored = {}
        if state_dict is not None:
            for dst, src in ties.items():
                if dst in state_dict:
                    stored.setdefault(src, dst)

        def checkpoint_dtype(key):
            if key not in state_dict:
                source = ties.get(key, key)
                key = source if source in state_dict else stored.get(source, key)
            return _checkpoint_dtype(state_dict.get(key))

        paths = {}
        for name, module in model.named_modules(remove_duplicate=False):
            paths.setdefault(id(module), (module, []))[1].append(name)
        for module, names in paths.values():
            linear = type(module) is nn.Linear
            embedding = type(module) is nn.Embedding
            norm = isinstance(module, nn.LayerNorm) or type(module).__name__.endswith("RMSNorm")
            if not (linear or embedding or norm):
                continue
            keys = [f"{path}.weight" for path in names]
            weight = getattr(module, "weight", None)
            if weight is None or weight.dtype not in _DENSE or any(
                key in protected or (keep and keep(key)) for key in keys
            ):
                continue
            # A model may have deliberately constructed this slot in a wider dtype.
            if weight.dtype != compute:
                continue
            requests = []
            for path in names:
                matches = [pattern for pattern in rules if fnmatchcase(path, pattern)]
                unused.difference_update(matches)
                if matches:
                    requests.append(rules[matches[0]])
            # A global weight conversion never narrows normalization parameters.
            target = _shared_dtype(names, requests, None if norm else config.weights)
            infer = target is None and state_dict is not None
            if infer:
                target = _shared_dtype(names, map(checkpoint_dtype, keys))
            custom_layer_norm = isinstance(module, nn.LayerNorm) and type(module) is not nn.LayerNorm
            if custom_layer_norm and target not in (None, compute, torch.float32):
                raise ValueError(f"{names[0]} requires the compute dtype or FP32 for layer normalization")
            if target in _DENSE and target != compute:
                targets.update(dict.fromkeys(keys, target))
            bias_keys = [f"{path}.bias" for path in names]
            bias = getattr(module, "bias", None)
            if bias is None or bias.dtype != compute or any(
                key in protected or (keep and keep(key)) for key in bias_keys
            ):
                continue
            bias_target = target
            if infer and type(module) in (nn.Linear, nn.LayerNorm):
                bias_target = _shared_dtype(names, map(checkpoint_dtype, bias_keys), target)
            if bias_target in _DENSE and bias_target != compute:
                targets.update(dict.fromkeys(bias_keys, bias_target))
        if unused:
            raise ValueError(f"DtypeConfig.dynamic matched no eligible dense module: {sorted(unused)}")
        for dst, src in ties.items():
            if targets.get(dst, compute) != targets.get(src, compute):
                raise ValueError(f"Conflicting storage dtypes for tied parameters {dst} and {src}")
        return cls(compute, targets)

    def install(self, model):
        """Adapt ordinary projections and normalization layers before placement installs offload hooks."""
        paths = {}
        for name, dtype in self.parameters.items():
            path, _, slot = name.rpartition(".")
            if path not in paths:
                paths[path] = model.get_submodule(path)
            module = paths[path]
            actual = getattr(module, slot).dtype
            if actual != dtype:
                raise ValueError(f"{name} was loaded as {actual}, expected {dtype}")
        unique_modules = {id(module): module for module in paths.values()}
        for module in unique_modules.values():
            # These subclasses only override forward. Keep the original object
            # so shared references and registered hook handles remain valid.
            if type(module) is nn.Linear:
                module.__class__ = _ComputeLinear
            elif type(module) is nn.LayerNorm and (
                module.weight.dtype != torch.float32
                or (module.bias is not None and module.bias.dtype != module.weight.dtype)
            ):
                module.__class__ = _ComputeLayerNorm
            else:
                module._output_dtype = self.compute
                module.register_forward_hook(_cast_output)
        model._planned_storage_dtypes = self.parameters
        model.dtypes = self.from_model(model, self.compute)
