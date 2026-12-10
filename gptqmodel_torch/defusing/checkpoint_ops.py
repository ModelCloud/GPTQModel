# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Adapted from Defuser 0.0.35 for GPT-QModel.

"""Tensor conversions for fused checkpoint projections and their inverses."""

import torch


def _owned_contiguous_clone(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clone(memory_format=torch.contiguous_format)


def _first_tensor(input_dict):
    tensors = next(iter(input_dict.values()))
    return tensors[0] if isinstance(tensors, list) else tensors


def _expert_target(pattern: str, expert_idx: int) -> str:
    if "*" in pattern:
        return pattern.replace("*", str(expert_idx))
    return pattern.replace(".0.", f".{expert_idx}.", 1)


class OwnedChunk:
    """Split a fused tensor into independently owned, contiguous weights."""

    supports_many_to_many = False

    def __init__(self, dim: int = 0, num_shards_attribute: str | None = None):
        self.dim = dim
        self.num_shards_attribute = num_shards_attribute

    def get_target_patterns(self, target_patterns, **kwargs):
        if self.num_shards_attribute is None:
            return target_patterns
        if len(target_patterns) != 1:
            raise ValueError("Config-driven chunking expects a single target pattern")
        config = kwargs["config"].get_text_config()
        count = getattr(config, self.num_shards_attribute)
        return [target_patterns[0].replace("*", str(index)) for index in range(count)]

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if len(input_dict) != 1:
            raise ValueError("OwnedChunk expects one source tensor")
        targets = self.get_target_patterns(target_patterns, **kwargs)
        chunks = _first_tensor(input_dict).chunk(len(targets), dim=self.dim)
        return {name: _owned_contiguous_clone(chunk) for name, chunk in zip(targets, chunks)}

    @property
    def reverse_op(self):
        return _ConcatenateChunks(self.dim, self.num_shards_attribute)


class _ConcatenateChunks:
    supports_many_to_many = False

    def __init__(self, dim, num_shards_attribute):
        self.dim = dim
        self.num_shards_attribute = num_shards_attribute

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if len(target_patterns) != 1:
            raise ValueError("Concatenation expects a single target pattern")
        tensors = []
        for name in source_patterns:
            if name not in input_dict:
                continue
            value = input_dict.pop(name)
            tensors.extend(value if isinstance(value, list) else [value])
        return {target_patterns[0]: torch.cat(tensors, dim=self.dim)}

    @property
    def reverse_op(self):
        return OwnedChunk(self.dim, self.num_shards_attribute)


class SplitFusedExpertGateUpProj:
    """Split fused Mixtral gate/up weights into per-expert projections."""

    supports_many_to_many = False

    def __init__(self, expert_dim: int = 0, proj_dim: int = 0):
        self.expert_dim = expert_dim
        self.proj_dim = proj_dim

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if len(target_patterns) != 2:
            raise ValueError("SplitFusedExpertGateUpProj expects exactly two target patterns.")

        gate_pattern, up_pattern = target_patterns
        tensor = _first_tensor(input_dict)
        result = {}
        for expert_idx, expert in enumerate(tensor.unbind(self.expert_dim)):
            gate, up = expert.chunk(2, dim=self.proj_dim)
            result[_expert_target(gate_pattern, expert_idx)] = _owned_contiguous_clone(gate)
            result[_expert_target(up_pattern, expert_idx)] = _owned_contiguous_clone(up)
        return result

    @property
    def reverse_op(self):
        return MergeSplitExpertGateUpProj(self.expert_dim, self.proj_dim)


class MergeSplitExpertGateUpProj:
    """Merge per-expert gate/up weights into their checkpoint tensor."""

    supports_many_to_many = False

    def __init__(self, expert_dim: int = 0, proj_dim: int = 0):
        self.expert_dim = expert_dim
        self.proj_dim = proj_dim

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if len(source_patterns) != 2:
            raise ValueError("MergeSplitExpertGateUpProj expects exactly two source patterns.")
        if len(target_patterns) != 1:
            raise ValueError("MergeSplitExpertGateUpProj expects a single target pattern.")

        gate_weights, up_weights = (input_dict[name] for name in source_patterns)
        if len(gate_weights) != len(up_weights):
            raise ValueError(
                "Mismatched per-expert gate/up weights while merging Mixtral gate_up_proj: "
                f"{len(gate_weights)} gate vs {len(up_weights)} up."
            )

        merged = [torch.cat((gate, up), dim=self.proj_dim) for gate, up in zip(gate_weights, up_weights)]
        return {target_patterns[0]: torch.stack(merged, dim=self.expert_dim)}

    @property
    def reverse_op(self):
        return SplitFusedExpertGateUpProj(self.expert_dim, self.proj_dim)


class SplitFusedExpertDownProj:
    """Split fused Mixtral down weights into per-expert projections."""

    supports_many_to_many = False

    def __init__(self, expert_dim: int = 0):
        self.expert_dim = expert_dim

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if len(target_patterns) != 1:
            raise ValueError("SplitFusedExpertDownProj expects a single target pattern.")

        experts = _first_tensor(input_dict).unbind(self.expert_dim)
        return {
            _expert_target(target_patterns[0], index): _owned_contiguous_clone(expert)
            for index, expert in enumerate(experts)
        }

    @property
    def reverse_op(self):
        return _StackExpertWeights(self.expert_dim)


class _StackExpertWeights:
    supports_many_to_many = False

    def __init__(self, expert_dim: int):
        self.expert_dim = expert_dim

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        input_count = len(input_dict)
        if input_count == 1 and len(target_patterns) != 1:
            raise ValueError("Merging a single expert stack expects one target pattern")
        result = {}
        for name in tuple(input_dict):
            tensors = input_dict.pop(name)
            target = target_patterns[0] if input_count == 1 else name
            result[target] = tensors if isinstance(tensors, torch.Tensor) else torch.stack(tensors, dim=self.expert_dim)
        return result

    @property
    def reverse_op(self):
        return SplitFusedExpertDownProj(self.expert_dim)
