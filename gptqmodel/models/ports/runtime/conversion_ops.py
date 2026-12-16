# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned tensor operations used by checkpoint weight converters.

The framework loader calls each operation through duck typing: it invokes
``convert(...)``, checks ``supports_many_to_many`` for fan-in/fan-out
converters and reads ``reverse_op`` when saving. Keeping the operations here
lets ports describe released checkpoint layouts without importing the
framework conversion engine for these primitives.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


class ConversionOps(ABC):
    """Base class for a single checkpoint weight conversion operation."""

    supports_many_to_many = False

    def __repr__(self) -> str:
        if hasattr(self, "dim"):
            return f"{self.__class__.__name__}(dim={self.dim})"
        return f"{self.__class__.__name__}"

    @abstractmethod
    def convert(
        self,
        input_dict: dict[str, Any],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @property
    def reverse_op(self) -> ConversionOps:
        raise NotImplementedError


class Chunk(ConversionOps):
    """Split one tensor along ``dim`` into equally sized target shards."""

    def __init__(self, dim: int = 0, num_shards_attribute: str | None = None):
        self.dim = dim
        self.num_shards_attribute = num_shards_attribute

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        if len(input_dict) > 1:
            raise ValueError("Undefined Operation encountered")
        tensors = next(iter(input_dict.values()))
        tensor = tensors[0] if isinstance(tensors, list) else tensors
        targets = self.get_target_patterns(target_patterns, **kwargs)
        chunks = tuple(chunk.contiguous() for chunk in torch.chunk(tensor, len(targets), dim=self.dim))
        return dict(zip(targets, chunks))

    def get_target_patterns(self, target_patterns: list[str], **kwargs) -> list[str]:
        if self.num_shards_attribute is None:
            return target_patterns
        if len(target_patterns) > 1:
            raise ValueError("Undefined Operation encountered")
        subconfig = kwargs["config"].get_text_config()
        num_shards = getattr(subconfig, self.num_shards_attribute)
        return [target_patterns[0].replace("*", str(index)) for index in range(num_shards)]

    @property
    def reverse_op(self) -> ConversionOps:
        return Concatenate(self.dim, self.num_shards_attribute)


class Concatenate(ConversionOps):
    """Join source tensors along ``dim`` into one target tensor."""

    def __init__(self, dim: int = 0, num_shards_attribute: str | None = None):
        self.dim = dim
        self.num_shards_attribute = num_shards_attribute

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        target_pattern = self.get_target_pattern(target_patterns)
        all_tensors = []
        for source_pattern in source_patterns:
            if source_pattern not in input_dict:
                continue
            tensors = input_dict.pop(source_pattern)
            if isinstance(tensors, list):
                all_tensors.extend(tensors)
            else:
                all_tensors.append(tensors)
        return {target_pattern: torch.cat(all_tensors, dim=self.dim)}

    def get_target_pattern(self, target_patterns: list[str]) -> str:
        if len(target_patterns) > 1:
            raise ValueError("Undefined Operation encountered!")
        return target_patterns[0]

    @property
    def reverse_op(self) -> ConversionOps:
        return Chunk(self.dim, self.num_shards_attribute)


class Interleave(ConversionOps):
    """Deinterleave a tensor along ``dim``, or interleave when ``inverse``."""

    def __init__(self, dim: int = 0, inverse: bool = False):
        self.dim = dim
        self.inverse = inverse

    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        tensor = next(iter(input_dict.values()))
        tensor = tensor[0] if isinstance(tensor, list) else tensor

        shape = list(tensor.shape)
        if self.inverse:
            shape[self.dim : self.dim + 1] = [2, shape[self.dim] // 2]
        else:
            shape[self.dim : self.dim + 1] = [shape[self.dim] // 2, 2]

        tensor = tensor.reshape(shape).transpose(self.dim, self.dim + 1).reshape(tensor.shape).contiguous()
        return {target_patterns[0]: tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        return Interleave(self.dim, inverse=not self.inverse)


class MergeModulelist(ConversionOps):
    """Stack per-module source tensors into one tensor along ``dim``."""

    def __init__(self, dim: int = 0):
        self.dim = dim

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        input_size = len(input_dict)
        merged: dict[str, torch.Tensor] = {}
        for source_pattern in list(input_dict.keys()):
            tensors = input_dict.pop(source_pattern)
            target_pattern = self.get_target_pattern(input_size, source_pattern, target_patterns)
            if isinstance(tensors, torch.Tensor):
                merged[target_pattern] = tensors
            else:
                merged[target_pattern] = torch.stack(tensors, dim=self.dim)
        return merged

    def get_target_pattern(self, input_size: int, source_pattern: str, target_patterns: list[str]) -> str:
        if input_size == 1:
            if len(target_patterns) == 1:
                return target_patterns[0]
            raise ValueError("Undefined Operation encountered!")
        return source_pattern

    @property
    def reverse_op(self) -> ConversionOps:
        return SplitModulelist(self.dim)


class SplitModulelist(ConversionOps):
    """Split a merged module-list tensor back into per-module slices."""

    def __init__(self, dim: int = 0):
        self.dim = dim

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        all_tensors = {}
        for source_pattern, tensors in input_dict.items():
            tensor = tensors[0] if isinstance(tensors, list) else tensors
            sizes = tensor.size(self.dim)
            targets = self.get_target_patterns(input_dict, source_pattern, target_patterns, sizes)
            chunks = torch.chunk(tensor, sizes, dim=self.dim)
            all_tensors.update({target: chunk.squeeze(self.dim) for target, chunk in zip(targets, chunks)})
        return all_tensors

    def get_target_patterns(
        self, input_dict: dict, source_pattern: str, target_patterns: list[str], sizes: int
    ) -> list[str]:
        if len(input_dict) == 1:
            if len(target_patterns) == 1:
                return [target_patterns[0].replace("*", f"{index}") for index in range(sizes)]
            raise ValueError("Undefined Operation encountered!")
        return [source_pattern.replace("*", f"{index}") for index in range(sizes)]

    @property
    def reverse_op(self) -> ConversionOps:
        return MergeModulelist(self.dim)


class Split(ConversionOps):
    """Split one tensor into targets sized like the target parameters."""

    def __init__(self, dim: int = 0):
        self.dim = dim

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        source_patterns: list[str],
        target_patterns: list[str],
        full_layer_name: str,
        model,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        if len(input_dict) > 1:
            raise ValueError("Undefined Operation encountered")
        tensors = next(iter(input_dict.values()))
        tensor = tensors[0] if isinstance(tensors, list) else tensors
        sizes = [
            model.get_parameter(full_layer_name.replace(target_patterns[0], target)).shape[self.dim]
            for target in target_patterns
        ]
        chunks = torch.split(tensor, sizes, dim=self.dim)
        return {target: chunk.contiguous() for target, chunk in zip(target_patterns, chunks)}

    @property
    def reverse_op(self) -> ConversionOps:
        return Concatenate(self.dim)


class Transpose(ConversionOps):
    """Transpose two dimensions, optionally checking the target parameter shape."""

    def __init__(self, dim0: int = 0, dim1: int = 1, check_dims: bool = False):
        self.dim0 = dim0
        self.dim1 = dim1
        self.check_dims = check_dims

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, torch.Tensor],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        target_pattern = self.get_target_pattern(input_dict, source_patterns, target_patterns)
        tensors = next(iter(input_dict.values()))
        tensor = tensors[0] if isinstance(tensors, list) else tensors
        if not self.check_dims:
            return {target_pattern: torch.transpose(tensor, dim0=self.dim0, dim1=self.dim1).contiguous()}
        expected_shape = kwargs["model"].get_parameter(kwargs["full_layer_name"]).shape
        if tensor.shape == expected_shape:
            return {target_pattern: tensor}
        return {target_pattern: torch.transpose(tensor, dim0=self.dim0, dim1=self.dim1).contiguous()}

    def get_target_pattern(
        self,
        input_dict,
        source_patterns: list[str] | None = None,
        target_patterns: list[str] | None = None,
    ) -> str:
        if len(input_dict) != 1:
            raise ValueError("Undefined Operation encountered!")
        if len(target_patterns) > 1:
            if len(source_patterns) == 1:
                return source_patterns[0]
            raise ValueError("Undefined Operation encountered!")
        return target_patterns[0]

    @property
    def reverse_op(self) -> ConversionOps:
        return Transpose(dim0=self.dim1, dim1=self.dim0, check_dims=self.check_dims)


