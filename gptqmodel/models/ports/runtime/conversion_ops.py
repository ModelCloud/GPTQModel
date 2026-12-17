# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned tensor operations used by checkpoint weight converters.

The framework loader calls each operation through duck typing: it invokes
``convert(...)``, checks ``supports_many_to_many`` for fan-in/fan-out
converters and reads ``reverse_op`` when saving. Keeping the operations here
lets ports describe released checkpoint layouts without importing the
framework conversion engine for these primitives.

The complex-RoPE, ERNIE expert-fusion, and Inkling2 operations are adapted
from ``transformers.core_model_loading`` (Apache-2.0, Copyright 2025 The
HuggingFace Inc. team).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from itertools import chain
from typing import Any

import torch

from gptqmodel_torch.attention_keys import SPLIT_PROJECTION_ALIASES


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




class PermuteForRope(ConversionOps):
    """Permute complex-RoPE weights into the split sin/cos layout."""

    def __init__(
        self, subconfig_key: str | None = None, permute_layer_names: list[str] | None = None, inverse: bool = False
    ):
        self.subconfig_key = subconfig_key
        self.inverse = inverse
        self.permute_layer_names = permute_layer_names

    def _permute_for_rope(self, tensor: torch.Tensor, config) -> torch.Tensor:
        dim0 = tensor.shape[0]
        if self.subconfig_key is not None:
            config = getattr(config, self.subconfig_key, config)
        n_heads = getattr(config, "num_attention_heads", 1)
        half_head = dim0 // n_heads // 2

        head_shape = (2, half_head) if self.inverse else (half_head, 2)
        if tensor.ndim == 2:
            tensor = tensor.view(n_heads, *head_shape, tensor.shape[1])
            tensor = tensor.transpose(1, 2).reshape(dim0, tensor.shape[-1])
        elif tensor.ndim == 1:
            tensor = tensor.view(n_heads, *head_shape)
            tensor = tensor.transpose(1, 2).reshape(dim0)
        return tensor

    @torch.no_grad
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor] | torch.Tensor],
        source_patterns: list[str],
        target_patterns: list[str],
        config,
        **kwargs,
    ) -> dict[str, list[torch.Tensor]]:
        output: dict[str, torch.Tensor] = {}
        for source_pattern, tensors in input_dict.items():
            target_pattern = self.get_target_pattern(source_pattern, source_patterns, target_patterns)
            if self._permutes(source_pattern):
                if isinstance(tensors, list) and len(tensors) > 1:
                    raise ValueError("PermuteForRope expects a single tensor per key.")
                tensors = tensors[0] if not isinstance(tensors, torch.Tensor) else tensors
                output_tensor = self._permute_for_rope(tensors, config)
            else:
                output_tensor = tensors

            output[target_pattern] = output_tensor
        return output

    def _permutes(self, source_pattern: str) -> bool:
        """Whether ``source_pattern`` names a layer to permute.

        Target patterns may be canonicalized from the released ``q_proj`` /
        ``k_proj`` spellings to ``q`` / ``k`` before conversion, so match both.
        """
        if self.permute_layer_names is None:
            return True
        parts = source_pattern.split(".")
        for name in self.permute_layer_names:
            canonical = SPLIT_PROJECTION_ALIASES.get(name, name)
            if name in source_pattern or canonical in parts:
                return True
        return False

    def get_target_pattern(self, source_pattern: str, source_patterns: list[str], target_patterns: list[str]) -> str:
        if (len(target_patterns) > 1 and len(source_patterns) == 1) or (
            len(target_patterns) == 1 and len(source_patterns) > 1
        ):
            return source_pattern
        elif len(target_patterns) == 1 and len(source_patterns) == 1:
            return target_patterns[0]
        else:
            raise ValueError("Undefined Operation encountered!")

    @property
    def reverse_op(self) -> ConversionOps:
        return PermuteForRope(
            subconfig_key=self.subconfig_key, permute_layer_names=self.permute_layer_names, inverse=not self.inverse
        )


class ErnieFuseAndSplitTextVisionExperts(ConversionOps):
    """Split a module list over target keys and fuse the original module lists."""

    supports_many_to_many = True

    def __init__(self, stack_dim: int = 0, concat_dim: int = 1):
        self.stack_dim = stack_dim
        self.concat_dim = concat_dim

    def split_list_into_chunks(self, tensor_list: list[torch.Tensor], chunks: int = 2):
        split_size = math.ceil(len(tensor_list) / chunks)
        return [tensor_list[i * split_size : (i + 1) * split_size] for i in range(chunks)]

    @torch.no_grad()
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        config,
        **kwargs,
    ) -> dict[str, list[torch.Tensor]]:
        valid_keys = input_dict.keys()
        split_and_fused = defaultdict(list)
        for key in source_patterns:
            if key not in valid_keys:
                raise ValueError(
                    f"Expected pattern {key} in collected tensors but only found tensors for: {valid_keys}"
                )

            tensors = input_dict.get(key, [])
            split_tensor_lists = self.split_list_into_chunks(tensors, chunks=len(target_patterns))
            stacked_tensors = (torch.stack(tensor_group, dim=self.stack_dim) for tensor_group in split_tensor_lists)
            for idx, tensor_group in enumerate(stacked_tensors):
                split_and_fused[target_patterns[idx]].append(tensor_group)

        for k, v in split_and_fused.items():
            split_and_fused[k] = torch.cat(v, dim=self.concat_dim)

        return split_and_fused

    @property
    def reverse_op(self) -> ConversionOps:
        return ErnieSplitAndDecoupleTextVisionExperts(stack_dim=self.stack_dim, concat_dim=self.concat_dim)


class ErnieSplitAndDecoupleTextVisionExperts(ConversionOps):
    """Split fused text/vision expert banks back into decoupled module lists."""

    supports_many_to_many = True

    def __init__(self, stack_dim: int = 0, concat_dim: int = 1):
        self.stack_dim = stack_dim
        self.concat_dim = concat_dim

    @torch.no_grad()
    def convert(
        self,
        input_dict: dict[str, list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        config,
        **kwargs,
    ) -> dict[str, list[torch.Tensor]]:
        fused_modules = len(target_patterns)
        valid_keys = input_dict.keys()
        split_tensors = []
        for key in source_patterns:
            if key not in valid_keys:
                raise ValueError(
                    f"Expected pattern {key} in collected tensors but only found tensors for: {valid_keys}"
                )

            split_tensors.append(input_dict[key][0].chunk(fused_modules, dim=self.concat_dim))

        decoupled = {}
        for idx, key in enumerate(target_patterns):
            tensor_groups = [
                list(torch.unbind(tensor_group[idx], dim=self.stack_dim)) for tensor_group in split_tensors
            ]
            tensor_list = list(chain.from_iterable(tensor_groups))
            targets = [key.replace("*", f"{i}") for i in range(len(tensor_list))]
            decoupled |= dict(zip(targets, tensor_list))

        return decoupled

    @property
    def reverse_op(self) -> ConversionOps:
        return ErnieFuseAndSplitTextVisionExperts(stack_dim=self.stack_dim, concat_dim=self.concat_dim)


class Inkling2LoopDequantizeExperts(ConversionOps):
    """Dequantize NVFP4 and MXFP8 Inkling2Loop expert weights to the model dtype."""

    E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    EXPERTS_PER_CHUNK = 8

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, model=None, full_layer_name=None, **kwargs):
        tensors = {key: value[0] if isinstance(value, list) else value for key, value in input_dict.items()}
        if len(tensors) == 1:
            return {target_patterns[0]: next(iter(tensors.values()))}
        weight, scale, amax, denominator = (tensors.get(pattern) for pattern in source_patterns)

        try:
            dtype = model.get_parameter(full_layer_name).dtype
        except (AttributeError, TypeError):
            dtype = torch.bfloat16
        num_experts, rows = weight.shape[:2]
        columns = weight.shape[2] * 2 if amax is not None else weight.shape[2]
        output = torch.empty(num_experts, rows, columns, dtype=dtype, device=weight.device)
        if amax is not None:
            e2m1_values = torch.tensor(self.E2M1_VALUES, device=weight.device)
            byte = torch.arange(256, device=weight.device)
            byte_to_values = torch.stack((e2m1_values[byte & 0xF], e2m1_values[byte >> 4]), dim=-1)
            expert_factor = amax.float() / denominator.float()
        for start in range(0, num_experts, self.EXPERTS_PER_CHUNK):
            experts = slice(start, start + self.EXPERTS_PER_CHUNK)
            block_scale = scale[experts].float()
            if amax is None:
                values = weight[experts].float().view(*block_scale.shape, 32)
                values = values * torch.exp2(block_scale - 127)[..., None]
            else:
                codes = weight[experts].to(torch.uint8).long()
                values = byte_to_values[codes].view(*block_scale.shape, 16) * block_scale[..., None]
                values = values * expert_factor[experts, None, None, None]
            output[experts] = values.reshape(-1, rows, columns).to(dtype)
        return {target_patterns[0]: output}

    @property
    def reverse_op(self) -> ConversionOps:
        return self


class Inkling2LoopMergeMessageQueries(ConversionOps):
    """Merge or split Inkling2Loop query and key/value message query tensors."""

    def __init__(self, inverse: bool = False):
        self.inverse = inverse

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        if self.inverse:
            tensor = next(iter(input_dict.values()))
            tensor = tensor[0] if isinstance(tensor, list) else tensor
            queries = tensor[:, [0, 3]].flatten(0, 1)
            kv_queries = tensor[:, 1:3].flatten(0, 1)
            return {target_patterns[0]: queries.contiguous(), target_patterns[1]: kv_queries.contiguous()}

        queries, kv_queries = (input_dict[pattern] for pattern in source_patterns)
        queries = queries[0] if isinstance(queries, list) else queries
        kv_queries = kv_queries[0] if isinstance(kv_queries, list) else kv_queries
        queries = queries.unflatten(0, (-1, 2))
        kv_queries = kv_queries.unflatten(0, (-1, 2))
        return {target_patterns[0]: torch.cat([queries[:, :1], kv_queries, queries[:, 1:]], dim=1)}

    @property
    def reverse_op(self) -> ConversionOps:
        return Inkling2LoopMergeMessageQueries(inverse=not self.inverse)


class Inkling2UnpadVocab(ConversionOps):
    """Drop or restore padded rows of the Inkling2 unembedding."""

    def __init__(self, inverse: bool = False):
        self.inverse = inverse

    @torch.no_grad
    def convert(
        self, input_dict, source_patterns, target_patterns, config=None, model=None, full_layer_name=None, **kwargs
    ):
        tensor = next(iter(input_dict.values()))
        tensor = tensor[0] if isinstance(tensor, list) else tensor
        text_config = config.get_text_config()
        if self.inverse:
            padding = tensor.new_zeros(text_config.vocab_size - tensor.shape[0], *tensor.shape[1:])
            tensor = torch.cat([tensor, padding], dim=0)
        else:
            dtype = model.get_parameter(full_layer_name).dtype
            tensor = tensor[: text_config.unpadded_vocab_size].to(dtype).contiguous()
        return {target_patterns[0]: tensor}

    @property
    def reverse_op(self) -> ConversionOps:
        return Inkling2UnpadVocab(inverse=not self.inverse)
