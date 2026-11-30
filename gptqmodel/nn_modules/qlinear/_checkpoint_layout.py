# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kernel-owned tensor layout rules for packed checkpoint resume (#6200).

A packed kernel decides which tensor keys, dimensions and storage widths it can
legally restore. The checkpoint stores a descriptor of the tensors that were
actually packed; the adapter checks that descriptor against these rules before
it installs a module or writes an offload index. Keeping the rules next to the
packer avoids a second, drifting copy of the geometry in the looper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch


_PACK_DTYPE_BITS = {
    torch.int8: 8,
    torch.int16: 16,
    torch.int32: 32,
    torch.int64: 64,
}


@dataclass(frozen=True)
class DimensionRule:
    """One accepted dimension range, inclusive on both ends."""

    minimum: int
    maximum: int

    def __post_init__(self) -> None:
        if type(self.minimum) is not int or type(self.maximum) is not int:
            raise ValueError("tensor dimensions must be integers")
        if self.minimum < 0 or self.maximum < self.minimum:
            raise ValueError("invalid tensor dimension range")

    @classmethod
    def exact(cls, value: int) -> "DimensionRule":
        return cls(minimum=value, maximum=value)

    @classmethod
    def bounded(cls, minimum: int, maximum: int) -> "DimensionRule":
        return cls(minimum=minimum, maximum=maximum)

    def accepts(self, value: int) -> bool:
        return type(value) is int and self.minimum <= value <= self.maximum


@dataclass(frozen=True)
class TensorRule:
    """The legal shape and storage dtypes of one persistent tensor."""

    shape: tuple[DimensionRule, ...]
    dtypes: frozenset[torch.dtype]

    def __post_init__(self) -> None:
        if not isinstance(self.shape, tuple) or not all(
            isinstance(rule, DimensionRule) for rule in self.shape
        ):
            raise ValueError("tensor shape rules must be DimensionRule values")
        if not self.dtypes or not all(
            isinstance(dtype, torch.dtype) for dtype in self.dtypes
        ):
            raise ValueError("tensor dtype rules must be torch dtypes")

    @classmethod
    def fixed(
        cls, shape: Iterable[int], dtypes: Iterable[torch.dtype]
    ) -> "TensorRule":
        return cls(
            shape=tuple(DimensionRule.exact(int(dimension)) for dimension in shape),
            dtypes=frozenset(dtypes),
        )

    @classmethod
    def bounded(
        cls,
        shape: Iterable[int | tuple[int, int]],
        dtypes: Iterable[torch.dtype],
    ) -> "TensorRule":
        dimensions = []
        for dimension in shape:
            if isinstance(dimension, tuple):
                minimum, maximum = dimension
                dimensions.append(DimensionRule.bounded(int(minimum), int(maximum)))
            else:
                dimensions.append(DimensionRule.exact(int(dimension)))
        return cls(shape=tuple(dimensions), dtypes=frozenset(dtypes))

    def accepts(self, shape: tuple[int, ...], dtype: torch.dtype) -> bool:
        return (
            len(shape) == len(self.shape)
            and all(rule.accepts(dimension) for rule, dimension in zip(self.shape, shape))
            and dtype in self.dtypes
        )


def torch_dtype(value, default=None) -> torch.dtype:
    """Return a torch dtype from a checkpoint field or module attribute."""

    if value is None:
        return default
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        dtype = getattr(torch, value.removeprefix("torch."), None)
        if isinstance(dtype, torch.dtype):
            return dtype
    raise ValueError(f"invalid checkpoint tensor dtype: {value!r}")


def _effective_group_size(in_features: int, group_size) -> int:
    # The constructors normalize per-channel (-1) groups to one group spanning
    # the whole input. `packed_module_config` records the normalized value, but
    # older generations may carry the raw sentinel.
    if group_size is None or int(group_size) <= 0:
        return in_features
    return int(group_size)


def _pack_dtype(module_config) -> torch.dtype:
    return torch_dtype(module_config.get("pack_dtype"), torch.int32)


def _pack_bits(module_config) -> int:
    dtype = _pack_dtype(module_config)
    try:
        return _PACK_DTYPE_BITS[dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported packed checkpoint word dtype: {dtype}") from exc


def gptq_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the standard GPTQ packed module."""

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    pack_dtype = _pack_dtype(module_config)
    pack_bits = _pack_bits(module_config)
    groups = _effective_group_size(in_features, module_config.get("group_size"))
    words = math.ceil(out_features * bits / pack_bits)
    rules = {
        "qzeros_format": TensorRule.fixed((), (torch.int64,)),
        "qweight": TensorRule.fixed(
            (math.ceil(in_features * bits / pack_bits), out_features), (pack_dtype,)
        ),
        "qzeros": TensorRule.fixed(
            (math.ceil(in_features / groups), words), (pack_dtype,)
        ),
        "scales": TensorRule.fixed((math.ceil(in_features / groups), out_features), (torch.float16,)),
        "g_idx": TensorRule.fixed((in_features,), (torch.int32,)),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed(
            (out_features,), (torch.float16, torch.bfloat16, torch.float32)
        )
    return rules


def awq_gemm_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the standard AWQ GEMM-style packed module."""

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    pack_dtype = _pack_dtype(module_config)
    pack_bits = _pack_bits(module_config)
    groups = _effective_group_size(in_features, module_config.get("group_size"))
    words = math.ceil(out_features * bits / pack_bits)
    rules = {
        "qzeros_format": TensorRule.fixed((), (torch.int64,)),
        "qweight": TensorRule.fixed((in_features, words), (pack_dtype,)),
        "qzeros": TensorRule.fixed((math.ceil(in_features / groups), words), (pack_dtype,)),
        "scales": TensorRule.fixed(
            (math.ceil(in_features / groups), out_features),
            (torch.float16, torch.bfloat16, torch.float32),
        ),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed(
            (out_features,), (torch.float16, torch.bfloat16, torch.float32)
        )
    return rules


def nf12_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the NF12 packed module."""

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    # One escape row is one 8-slot group. `pack()` emits at most one row per
    # group, so the count is data-dependent but the bound is geometry.
    max_escape_rows = out_features * in_features // 8
    rules = {
        "nf12_packed": TensorRule.fixed(
            (out_features, in_features * 3 // 2), (torch.uint8,)
        ),
        "nf12_escapes": TensorRule.bounded(
            ((0, max_escape_rows), 8), (torch.int16,)
        ),
        "nf12_exp_base": TensorRule.fixed((1,), (torch.uint8,)),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed(
            (out_features,), (torch.float16, torch.bfloat16, torch.float32)
        )
    return rules


def macaq_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the MACaQ MXFP4 packed module."""

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    options = dict(module_config.get("options") or {})
    block_size = int(options.get("block_size", 32))
    had_block = int(options.get("had_block", 32))
    rotation = str(options.get("rotation", "hadamard")).lower()
    pre_mode = str(options.get("pre_mode", "balance")).lower()
    compute_dtype = torch_dtype(module_config.get("compute_dtype"), torch.bfloat16)
    rules = {
        "W_packed": TensorRule.fixed(
            # The packed pair storage is geometry, not a dtype variant.
            (out_features, in_features // 2),
            (torch.uint8,),
        ),
        "W_scales": TensorRule.fixed(
            # E8M0 scales are stored as raw bytes for every writer.
            (out_features, in_features // block_size),
            (torch.uint8,),
        ),
    }
    if rotation == "hadamard":
        rules["BH"] = TensorRule.fixed(
            # The activation transform is built at the run compute dtype.
            (had_block, had_block),
            (compute_dtype,),
        )
    elif rotation != "none":
        raise ValueError(f"unsupported MACaQ rotation: {rotation!r}")
    if pre_mode == "balance":
        rules["pre_scale"] = TensorRule.fixed(
            # The D1 pre-scale is built at the run compute dtype.
            (in_features,),
            (compute_dtype,),
        )
    elif pre_mode != "none":
        raise ValueError(f"unsupported MACaQ pre_mode: {pre_mode!r}")
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed(
            # The bias keeps the source width; the forward adds it in FP32.
            (out_features,),
            (torch.float16, torch.bfloat16, torch.float32),
        )
    return rules


def nvfp4_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the NVFP4 weight-only module.

    Matches the NVIDIA/ModelOpt checkpoint contract: two E2M1 codes per byte,
    one E4M3 code per 16-value block, and a scalar per-tensor multiplier.
    """

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    block_size = 16
    options = dict(module_config.get("options") or {})
    if "block_size" in options and int(options["block_size"]) != block_size:
        raise ValueError(
            f"unsupported NVFP4 block size: {options['block_size']!r}; "
            f"the format is fixed at {block_size}"
        )
    rules = {
        "weight": TensorRule.fixed(
            (out_features, in_features // 2),
            (torch.uint8,),
        ),
        "weight_scale": TensorRule.fixed(
            # E4M3 block scales are stored as raw code bytes.
            (out_features, in_features // block_size),
            (torch.uint8,),
        ),
        "weight_scale_2": TensorRule.fixed(
            # The per-tensor multiplier stays FP32 in the checkpoint.
            (),
            (torch.float32,),
        ),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed(
            (out_features,),
            (torch.float16, torch.bfloat16, torch.float32),
        )
    return rules


__all__ = [
    "DimensionRule",
    "TensorRule",
    "awq_gemm_tensor_rules",
    "gptq_tensor_rules",
    "macaq_tensor_rules",
    "nf12_tensor_rules",
    "nvfp4_tensor_rules",
    "torch_dtype",
]
