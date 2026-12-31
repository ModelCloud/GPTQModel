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

CPTC_BIAS_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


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

    The layout stores two E2M1 codes per byte, one E4M3 code byte per
    16-value block, and a scalar per-tensor multiplier.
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
            (torch.float16, torch.bfloat16, torch.float32, torch.float64),
        )
    return rules


def fitq_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the FITQ trellis-tiled module."""

    from ...quantization.fitq_codec import CODE_BY_BITS, TILE, get_code

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    try:
        code = get_code(CODE_BY_BITS[float(module_config["bits"])])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"unsupported FITQ checkpoint bits: {module_config.get('bits')!r}"
        ) from exc
    if in_features % TILE or out_features % TILE:
        raise ValueError(
            f"FITQ checkpoint layout requires in_features and out_features "
            f"divisible by {TILE}"
        )
    tiles = (out_features // TILE) * (in_features // TILE)
    rules = {
        "fitq_streams": TensorRule.fixed((tiles, code.W), (torch.int32,)),
        "fitq_s_row": TensorRule.fixed((out_features,), (torch.int16,)),
        "fitq_sign_in": TensorRule.fixed((math.ceil(in_features / 32),), (torch.int32,)),
        "fitq_sign_out": TensorRule.fixed((math.ceil(out_features / 32),), (torch.int32,)),
        "fitq_meta": TensorRule.fixed((4,), (torch.int32,)),
    }
    if module_config.get("bias"):
        # FITQ stores the wide-epilogue bias in FP32.
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def cdquant_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the CDQuant affine group-grid module."""

    from ...quantization.cdquant_codec import (
        cdquant_group_count,
        cdquant_packed_bytes,
    )

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    group_size = module_config.get("group_size")
    group_size = -1 if group_size is None else int(group_size)
    groups = cdquant_group_count(in_features, group_size)
    rules = {
        "cdquant_codes": TensorRule.fixed(
            (out_features, cdquant_packed_bytes(in_features, bits)),
            (torch.uint8,),
        ),
        "cdquant_scales": TensorRule.fixed((out_features, groups), (torch.float16,)),
        "cdquant_offsets": TensorRule.fixed((out_features, groups), (torch.float16,)),
    }
    if module_config.get("bias"):
        # CDQuant adds the canonical bias once in the FP32 epilogue.
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def kronq_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the KronQ BiIP affine module."""

    from ...quantization.kronq_codec import group_count, packed_bytes

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    group_size = module_config.get("group_size")
    group_size = -1 if group_size is None else int(group_size)
    groups = group_count(in_features, group_size)
    rules = {
        "kronq_codes": TensorRule.fixed(
            (out_features, packed_bytes(in_features, bits)),
            (torch.uint8,),
        ),
        "kronq_scale": TensorRule.fixed((out_features, groups), (torch.float16,)),
        "kronq_zero": TensorRule.fixed((out_features, groups), (torch.float16,)),
        "kronq_input_mul": TensorRule.fixed((in_features,), (torch.float16,)),
        "kronq_output_mul": TensorRule.fixed((out_features,), (torch.float16,)),
    }
    if group_size > 0:
        rules["kronq_gid"] = TensorRule.fixed((in_features,), (torch.int32,))
    if module_config.get("bias"):
        # KronQ adds the canonical bias once in the FP32 epilogue.
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def rptq_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the RPTQ channel-cluster affine module."""

    from ...quantization.rptq_codec import packed_bytes

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    options = dict(module_config.get("options") or {})
    clusters = int(options.get("clusters", 32))
    activation_bits = int(options.get("activation_bits", 4))
    if clusters <= 0 or clusters > in_features:
        raise ValueError(
            f"RPTQ clusters must be in [1, {in_features}], got {clusters}."
        )
    if activation_bits not in (3, 4, 8, 16):
        raise ValueError(
            f"RPTQ activation_bits must be one of (3, 4, 8, 16), got {activation_bits}."
        )
    rules = {
        "rptq_codes": TensorRule.fixed(
            (out_features, packed_bytes(in_features, bits)), (torch.uint8,)
        ),
        "rptq_scales": TensorRule.fixed((out_features, clusters), (torch.float16,)),
        "rptq_zeros": TensorRule.fixed((out_features, clusters), (torch.int16,)),
        "rptq_perm": TensorRule.fixed((in_features,), (torch.int32,)),
        "rptq_bounds": TensorRule.fixed((clusters + 1,), (torch.int32,)),
        "rptq_act_scales": TensorRule.fixed((clusters,), (torch.float16,)),
        "rptq_act_zeros": TensorRule.fixed((clusters,), (torch.int16,)),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def recast_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the ReCast uniform group-grid module."""

    from ...quantization.recast_codec import (
        recast_group_count,
        recast_mode_for,
        recast_packed_bytes,
    )

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    group_size = module_config.get("group_size")
    group_size = -1 if group_size is None else int(group_size)
    mode = module_config.get("recast_mode")
    if mode is None:
        mode = recast_mode_for(
            sym=bool(module_config.get("sym", True)),
            ternary=bool(module_config.get("ternary", False)),
            bits=bits,
        )
    groups = recast_group_count(in_features, group_size)
    rules = {
        "recast_codes": TensorRule.fixed(
            (out_features, recast_packed_bytes(in_features, bits, mode)),
            (torch.uint8,),
        ),
        "recast_scales": TensorRule.fixed((out_features, groups), (torch.float16,)),
    }
    if mode == "asymmetric":
        rules["recast_zeros"] = TensorRule.fixed(
            (out_features, groups), (torch.float16,)
        )
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def affinequant_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the AffineQuant affine-transform module."""

    from ...quantization.affinequant_codec import (
        AFFINEQUANT_LAYOUT_VERSION,
        group_count,
        inverse_is_diagonal,
        packed_bytes,
        packed_zero_bytes,
        validate_layout_version,
    )

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    group_size = module_config.get("group_size")
    group_size = -1 if group_size is None else int(group_size)
    sym = bool(module_config.get("sym", False))
    groups = group_count(in_features, group_size)
    options = module_config.get("options") or {}
    layout_version = validate_layout_version(
        module_config.get("layout_version", options.get("layout_version", AFFINEQUANT_LAYOUT_VERSION))
    )
    use_matrix = module_config.get("use_matrix", options.get("use_matrix", True))
    if not isinstance(use_matrix, bool):
        raise TypeError(f"AffineQuant use_matrix must be a bool, got {use_matrix!r}.")
    inverse_shape = (in_features,) if inverse_is_diagonal(layout_version, use_matrix) else (in_features, in_features)
    rules = {
        "aq_codes": TensorRule.fixed(
            (out_features, packed_bytes(in_features, bits)),
            (torch.uint8,),
        ),
        "aq_scales": TensorRule.fixed((out_features, groups), (torch.float16,)),
        "aq_inverse": TensorRule.fixed(inverse_shape, (torch.float16,)),
        "aq_shift": TensorRule.fixed((in_features,), (torch.float16,)),
    }
    if not sym:
        rules["aq_zeros"] = TensorRule.fixed(
            (out_features, packed_zero_bytes(groups, bits)),
            (torch.uint8,),
        )
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    else:
        rules["aq_bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def flatquant_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the FlatQuant Kronecker-transform module."""

    from ...quantization.flatquant import factor_dims
    from ...quantization.flatquant_codec import group_count, packed_bytes

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    group_size = module_config.get("group_size")
    group_size = -1 if group_size is None else int(group_size)
    groups = group_count(in_features, group_size)
    left_size, right_size = factor_dims(in_features)
    rules = {
        "fq_codes": TensorRule.fixed(
            (out_features, packed_bytes(in_features, bits)),
            (torch.uint8,),
        ),
        "fq_scales": TensorRule.fixed((out_features, groups), (torch.float16,)),
        "fq_left": TensorRule.fixed((left_size, left_size), (torch.float16,)),
        "fq_right": TensorRule.fixed((right_size, right_size), (torch.float16,)),
        "fq_diag": TensorRule.fixed((in_features,), (torch.float16,)),
        "fq_act_clip": TensorRule.fixed((2,), (torch.float16,)),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def gptvq_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the GPTVQ 2D codebook module."""

    from ...quantization.gptvq_codec import (
        GPTVQ_CODEBOOK_SIZE,
        GPTVQ_GROUP_BYTES,
        GPTVQ_VECTOR_SIZE,
        gptvq_group_count,
    )

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    group_rows = int(module_config.get("group_rows", 8))
    group_columns = int(module_config.get("group_columns", 256))
    vector_size = int(module_config.get("vector_size", GPTVQ_VECTOR_SIZE))
    groups = gptvq_group_count(
        out_features,
        in_features,
        group_rows=group_rows,
        group_columns=group_columns,
    )
    rules = {
        "gptvq_indices": TensorRule.fixed(
            (groups, GPTVQ_GROUP_BYTES), (torch.uint8,)
        ),
        "gptvq_codebook": TensorRule.fixed(
            (groups, GPTVQ_CODEBOOK_SIZE, vector_size), (torch.int8,)
        ),
        "gptvq_codebook_scale": TensorRule.fixed(
            (groups,), (torch.float32,)
        ),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def squeezellm_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the SqueezeLLM codebook + sparse residual module."""

    from ...quantization.squeezellm_codec import packed_words, validate_bits

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    validate_bits(bits)
    words = packed_words(in_features, bits)
    max_residuals = out_features * in_features
    rules = {
        "squeezellm_qweight": TensorRule.fixed(
            (words, out_features), (torch.int32,)
        ),
        "squeezellm_codebook": TensorRule.fixed(
            (out_features, 1 << bits), (torch.float32,)
        ),
        "squeezellm_rows": TensorRule.fixed((out_features + 1,), (torch.int32,)),
        "squeezellm_cols": TensorRule.bounded(
            ((0, max_residuals),), (torch.int32,)
        ),
        "squeezellm_vals": TensorRule.bounded(
            ((0, max_residuals),), (torch.float32,)
        ),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def spqr_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the SpQR two-level affine + sparse outlier module."""

    from ...quantization.spqr_codec import (
        packed_bytes,
        spqr_group_count,
        spqr_row_group_count,
    )

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    group_size = int(module_config.get("group_size", 16))
    row_group_size = int(module_config.get("row_group_size", 16))
    groups = spqr_group_count(in_features, group_size)
    row_groups = spqr_row_group_count(out_features, row_group_size)
    max_outliers = out_features * in_features
    rules = {
        "spqr_qweight": TensorRule.fixed(
            (out_features, packed_bytes(in_features, 3)), (torch.uint8,)
        ),
        "spqr_group_codes": TensorRule.fixed(
            (out_features, packed_bytes(2 * groups, 3)), (torch.uint8,)
        ),
        "spqr_ss": TensorRule.fixed((row_groups, groups), (torch.float16,)),
        "spqr_zs": TensorRule.fixed((row_groups, groups), (torch.float16,)),
        "spqr_sz": TensorRule.fixed((row_groups, groups), (torch.float16,)),
        "spqr_zz": TensorRule.fixed((row_groups, groups), (torch.float16,)),
        "spqr_rows": TensorRule.fixed((out_features + 1,), (torch.int32,)),
        "spqr_cols": TensorRule.bounded(((0, max_outliers),), (torch.int32,)),
        "spqr_vals": TensorRule.bounded(((0, max_outliers),), (torch.float16,)),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def duquant_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the DuQuant W4A4 transform module."""

    from ...quantization.duquant_codec import (
        packed_bytes,
        rotation_shape,
        validate_activation_bits,
        validate_bits,
        validate_block_size,
    )

    options = module_config.get("options") or {}

    def option(name, default):
        if name in module_config:
            return module_config[name]
        return options.get(name, default)

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    validate_bits(int(module_config["bits"]))
    validate_activation_bits(int(option("activation_bits", 4)))
    block_size = validate_block_size(int(option("block_size", 128)))
    shared_rotation = bool(option("shared_rotation", False))
    rotation_groups = option("rotation_groups", None)
    if rotation_groups is None:
        permutation_rounds = int(option("permutation_rounds", 1))
        max_steps = int(option("max_rotation_steps", 256))
        rotation_enabled = max_steps > 0
        rotation_groups = 2 if rotation_enabled and permutation_rounds else (
            1 if rotation_enabled else 0
        )
    rotation_groups = int(rotation_groups)
    if rotation_groups not in (0, 1, 2):
        raise ValueError(f"DuQuant rotation_groups must be 0, 1 or 2, got {rotation_groups!r}.")
    shape = rotation_shape(
        in_features,
        block_size,
        rotation=rotation_groups > 0,
        permutation=rotation_groups >= 2,
        shared_rotation=shared_rotation,
    )
    rules = {
        "dq_codes": TensorRule.fixed(
            (out_features, packed_bytes(in_features)), (torch.uint8,)
        ),
        "dq_delta": TensorRule.fixed((out_features,), (torch.float16,)),
        "dq_zero": TensorRule.fixed((out_features,), (torch.int16,)),
        "dq_smooth_scale": TensorRule.fixed((in_features,), (torch.float16,)),
        "dq_perm": TensorRule.fixed((in_features,), (torch.int32,)),
        "dq_rotations": TensorRule.fixed(shape, (torch.float16,)),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def slim_llm_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the SliM-LLM mixed-width group module."""

    from ...quantization.slim_llm_codec import (
        group_byte_lengths,
        slim_llm_group_lengths,
    )

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config.get("bits", 3))
    group_size = int(module_config.get("group_size", 128))
    lengths = slim_llm_group_lengths(in_features, group_size)
    low_bytes = out_features * sum(
        group_byte_lengths(lengths, [max(1, bits - 1)] * len(lengths))
    )
    high_bytes = out_features * sum(
        group_byte_lengths(lengths, [bits + 1] * len(lengths))
    )
    rules = {
        "slim_codes": TensorRule.bounded(
            ((low_bytes, high_bytes),), (torch.uint8,)
        ),
        "slim_bits": TensorRule.fixed((len(lengths),), (torch.uint8,)),
        "slim_scales": TensorRule.fixed((out_features, len(lengths)), (torch.float16,)),
        "slim_zeros": TensorRule.fixed((out_features, len(lengths)), (torch.float16,)),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules

def tetra_tensor_rules(module_config, *, code_buffer="codes") -> dict[str, TensorRule]:
    """Layout declared by the Tetra 24-weight block module."""

    from ...quantization.tetra_codec import DIM, validate_tetra_rotation_width

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    _, rotation_k = validate_tetra_rotation_width(in_features)
    nblocks, tail_len = divmod(in_features, DIM)
    rules = {
        code_buffer: TensorRule.fixed((out_features, nblocks, 6), (torch.uint8,)),
        "row_scales": TensorRule.fixed((out_features,), (torch.float32,)),
        "gain_centroids": TensorRule.fixed((2,), (torch.float32,)),
        "rotation_signs": TensorRule.fixed((in_features,), (torch.float32,)),
        "rotation_small": TensorRule.fixed((rotation_k, rotation_k), (torch.float32,)),
    }
    if tail_len:
        rules["tail"] = TensorRule.fixed((out_features, tail_len), (torch.float32,))
    if module_config.get("bias"):
        # Tetra adds the bias in the FP32 epilogue.
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules


def twla_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the TWLA ternary module."""

    from ...quantization.twla import TRITS_PER_WORD, validate_kotms_rotation_width

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    group_size = module_config.get("group_size")
    if in_features % TRITS_PER_WORD:
        raise ValueError(
            f"TWLA checkpoint layout requires in_features divisible by {TRITS_PER_WORD}"
        )
    dim_l, dim_r = validate_kotms_rotation_width(
        in_features, context="TWLA checkpoint layout"
    )
    groups = (
        1
        if group_size is None or int(group_size) <= 0
        else math.ceil(in_features / int(group_size))
    )
    rules = {
        "qweight": TensorRule.fixed((in_features // TRITS_PER_WORD, out_features), (torch.int32,)),
        "scales": TensorRule.fixed((groups, out_features), (torch.float16,)),
        "shifts": TensorRule.fixed((groups, out_features), (torch.float16,)),
        "g_idx": TensorRule.fixed((in_features,), (torch.int32,)),
        "twla_l": TensorRule.fixed((dim_l, dim_l), (torch.float32,)),
        "twla_r": TensorRule.fixed((dim_r, dim_r), (torch.float32,)),
        "twla_enabled": TensorRule.fixed((), (torch.int32,)),
        "act_bits": TensorRule.fixed((), (torch.int32,)),
        "act_clip": TensorRule.fixed((), (torch.float32,)),
    }
    if module_config.get("bias"):
        # TWLA keeps the source model bias width and adds it in FP32.
        rules["bias"] = TensorRule.fixed(
            (out_features,), (torch.float16, torch.bfloat16, torch.float32)
        )
    return rules


def cptc_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the CPTC tail-biting block module."""

    from ...quantization.cptc import (
        CPTC_CODEBOOK_BF16,
        CPTC_CODEBOOK_E2M5,
        CPTC_CODEBOOK_INSTREAM,
        CPTCSpec,
        validate_codebook_format,
    )

    options = dict(module_config.get("options") or {})
    codebook_format = options.get("codebook_format", CPTC_CODEBOOK_E2M5)
    validate_codebook_format(codebook_format)
    fitted = codebook_format == CPTC_CODEBOOK_BF16
    spec = CPTCSpec(
        int(module_config["bits"]),
        int(options.get("trellis_depth", 16)),
        int(options.get("table_q", 6)),
        int(options.get("block_size", 128)),
    )
    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    yaqa = bool(options.get("yaqa", False))
    if yaqa:
        from ...quantization.cptc_yaqa import TILE_COLUMNS, validate_tile_shape

        tile_rows = validate_tile_shape(in_features, out_features, spec.block_size)
        shape = (out_features // tile_rows, in_features // TILE_COLUMNS)
    else:
        shape = (out_features, spec.blocks(in_features))
    rules = {
        "cptc_packed": TensorRule.fixed((*shape, spec.block_bytes), (torch.uint8,)),
        "cptc_table": TensorRule.fixed((spec.table_size,), (torch.int16 if fitted else torch.uint8,)),
        "cptc_coeffs": TensorRule.fixed((2,), (torch.int32,)),
    }
    if codebook_format == CPTC_CODEBOOK_E2M5:
        rules["cptc_scale_bits"] = TensorRule.fixed(shape, (torch.int32,))
    elif codebook_format == CPTC_CODEBOOK_INSTREAM:
        rules["cptc_scale_anchor_bits"] = TensorRule.fixed((), (torch.int32,))
    if yaqa:
        rules["cptc_input_signs"] = TensorRule.fixed((in_features,), (torch.int8,))
        rules["cptc_output_signs"] = TensorRule.fixed((out_features,), (torch.int8,))
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed(
            (out_features,), CPTC_BIAS_DTYPES
        )
    return rules


def owq_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the OWQ mixed-precision weak-column module."""

    from ...quantization.owq_codec import packed_words

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    options = module_config.get("options") or {}
    weak_columns = options.get(
        "weak_columns", module_config.get("weak_columns", 0)
    )
    weak_columns = 0 if weak_columns is None else int(weak_columns)
    storage_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    rules = {
        "owq_qweight": TensorRule.fixed(
            (out_features, packed_words(in_features, bits)),
            (torch.int32,),
        ),
        "owq_scales": TensorRule.fixed((out_features,), storage_dtypes),
        "owq_zeros": TensorRule.fixed(
            ((out_features + 1) // 2,), (torch.uint8,)
        ),
        "owq_weak_weight": TensorRule.fixed(
            (out_features, weak_columns), storage_dtypes
        ),
        "owq_weak_indices": TensorRule.fixed((weak_columns,), (torch.int32,)),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), storage_dtypes)
    return rules


def quik_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the QUIK mixed-precision module."""

    from ...quantization.quik_codec import (
        QUIK_ACTIVATION_BITS,
        QUIK_BITS,
        packed_words,
        resolve_quik_kept_columns,
    )

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    bits = int(module_config["bits"])
    if bits not in QUIK_BITS:
        raise ValueError(f"unsupported QUIK checkpoint bits: {bits!r}")
    options = module_config.get("options") or {}
    kept_columns = resolve_quik_kept_columns(
        in_features,
        options.get("kept_columns", module_config.get("kept_columns")),
        options.get("keep_ratio", 0.0),
    )
    activation_bits = int(
        options.get(
            "activation_bits",
            module_config.get("activation_bits", QUIK_ACTIVATION_BITS[1]),
        )
    )
    if activation_bits not in QUIK_ACTIVATION_BITS:
        raise ValueError(f"unsupported QUIK activation bits: {activation_bits!r}")
    storage_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    low_columns = in_features - kept_columns
    rules = {
        "quik_qweight": TensorRule.fixed(
            (out_features, packed_words(low_columns, bits)), (torch.int32,)
        ),
        "quik_scales": TensorRule.fixed((out_features,), storage_dtypes),
        "quik_kept_weight": TensorRule.fixed((out_features, kept_columns), storage_dtypes),
        "quik_perm": TensorRule.fixed((in_features,), (torch.int32,)),
        "quik_inv_perm": TensorRule.fixed((in_features,), (torch.int32,)),
        "quik_rows_sum": TensorRule.fixed((out_features,), storage_dtypes),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), storage_dtypes)
    return rules


def aaac_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the AAAC dual-codebook module."""

    from ...quantization.aaac_codec import (
        AAAC_NUM_TABLES,
        AAAC_TABLE_SIZE,
        padded_in_features,
        scale_bytes_for_group_size,
        selection_bitmap_bytes,
    )

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    group_size = int(module_config.get("group_size", 128))
    selection_group_size = int(module_config.get("selection_group_size", 16))
    if selection_group_size <= 0 or group_size % selection_group_size:
        raise ValueError(
            "AAAC selection_group_size must be a positive divisor of group_size"
        )
    padded = padded_in_features(in_features, group_size)
    scale_groups = padded // group_size
    selection_groups = padded // selection_group_size
    rules = {
        "aaac_indices": TensorRule.fixed(
            (out_features, padded // 2), (torch.uint8,)
        ),
        "aaac_scales": TensorRule.fixed(
            (out_features, scale_groups, scale_bytes_for_group_size(group_size)),
            (torch.uint8,),
        ),
        "aaac_tables": TensorRule.fixed(
            (AAAC_NUM_TABLES, AAAC_TABLE_SIZE), (torch.bfloat16,)
        ),
    }
    rules["aaac_selection"] = TensorRule.fixed(
        (
            selection_bitmap_bytes(out_features, selection_groups)
            if selection_group_size < group_size
            else 0,
        ),
        (torch.uint8,),
    )
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
    return rules



def mixllm_tensor_rules(module_config) -> dict[str, TensorRule]:
    """Layout declared by the MixLLM output-channel mixed-precision module."""

    from ...quantization.mixllm_codec import group_count, packed_w4_bytes

    in_features = int(module_config["in_features"])
    out_features = int(module_config["out_features"])
    group_size = int((module_config.get("options") or {}).get("group_size", 128))
    groups = group_count(in_features, group_size)
    rows = DimensionRule.bounded(0, out_features)
    rules = {
        "mixllm_w4_codes": TensorRule(
            (rows, DimensionRule.exact(packed_w4_bytes(in_features))), frozenset((torch.uint8,))
        ),
        "mixllm_w4_scales": TensorRule(
            (rows, DimensionRule.exact(groups)), frozenset((torch.float16,))
        ),
        "mixllm_w4_zeros": TensorRule(
            (rows, DimensionRule.exact(groups)), frozenset((torch.uint8,))
        ),
        "mixllm_w8_codes": TensorRule(
            (rows, DimensionRule.exact(in_features)), frozenset((torch.int8,))
        ),
        "mixllm_w8_scales": TensorRule(
            (rows, DimensionRule.exact(groups)), frozenset((torch.float16,))
        ),
        "mixllm_w4_indices": TensorRule((rows,), frozenset((torch.int32,))),
        "mixllm_w8_indices": TensorRule((rows,), frozenset((torch.int32,))),
    }
    if module_config.get("bias"):
        rules["bias"] = TensorRule.fixed(
            (out_features,), (torch.float16, torch.bfloat16, torch.float32)
        )
    return rules

__all__ = [
    "CPTC_BIAS_DTYPES",
    "aaac_tensor_rules",
    "DimensionRule",
    "TensorRule",
    "awq_gemm_tensor_rules",
    "affinequant_tensor_rules",
    "flatquant_tensor_rules",
    "cdquant_tensor_rules",
    "kronq_tensor_rules",
    "cptc_tensor_rules",
    "duquant_tensor_rules",
    "fitq_tensor_rules",
    "gptq_tensor_rules",
    "gptvq_tensor_rules",
    "macaq_tensor_rules",
    "mixllm_tensor_rules",
    "nf12_tensor_rules",
    "nvfp4_tensor_rules",
    "owq_tensor_rules",
    "quik_tensor_rules",
    "recast_tensor_rules",
    "rptq_tensor_rules",
    "squeezellm_tensor_rules",
    "slim_llm_tensor_rules",
    "spqr_tensor_rules",
    "tetra_tensor_rules",
    "torch_dtype",
    "twla_tensor_rules",
]
