# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""One normalized constructor contract shared by packing and checkpoint restore.

Packing resolves a module's effective settings once into a
``ModuleConstructorConfig``. Checkpoint serialization derives the same object
from the packed module and restore consumes it, so the two paths cannot drift
into separate field inventories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from .aaac_codec import scale_type_for_group_size
from .aqlm_codec import AQLM_CODE_LAYOUT_SIGNED
from .config import (
    FORMAT,
    FORMAT_FIELD_CODE,
    _gguf_bits_implies_format,
    _normalize_bitsandbytes_block_size,
    _normalize_bitsandbytes_format,
    _normalize_fp8_fmt,
    _normalize_fp8_scale_semantics,
    _normalize_fp8_weight_block_size,
    _normalize_fp8_weight_scale_method,
    _normalize_gguf_config,
    _normalize_pack_dtype,
    _normalize_quant_bits,
    _uses_signed_grid,
    quant_bits_width,
    resolve_quant_format,
)
from .quik_codec import resolve_quik_column_options


_PACK_DTYPES = frozenset({torch.int8, torch.int16, torch.int32, torch.int64})


@dataclass(frozen=True)
class ModuleConstructorConfig:
    """Validated, immutable constructor settings for one packed module.

    ``format`` is the ``FORMAT`` layout used for packing. Method-specific
    constructor arguments (FP8/BitsAndBytes subtypes, Paro rotation options)
    live in ``options`` so one object can describe every method without a
    universal quantization framework.
    """

    bits: Any
    group_size: Optional[int]
    desc_act: bool
    sym: bool
    pack_dtype: torch.dtype
    format: FORMAT
    options: Tuple[Tuple[str, Any], ...] = ()
    kind: Optional[str] = None

    def __post_init__(self) -> None:
        if self.bits is None:
            raise ValueError("module constructor config requires bits")
        if quant_bits_width(self.bits) <= 0:
            raise ValueError(f"module constructor config has invalid bits: {self.bits!r}")
        if self.group_size is not None and (
            not isinstance(self.group_size, int) or self.group_size == 0
        ):
            raise ValueError(
                f"module constructor config has invalid group_size: {self.group_size!r}"
            )
        if not isinstance(self.desc_act, bool):
            raise ValueError("module constructor config requires a boolean desc_act")
        if not isinstance(self.sym, bool):
            raise ValueError("module constructor config requires a boolean sym")
        if self.pack_dtype not in _PACK_DTYPES:
            raise ValueError(
                f"module constructor config has invalid pack_dtype: {self.pack_dtype!r}"
            )
        if not isinstance(self.format, FORMAT):
            raise ValueError(
                f"module constructor config has invalid format: {self.format!r}"
            )
        if any(not isinstance(key, str) for key, _ in self.options):
            raise ValueError("module constructor config option keys must be strings")

    def options_dict(self) -> Dict[str, Any]:
        return dict(self.options)

    def constructor_kwargs(self) -> Dict[str, Any]:
        """Return the complete kwargs needed to rebuild this module."""
        kwargs = {
            "bits": self.bits,
            "group_size": self.group_size,
            "desc_act": self.desc_act,
            "sym": self.sym,
            "pack_dtype": self.pack_dtype,
            "format": self.format,
        }
        # Method-specific options win: for FP8/BitsAndBytes `format` is the
        # storage subtype, not the top-level FORMAT enum.
        kwargs.update(self.options_dict())
        return kwargs


def _normalize_paro_krot(value: Any) -> int:
    """Return a positive `krot`, the way `ParoConfig.__post_init__` validates it."""

    if isinstance(value, bool):
        raise ValueError(f"Paro: `krot` must be a positive integer, got {value!r}.")
    try:
        krot = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Paro: `krot` must be a positive integer, got {value!r}.") from None
    if isinstance(value, float) and value != krot:
        raise ValueError(f"Paro: `krot` must be a positive integer, got {value!r}.")
    if krot <= 0:
        raise ValueError(f"Paro: `krot` must be a positive integer, got {value!r}.")
    return krot


def resolve_module_constructor_config(
    *,
    bits,
    group_size: Optional[int],
    desc_act: bool,
    sym: bool,
    pack_dtype: torch.dtype,
    format: FORMAT,
    init_kwargs: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Optional[ModuleConstructorConfig]:
    """Apply one module's winning dynamic rule and return its constructor config.

    ``overrides`` is the already-resolved rule payload (``None`` when no rule
    matched, ``False`` when the module is excluded). The function is the single
    place that normalizes per-module overrides for packing.
    """

    if overrides is False:
        return None

    tmp_bits = bits
    tmp_group_size = group_size
    tmp_desc_act = desc_act
    tmp_sym = sym
    tmp_pack_dtype = pack_dtype
    options = dict(init_kwargs or {})

    if overrides:
        tmp_bits = _normalize_quant_bits(
            overrides.get("bits", bits), format_value=format
        )
        tmp_group_size = overrides.get("group_size", group_size)
        # `None` means "inherit the global value"; anything else is passed
        # through unchanged so `ModuleConstructorConfig` rejects a non-bool
        # instead of silently coercing `"False"` to `True`.
        desc_act_override = overrides.get("desc_act")
        tmp_desc_act = desc_act if desc_act_override is None else desc_act_override
        sym_override = overrides.get("sym")
        tmp_sym = sym if sym_override is None else sym_override
        tmp_pack_dtype = _normalize_pack_dtype(
            overrides.get("pack_dtype", pack_dtype)
        )

        if "gptq_signed_scales" in options and "iterative" in overrides:
            options["gptq_signed_scales"] = _uses_signed_grid(overrides["iterative"])

        if format == FORMAT.FP8:
            fp8_format_override = overrides.get(
                FORMAT_FIELD_CODE, overrides.get("fmt")
            )
            if fp8_format_override is not None:
                options["format"] = _normalize_fp8_fmt(fp8_format_override)
            method_override = overrides.get("weight_scale_method")
            block_size_present = "weight_block_size" in overrides
            if block_size_present:
                normalized_block_size = _normalize_fp8_weight_block_size(
                    overrides["weight_block_size"]
                )
            elif method_override is not None and str(method_override).strip().lower() != "block":
                # A `row`/`tensor` override must not inherit the global block
                # size: the merged pair would be invalid.
                normalized_block_size = None
            else:
                normalized_block_size = _normalize_fp8_weight_block_size(
                    options.get("weight_block_size")
                )
            if method_override is not None or block_size_present:
                options["weight_scale_method"] = _normalize_fp8_weight_scale_method(
                    method_override if method_override is not None else options.get("weight_scale_method"),
                    weight_block_size=normalized_block_size,
                )
                options["weight_block_size"] = (
                    list(normalized_block_size) if normalized_block_size is not None else None
                )
            if "weight_scale_semantics" in overrides:
                options["weight_scale_semantics"] = _normalize_fp8_scale_semantics(
                    overrides["weight_scale_semantics"]
                )
        elif format == FORMAT.BITSANDBYTES:
            effective_bits = quant_bits_width(tmp_bits)
            raw_format = overrides.get(
                FORMAT_FIELD_CODE, overrides.get("bnb_quant_type")
            )
            if raw_format is not None:
                options["format"] = _normalize_bitsandbytes_format(
                    raw_format, bits=effective_bits
                )
            elif "format" in options:
                # The inherited subtype may not exist at the overridden width
                # (`nf4` has no 8-bit form); 8-bit resolves to `int8`.
                try:
                    options["format"] = _normalize_bitsandbytes_format(
                        options["format"], bits=effective_bits
                    )
                except ValueError:
                    options["format"] = _normalize_bitsandbytes_format(
                        None, bits=effective_bits
                    )
            if "block_size" in overrides or "bnb_block_size" in overrides:
                options["block_size"] = _normalize_bitsandbytes_block_size(
                    overrides.get("block_size", overrides.get("bnb_block_size"))
                )
            if (
                "compress_statistics" in overrides
                or "bnb_compress_statistics" in overrides
            ):
                options["compress_statistics"] = bool(
                    overrides.get(
                        "compress_statistics",
                        overrides.get("bnb_compress_statistics"),
                    )
                )
        elif format == FORMAT.GGUF:
            # Resolve width and subtype independently, matching the config used
            # to quantize this module. Width-only overrides inherit the base
            # subtype; format-only overrides inherit only its width.
            base_width, base_format, _ = _normalize_gguf_config(bits, None)
            raw_bits = overrides.get("bits", base_width)
            if FORMAT_FIELD_CODE in overrides:
                raw_format = overrides[FORMAT_FIELD_CODE]
            elif "bits" in overrides and _gguf_bits_implies_format(raw_bits):
                raw_format = None
            else:
                raw_format = base_format
            _, _, tmp_bits = _normalize_gguf_config(raw_bits, raw_format)
        elif format == FORMAT.PARO:
            # `krot` sizes the Givens rotation buffers: `pairs` is
            # (krot, in_features) and `theta` is (krot, in_features // 2). The
            # processor copies the optimizer's buffers into the packed layer,
            # so a per-module value that never reached the constructor was
            # silently broadcast across every stage (#5659).
            if "krot" in overrides:
                options["krot"] = _normalize_paro_krot(overrides["krot"])
        elif format == FORMAT.OWQ:
            if overrides.get("weak_columns") is not None:
                options["weak_columns"] = int(overrides["weak_columns"])
        elif format == FORMAT.MIXLLM:
            options["group_size"] = int(getattr(overrides.get("group_size"), "value", overrides.get("group_size", 128)))
        elif format == FORMAT.QUIK:
            options["kept_columns"], options["keep_ratio"] = resolve_quik_column_options(
                options.get("kept_columns"), options.get("keep_ratio", 0.0), overrides
            )
            if "activation_bits" in overrides:
                options["activation_bits"] = int(overrides["activation_bits"])
        elif format in (FORMAT.MXFP4_MACAQ, FORMAT.MXFP4):
            for key in (
                "had_block", "activation_precision", "pre_mode", "pre_alpha",
                "rotation", "rounding",
            ):
                if key in overrides:
                    options[key] = overrides[key]
        elif format == FORMAT.RPTQ:
            if "activation_bits" in overrides:
                options["activation_bits"] = overrides["activation_bits"]
        elif format == FORMAT.AAAC:
            if "selection_group_size" in overrides:
                options["selection_group_size"] = overrides["selection_group_size"]
            if "group_size" in overrides:
                options["scale_type"] = scale_type_for_group_size(tmp_group_size)
            if "scale_type" in overrides:
                options["scale_type"] = overrides["scale_type"]

    return ModuleConstructorConfig(
        bits=tmp_bits,
        group_size=tmp_group_size,
        desc_act=tmp_desc_act,
        sym=tmp_sym,
        pack_dtype=tmp_pack_dtype,
        format=format,
        options=tuple(options.items()),
    )


def module_constructor_config(
    module,
    config,
    *,
    module_name: Optional[str] = None,
) -> ModuleConstructorConfig:
    """Derive the config from an already-packed module's resolved runtime state."""

    format_value = getattr(module, "format", None)
    if format_value is None and module_name is not None:
        format_value = config.resolve_module_config(module_name).get(
            "format", config.format
        )
    if format_value is None or format_value is False:
        format_value = config.format
    module_format = resolve_quant_format(format_value, config.method)

    options: Dict[str, Any] = {}
    kind: Optional[str] = None
    quant_type = getattr(module, "QUANT_TYPE", None)

    if quant_type == "awq_paro":
        kind = "paro"
        options = {
            key: getattr(module, key)
            for key in (
                "krot",
                "fp32_accum",
                "cache_runtime_dtype",
                "auto_cache_bf16_runtime_dtype",
                "cache_rotation_dtype",
                "auto_cache_bf16_rotation_dtype",
            )
        }
    if quant_type == "fp8":
        options = {
            "format": module.fp8_format,
            "weight_scale_method": module.weight_scale_method,
            "weight_block_size": (
                list(module.weight_block_size)
                if module.weight_block_size is not None
                else None
            ),
            "weight_scale_semantics": module.weight_scale_semantics,
        }
    elif quant_type == "bitsandbytes":
        options = {
            "format": module.bnb_format,
            "block_size": module.bnb_block_size,
            "compress_statistics": module.bnb_compress_statistics,
        }
    elif quant_type == "sinq":
        options = {
            "codebook": getattr(module, "codebook", "uniform"),
            "tiling_mode": getattr(module, "tiling_mode", "1d"),
        }
    elif quant_type == "cptc":
        # CPTC's trellis depth, table width, block size and YAQA transform
        # define the packed shapes; the checkpoint must carry them so a
        # restore does not silently rebuild the default layout.
        options = {
            "trellis_depth": module.spec.trellis_depth,
            "table_q": module.spec.table_q,
            "codebook_format": module.codebook_format,
            "block_size": module.spec.block_size,
            "yaqa": bool(module.yaqa),
            "yaqa_seed": int(module.yaqa_seed),
        }
    elif quant_type == "mdbf":
        options = module.checkpoint_options()
    elif quant_type == "kronq":
        options = {
            "rotation": getattr(module, "rotation", "hadamard"),
        }
    elif quant_type == "recast":
        options = {"recast_mode": module.recast_mode}
    elif quant_type == "owq":
        options = {
            "weak_columns": int(getattr(module, "weak_columns", 0)),
            "layout_version": getattr(module, "layout_version", "owq-v1"),
        }
    elif quant_type == "mixllm":
        options = {
            "group_size": int(getattr(module, "group_size", 128)),
            "layout_version": getattr(module, "layout_version", "mixllm-v1"),
        }
    elif quant_type == "quik":
        options = {
            "kept_columns": int(getattr(module, "kept_columns", 0)),
            "activation_bits": int(getattr(module, "activation_bits", 16)),
            "layout_version": getattr(module, "layout_version", "quik-v1"),
        }
    elif quant_type == "rptq":
        options = {
            "activation_bits": int(module.activation_bits),
            "activation_dynamic": bool(module.activation_dynamic),
            "clusters": int(module.clusters),
        }
    elif quant_type == "aqlm":
        options = {
            "num_codebooks": module.num_codebooks,
            "nbits_per_codebook": module.nbits_per_codebook,
            "in_group_size": module.in_group_size,
            "out_group_size": module.out_group_size,
            "layout_version": getattr(
                module, "layout_version", AQLM_CODE_LAYOUT_SIGNED
            ),
        }
    elif quant_type == "gptvq":
        options = {
            "vector_size": module.vector_size,
            "index_bits": module.index_bits,
            "group_columns": module.group_columns,
            "group_rows": module.group_rows,
        }
    elif quant_type == "aaac":
        options = {
            "selection_group_size": module.selection_group_size,
            "scale_type": module.scale_type,
            "layout_version": module.layout_version,
        }
    elif quant_type == "duquant":
        rotation_groups = getattr(module, "rotation_groups", None)
        if rotation_groups is None:
            rotations = getattr(module, "dq_rotations", None)
            rotation_groups = int(rotations.shape[0]) if rotations is not None else 0
        options = {
            "activation_bits": int(module.activation_bits),
            "block_size": int(module.block_size),
            "shared_rotation": bool(module.shared_rotation),
            "clip_ratio_activation": float(module.clip_ratio_activation),
            "layout_version": module.layout_version,
            "rotation_groups": int(rotation_groups),
        }
    elif quant_type == "affinequant":
        options = {
            "layout_version": module.layout_version,
            "use_matrix": module.use_matrix,
        }
    if quant_type == "qqq":
        kind = "qqq"
    if quant_type == "macaq":
        kind = "macaq"
        options = {
            key: getattr(module, key)
            for key in (
                "block_size",
                "had_block",
                "activation_precision",
                "pre_mode",
                "pre_alpha",
                "rotation",
                "rounding",
            )
        }

    return ModuleConstructorConfig(
        bits=getattr(module, "bits", config.runtime_bits),
        group_size=getattr(module, "group_size", config.group_size),
        desc_act=getattr(module, "desc_act", config.desc_act),
        sym=getattr(module, "sym", config.sym),
        pack_dtype=getattr(module, "pack_dtype", config.pack_dtype),
        format=module_format,
        options=tuple(options.items()),
        kind=kind,
    )
