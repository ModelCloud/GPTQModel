# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import difflib
import hashlib
import json
import math
import os.path
import re
import tempfile
import threading
import weakref
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from enum import Enum
from functools import total_ordering
from os.path import join
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple, Union, get_args, get_type_hints

import pcre
import torch
from packaging import version

from .._quant_methods import (
    GGUF_EXPORT_QUANT_METHOD,
    LEGACY_FP8_QUANT_METHOD,
    LEGACY_PARO_QUANT_METHOD,
    SINQ_EXPORT_QUANT_METHOD,
)
from ..adapter.adapter import Lora, normalize_adapter
from ..exllamav3.trellis import EXL3_CODEBOOK_MARKERS, HALF_RATES, Q4NX_RATES, R4NX_RATES
from ..utils.backend_config import RuntimeConfig
from ..utils.hf import resolve_checkpoint_subfolder
from ..utils.kernel import KernelConfig, resolve_kernel_config
from ..utils.logger import setup_logger
from ..utils.p2p import P2PConfig
from ..utils.vptq import vptq_index_bits
from .cptc import CPTCSpec
from .gsq_training_config import GSQTrainingConfig


log = setup_logger()


class _SharedTemporaryDirectory:
    """Share one TemporaryDirectory handle across copied config objects."""

    def __init__(self, *, prefix: str):
        self._temp_dir = tempfile.TemporaryDirectory(prefix=prefix)

    @property
    def name(self) -> str:
        return self._temp_dir.name

    def cleanup(self) -> None:
        self._temp_dir.cleanup()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self


def _create_temp_offload_dir() -> _SharedTemporaryDirectory:
    return _SharedTemporaryDirectory(prefix="gptqmodel_")

_DECODER_TARGET_DTYPE_MAP = {
    "float16": torch.float16,
    "half": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}

BITS_FIELD_CODE = "bits"
GROUP_SIZE_FIELD_CODE = "group_size"
FORMAT_FIELD_CODE = "format"
SYMMETRIC_FIELD_CODE = "sym"
# Deprecated JSON alias retained for backward compatibility.
FORMAT_FIELD_CHECKPOINT = "checkpoint_format"
# Hard-deprecated legacy alias. Presence should fail fast.
FORMAT_FIELD_COMPAT_MARLIN = "is_marlin_format"
# Canonical method field; `quant_method` is a deprecated JSON alias.
METHOD_FIELD_CODE = "method"
QUANT_METHOD_FIELD = "quant_method"
PACK_DTYPE_FIELD = "pack_dtype"
QUANT_CONFIG_FILENAME = "quantize_config.json"
QUANT_CONFIG_FILENAME_COMPAT = [QUANT_CONFIG_FILENAME, "quant_config.json", "config.json"]
# This is AwqBackendPackingMethod, not the GPT-QModel backend enum.
# It's used to distinguish between quantization by llm-awq and autoawq; llm-awq actually uses GEMV_FAST for packing.
AWQ_PACKING_BACKEND_FIELD = "backend"

MIN_VERSION_WITH_V2 = "0.9.0"

# #2763 (first released in 7.0.0) made the INT3 v1 qzero conversion shift each
# logical field. Earlier GPT-QModel releases applied swapped per-word constants
# before serialization, so their v1 INT3 checkpoints are not canonical on disk
# and need a one-time correction when loaded (#6375).
FIRST_VERSION_WITH_CANONICAL_INT3_QZEROS = "7.0.0"

META_FIELD = "meta"
# quantizer is the tool that did the quantization
META_FIELD_QUANTIZER = "quantizer"

META_QUANTIZER_GPTQMODEL = "gptqmodel"

META_FIELD_URI = "uri"
META_VALUE_URI = "https://github.com/modelcloud/gptqmodel"

META_FIELD_DAMP_PERCENT = "damp_percent"
META_FIELD_DAMP_AUTO_INCREMENT = "damp_auto_increment"

META_FIELD_STATIC_GROUPS = "static_groups"
META_FIELD_TRUE_SEQUENTIAL = "true_sequential"

META_FIELD_MSE = "mse"
META_FIELD_ACT_GROUP_AWARE = "act_group_aware"

# Provenance of `CalibrationConfig(exclude_attention_sinks=True)`. Written
# only when the option was on, so a default run's config stays byte-identical.
META_FIELD_CALIBRATION_EXCLUDE_ATTENTION_SINKS = "calibration_exclude_attention_sinks"

META_FIELD_GPTAQ_ENABLED = "gptaq"

META_FIELD_FOEM_ENABLED = "foem"

# G2PTQ is a GPTQ-family solver, so it is recorded in `meta` rather than
# as a separate METHOD.
META_FIELD_G2PTQ_ENABLED = "g2ptq"
META_FIELD_JOINTQ_ENABLED = "jointq"

# GPTQModel <= 5.4.x stored the GPTAQ switch as a bare boolean in `meta.gptaq`
# and kept its coefficient/device in these sibling keys. 5.x replaced the
# boolean with the `GPTAQConfig` object, so readers must still understand the
# legacy shape or every 5.4.x checkpoint fails to load.
META_FIELD_GPTAQ_ALPHA = "gptaq_alpha"
META_FIELD_GPTAQ_MEMORY_DEVICE = "gptaq_memory_device"

ADAPTER_FIELD = "adapter"

# saved formats
class FORMAT(str, Enum):
    """Checkpoint and runtime tensor layout identifiers."""

    GPTQ = "gptq"
    # v2 format fixed sym = False quantization
    GPTQ_V2 = "gptq_v2"
    # planar (split-plane, word-aligned high-plane) layout; distinct from the
    # continuous gptq/gptq_v2 layouts. Zeros use v2 semantics on disk.
    GPTQ_P = "gptq_p"
    GGUF = "gguf"
    FP8 = "fp8"
    BITSANDBYTES = "bitsandbytes"
    MARLIN = "marlin"
    BITBLAS = "bitblas"
    QQQ = "qqq"
    EXL3 = "exl3"
    VPTQ = "vptq"
    NF12 = "nf12"
    CPTC = "cptc"
    # SINQ's native GPT-QModel layout: GPTQ-style qweight/qzeros/scales plus
    # a per-input-channel `sinq_scale` buffer. Distinct from the official
    # Transformers SINQ layout (`W_q` + `meta`).
    SINQ = "sinq"
    # Tenstorrent native block-float: one shared exponent per 16-value block
    # plus packed mantissa codes. Not a GPTQ layout, so it gets its own code.
    TT_BLOCKFLOAT = "tt_blockfloat"

    GEMM = "gemm"
    GEMV = "gemv"
    GEMV_FAST = "gemv_fast"
    LLM_AWQ = "llm-awq"
    PARO = "paro"
    # MACaQ's MXFP4 checkpoint stores nibble-packed E2M1 and E8M0 scales
    # plus its activation transforms (block-Hadamard `BH`, D1 `pre_scale`).
    MXFP4_MACAQ = "mxfp4_macaq"
    # Plain OCP MXFP4: nibble-packed E2M1 and E8M0 scales only. MACaQ writes
    # it for `rotation="none"` with `pre_mode="none"`.
    MXFP4 = "mxfp4"
    # NVIDIA NVFP4 weight-only layout: nibble-packed E2M1, one E4M3 code per
    # 16-value block, and a per-tensor FP32 multiplier. GPT-QModel stores
    # the E4M3 codes as unsigned bytes in `weight_scale`.
    NVFP4 = "nvfp4"


class AutoDtypeCast(str, Enum):
    """Storage policy for source weights used during quantization forwards."""

    OFF = "off"
    AUTO_NF12 = "auto_nf12"


# quant methods
class METHOD(str, Enum):
    """Supported quantization algorithms exposed by config payloads."""

    GPTQ = "gptq"
    # ADMM-Q: an ADMM split between the continuous Hessian-weighted update and
    # the discrete grid projection. It exports the ordinary GPTQ packing.
    ADMMQ = "admmq"
    # OSTQuant: a calibration-time orthogonal/scaling transformation stage
    # applied before the ordinary GPTQ weight solve. It exports GPTQ packing.
    OSTQUANT = "ostquant"
    GGUF = "gguf"
    FP8 = "fp8"
    BITSANDBYTES = "bitsandbytes"
    QQQ = "qqq"
    AWQ = "awq"
    EXL3 = "exl3"
    PARO = "paro"
    VPTQ = "vptq"
    MACAQ = "macaq"
    # NVFP4 weight-only: GPTQ's sequential error-feedback solve with
    # Schur-Replay block-scale selection (arXiv:2609.36654).
    NVFP4 = "nvfp4"
    NF12 = "nf12"
    CPTC = "cptc"
    # Sinkhorn-normalized, calibration-free weight-only quantization. The
    # native checkpoint reuses GPTQ packing and adds `sinq_scale`.
    SINQ = "sinq"
    # Tenstorrent native block-float weights (`bf4_b` / `bf8_b`).
    TT_BLOCKFLOAT = "tt-blockfloat"


#: Methods whose weight encoder consumes a host-resident (CPU) source.
#:
#: GGUF and BitsAndBytes encode on the host, so their dense source never needs
#: the accelerator: staging it there first copies the whole layer down and back
#: for nothing (#5757). NF12 does have a native accelerator encoder, but it
#: stages an eligible host source itself, so the looper must not stage the layer
#: first either. Every other method quantizes on the accelerator.
CPU_BACKED_ENCODER_METHODS: frozenset = frozenset(
    {METHOD.GGUF, METHOD.BITSANDBYTES, METHOD.NF12}
)


def encoder_stages_on_host(qcfg: Any) -> bool:
    """Report whether ``qcfg``'s weight encoder consumes a host-resident source.

    Accepts any config-like object, including the lightweight stubs that tests
    and adapters pass around, so staging decisions never assume the full
    :class:`BaseQuantizeConfig` surface.
    """

    method = getattr(qcfg, "method", None)
    if method is None:
        return False
    # A stub may carry `METHOD` itself, a plain string, or a `SimpleNamespace`
    # `value` attribute; the last one is unhashable, so a direct set membership
    # test raises instead of reporting the staging decision.
    try:
        method = _normalize_quant_method(getattr(method, "value", method))
    except ValueError:
        return False
    return method in CPU_BACKED_ENCODER_METHODS


# Bit widths each method's packer and kernels can actually realize.
METHOD_SUPPORTED_BITS: Dict[METHOD, Tuple[int | float, ...]] = {
    # GPTQ/RTN pack 2-8 bit weights (5/6/7 use the planar layout).
    METHOD.GPTQ: (2, 3, 4, 5, 6, 7, 8),
    # ADMM-Q is a GPTQ-family solver: it shares the same grids and packing.
    # Pure weight-only 2-bit is not a usable quality point, so it is rejected
    # instead of being advertised as supported (see docs/admmq.md).
    METHOD.ADMMQ: (3, 4, 5, 6, 7, 8),
    # OSTQuant is a GPTQ-family pre-transform: it produces the same packed
    # tensors. Pure weight-only 2-bit is not a usable quality point, so it is
    # rejected like ADMM-Q instead of being advertised.
    METHOD.OSTQUANT: (3, 4, 5, 6, 7, 8),
    # AWQ native GEMM/GEMV kernels require 4 bits.
    # RCO also allocates 2- and 3-bit modules, which only the portable torch
    # kernel (`AwqTorchLinear`, 2-8 bits) can pack and run. Request GEMM plus
    # AWQ_TORCH; the AWQ processor also selects it for non-4-bit GEMM modules.
    METHOD.AWQ: (2, 3, 4, 8),
    # QQQ and Paro kernels are 4-bit only.
    METHOD.QQQ: (4,),
    METHOD.PARO: (4,),
    # FP8 is a fixed 8-bit storage format.
    METHOD.FP8: (8,),
    METHOD.BITSANDBYTES: (4, 8),
    # Half-bit EXL3 rates use the alternating-width mul1 trellis.
    METHOD.EXL3: tuple(sorted((*range(1, 9), *HALF_RATES))),
    # GGUF subtypes cover q1/q2/q3/q4/q5/q6/q8 in the C++ and torch kernels.
    METHOD.GGUF: (1, 2, 3, 4, 5, 6, 8),
    # VPTQ's nominal bpw label is derived from codebook sizes and clamped to
    # 1-8; the vector codebooks can realize any integer width in that range.
    METHOD.VPTQ: (1, 2, 3, 4, 5, 6, 7, 8),
    # MACaQ packs OCP MXFP4: E2M1 values plus one E8M0 scale per 32 values.
    METHOD.MACAQ: (4,),
    # NVFP4 packs E2M1 values plus one E4M3 scale per 16 values.
    METHOD.NVFP4: (4,),
    # NF12 is a lossless 12-bit encoding of BF16. The width is fixed by the
    # format, so 12 is the only valid request.
    METHOD.NF12: (12,),
    METHOD.CPTC: (1, 2, 3, 4, 5, 6),
    # SINQ is bit-width agnostic; the native kernel reuses the GPTQ packer
    # and Torch decoder. 5/6-bit use the planar layout and are not exposed
    # by this first version.
    METHOD.SINQ: (2, 3, 4, 8),
    # TT block-float stores a fixed mantissa width per element: `bf4_b`
    # keeps 2 mantissa bits, `bf8_b` keeps 6. Those are the only two
    # widths the hardware has a storage format for.
    METHOD.TT_BLOCKFLOAT: (4, 8),
}


class VramStrategy(str, Enum):
    """Placement strategies shared by dense and MoE device pools."""

    EXCLUSIVE = "exclusive"
    BALANCED = "balanced"


class QuantizeEmbed(str, Enum):
    INPUT = "input"
    OUTPUT = "output"
    BOTH = "both"


def _normalize_embed_quant_mode(value: Any) -> QuantizeEmbed:
    """Coerce ``embed_quant_mode`` to ``QuantizeEmbed`` or reject it (#5124).

    A misspelled mode matches none of the consumer branches in
    ``module_looper``/``stage_layer``/``weight_only_looper``, so a run replays
    every layer, quantizes nothing and still returns a normal result. ``None``
    reaches the layer planner and fails there with an unrelated missing-module
    error. Both are rejected here instead.
    """

    try:
        return QuantizeEmbed(value)
    except (TypeError, ValueError):
        valid = ", ".join(repr(mode.value) for mode in QuantizeEmbed)
        raise ValueError(
            f"QuantizeEmbedConfig: `embed_quant_mode` must be one of {valid} "
            f"(a QuantizeEmbed value), got {value!r}."
        ) from None


@dataclass
class QuantizeEmbedConfig:
    """Embedding endpoints ``quantize()``/``requantize()`` should quantize."""

    embed_quant_mode: QuantizeEmbed = QuantizeEmbed.OUTPUT
    embed_only: bool = True

    def __post_init__(self):
        # `QuantizeEmbed("inptu")` would raise only where it is consumed; the
        # consumers instead compare with `in (QuantizeEmbed.INPUT, ...)`, so a
        # misspelled value silently matched nothing. Coerce (and reject) here.
        self.embed_quant_mode = _normalize_embed_quant_mode(self.embed_quant_mode)
        # `embed_only="False"` is truthy and behaves as True; #4668 made that
        # coercion an error for every QuantizeConfig bool field.
        _require_bool_value(type(self).__name__, "embed_only", self.embed_only)

    def validate(self) -> "QuantizeEmbedConfig":
        """Re-validate a passed instance; entry points call this before any work."""

        self.__post_init__()
        return self


from ..utils.calibration import AUTO_BATCH_SIZE


CALIBRATION_SORT_ORDERS = ("asc", "desc", "shuffle")


def _require_optional_positive_int(name: str, value: Any) -> None:
    if value is None:
        return
    if type(value) is not int:
        raise TypeError(f"CalibrationConfig.{name} must be an int or None, got {type(value).__name__}.")
    if value <= 0:
        raise ValueError(f"CalibrationConfig.{name} must be positive, got {value}.")


@dataclass(frozen=True)
class CalibrationConfig:
    """Calibration data and preparation policy for ``quantize()``/``requantize()``.

    One object owns every calibration choice of a run: the samples, how they
    are concatenated, sorted, filtered and batched, which token rows feed the
    calibration statistics, and the optional EoRA adapter samples. The same
    class is consumed by every looper processor.
    """

    # Calibration samples: strings, token-id lists, ``{"input_ids", ...}``
    # rows, a Hugging Face dataset, a DataFrame, or an iterable of those.
    dataset: Any = None
    # Concatenate samples into fixed-length rows of this many tokens.
    concat_size: Optional[int] = None
    # Sample order before batching: "asc", "desc", "shuffle", or ``None``
    # to keep the input order.
    sort: Optional[str] = "desc"
    # ``int`` or ``"auto"``: auto picks the largest power-of-two batch that fits
    # the device (measured: 3.9-5x faster calibration on a 0.5B model, with
    # batch-to-batch quality differences inside corpus noise).
    batch_size: Union[int, str] = 1
    # Rows with this many or fewer non-padding tokens are dropped.
    min_length: int = 10
    # Text inserted between samples joined by ``concat_size``.
    concat_separator: Optional[str] = None
    # Drop attention-sink tokens (every attended BOS token: the leading one
    # and each document-boundary BOS of concatenated calibration) from every
    # calibration statistic (issue #4393). Tokenizers without a BOS token have
    # no sink to drop, so nothing changes for them (issue #4459). The tokens
    # still run through the forward, so later tokens keep attending to them;
    # only the per-token rows each processor accumulates (Hessians, AWQ
    # features, sample counts) skip them. Applied once, by
    # ``LoopProcessor.calibration_keep_mask``.
    #
    # ``None`` (default) defers to the model definition: off for every model
    # unless its definition opts in for the quantization method (Llama + GPTQ,
    # issue #6498). ``True`` / ``False`` always win over the model default.
    exclude_attention_sinks: Optional[bool] = None
    # EoRA adapter samples, prepared with this same policy. ``None`` reuses
    # ``dataset``. Only valid with a ``Lora`` adapter.
    adapter_dataset: Any = None
    # The model's dataset preparer, bound by ``quantize()`` through ``bind()``.
    # It is not a constructor argument: preparation belongs to the model.
    prepare_dataset: Optional[Any] = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        for name in ("dataset", "adapter_dataset"):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)):
                raise TypeError(
                    f"CalibrationConfig.{name} must be an iterable of samples, not a single "
                    f"{type(value).__name__}."
                )
            if isinstance(value, CalibrationConfig):
                raise TypeError(f"CalibrationConfig.{name} must hold samples, not a CalibrationConfig.")
        _require_optional_positive_int("concat_size", self.concat_size)
        if self.sort is not None and self.sort not in CALIBRATION_SORT_ORDERS:
            raise ValueError(
                f"CalibrationConfig.sort must be one of {CALIBRATION_SORT_ORDERS} or None, got {self.sort!r}."
            )
        if isinstance(self.batch_size, str) and self.batch_size == AUTO_BATCH_SIZE:
            pass
        elif type(self.batch_size) is not int:
            raise TypeError(
                "CalibrationConfig.batch_size must be an int or "
                f"{AUTO_BATCH_SIZE!r}, got {type(self.batch_size).__name__}."
            )
        elif self.batch_size <= 0:
            raise ValueError(f"CalibrationConfig.batch_size must be positive, got {self.batch_size}.")
        if type(self.min_length) is not int:
            raise TypeError(f"CalibrationConfig.min_length must be an int, got {type(self.min_length).__name__}.")
        if self.min_length < 0:
            raise ValueError(f"CalibrationConfig.min_length must be non-negative, got {self.min_length}.")
        if self.concat_separator is not None and not isinstance(self.concat_separator, str):
            raise TypeError(
                "CalibrationConfig.concat_separator must be a str or None, "
                f"got {type(self.concat_separator).__name__}."
            )
        # Strict, like `QuantizeConfig._validate_bool_fields` (#4668):
        # `bool("False")` would silently turn the option on.
        if self.exclude_attention_sinks is not None and not isinstance(self.exclude_attention_sinks, bool):
            raise TypeError(
                "CalibrationConfig.exclude_attention_sinks must be a bool or None, "
                f"got {type(self.exclude_attention_sinks).__name__} ({self.exclude_attention_sinks!r})."
            )

    def bind(self, prepare_dataset, **changes) -> "CalibrationConfig":
        """Return a validated copy with ``changes`` that prepares data with ``prepare_dataset``.

        ``prepare_dataset`` follows ``BaseQModel.prepare_dataset``'s keyword
        contract. ``quantize()`` binds the model's preparer; tests bind a stub.
        """

        if not callable(prepare_dataset):
            raise TypeError("CalibrationConfig.bind() requires a callable prepare_dataset.")
        bound = replace(self, **changes)
        object.__setattr__(bound, "prepare_dataset", prepare_dataset)
        return bound


class NormType(str, Enum):
    """Normalization families eligible for post-quantization tuning.

    ``RMSNORM`` covers mean-free normalization with a gain (Llama/Qwen style),
    including Gemma-style ``1 + weight`` gains. ``LAYERNORM`` covers
    mean-centered normalization with an optional bias.
    """

    RMSNORM = "rmsnorm"
    LAYERNORM = "layernorm"


def normalize_norm_types(types: Any) -> Tuple[NormType, ...]:
    """Coerce a ``NormType``/string iterable into a validated, deduplicated tuple."""
    if types is None:
        return (NormType.RMSNORM,)
    if isinstance(types, (NormType, str)):
        types = (types,)
    normalized = []
    for entry in types:
        try:
            norm_type = entry if isinstance(entry, NormType) else NormType(entry)
        except ValueError as exc:
            supported = ", ".join(f"`{member.value}`" for member in NormType)
            raise ValueError(f"Unsupported norm type `{entry}`. Supported types: {supported}.") from exc
        if norm_type not in normalized:
            normalized.append(norm_type)
    if not normalized:
        raise ValueError("`types` must name at least one norm type.")
    return tuple(normalized)


@dataclass
class NormConfig:
    """Post-quantization normalization tuning target for ``requantize()``.

    Only the parameters of modules tagged ``:norm`` in the
    model definition, plus ``pre_lm_head_norm_module``, are trained by
    distilling the next-token distribution of an unquantized ``teacher``.
    Packed quantized tensors are never modified. ``types`` selects the
    normalization families to tune and defaults to RMSNorm.
    """

    # Unquantized reference model: a local path / HF id, or an already loaded module.
    teacher: Any = None
    # Normalization families to tune: `NormType` members or their string values.
    types: Tuple[NormType, ...] = (NormType.RMSNORM,)
    steps: int = 400
    lr: float = 1e-3
    # Strength of the L2 pull of each parameter toward its quantized-checkpoint
    # value, measured relative to that parameter's mean absolute effective value.
    reg: float = 1e-3
    seed: int = 0
    # Tagged module names ending with any of these suffixes are left untouched.
    skip: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.teacher is None:
            raise ValueError("NormConfig requires an unquantized `teacher` model or path.")
        self.types = normalize_norm_types(self.types)
        if self.steps <= 0:
            raise ValueError("NormConfig.steps must be positive.")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("NormConfig.lr must be finite and positive.")
        if not math.isfinite(self.reg) or self.reg < 0:
            raise ValueError("NormConfig.reg must be finite and non-negative.")
        self.skip = tuple(self.skip)


class FallbackStrategy(str, Enum):
    """
    +-----------+----------------------+---------------------------+------------------------------+
    | strategy  | center               | scale                     | strengths / weaknesses       |
    +-----------+----------------------+---------------------------+------------------------------+
    | rtn       | min/max (quantizer)  | min/max (quantizer)        | simple, but outlier-driven   |
    | midpoint  | (min+max)/2          | (max-min)                  | symmetric, outlier-sensitive |
    | mean      | mean(w)              | 2*max(|w-mean|)            | stable for symmetric data    |
    | median    | median(w)            | 2*max(|w-median|)          | robust center vs outliers    |
    | stdclip   | mean(w)              | 2*sigma*std                | tames tails, may clip signal |
    +-----------+----------------------+---------------------------+------------------------------+
    """
    RTN = "rtn" # round to nearest
    MIDPOINT = "midpoint"
    MEAN = "mean"
    MEDIAN = "median"
    STDCLIP = "stdclip"


class WeightOnlyMethod(str, Enum):
    """Weight-only quantization backends available to fallback flows."""

    RTN = "rtn"
    SINQ = "sinq"
    GGUF = "gguf"
    FP8 = "fp8"
    BITSANDBYTES = "bitsandbytes"
    NVFP4 = "nvfp4"


class PreProcessorCode(str, Enum):
    """Identifiers for preprocessing passes that run before quantization."""

    SMOOTHER = "smoother"
    AUTO_MODULE_DECODER = "auto_module_decoder"
    TENSOR_PARALLEL_PADDER = "tensor_parallel_padder"


_GGUF_BITS_ALIAS_INFO = {
    "q1_0": {"bits": 1, "version": "q", "variant": "0", "quality": None},
    "q1_0_g128": {"bits": 1, "version": "q", "variant": "0", "quality": "g128"},
    "q2_0": {"bits": 2, "version": "q", "variant": "0", "quality": None},
    "q4_0": {"bits": 4, "version": "q", "variant": "0", "quality": None},
    "q4_1": {"bits": 4, "version": "q", "variant": "1", "quality": None},
    "q5_0": {"bits": 5, "version": "q", "variant": "0", "quality": None},
    "q5_1": {"bits": 5, "version": "q", "variant": "1", "quality": None},
    "q8_0": {"bits": 8, "version": "q", "variant": "0", "quality": None},
    "q8_1": {"bits": 8, "version": "q", "variant": "1", "quality": None},
    "q2_k": {"bits": 2, "version": "q", "variant": "k", "quality": None},
    "q2_k_s": {"bits": 2, "version": "q", "variant": "k", "quality": "s"},
    "q2_k_m": {"bits": 2, "version": "q", "variant": "k", "quality": "m"},
    "q3_k": {"bits": 3, "version": "q", "variant": "k", "quality": None},
    "q3_k_s": {"bits": 3, "version": "q", "variant": "k", "quality": "s"},
    "q3_k_m": {"bits": 3, "version": "q", "variant": "k", "quality": "m"},
    "q3_k_l": {"bits": 3, "version": "q", "variant": "k", "quality": "l"},
    "q4_k": {"bits": 4, "version": "q", "variant": "k", "quality": None},
    "q4_k_s": {"bits": 4, "version": "q", "variant": "k", "quality": "s"},
    "q4_k_m": {"bits": 4, "version": "q", "variant": "k", "quality": "m"},
    "q5_k": {"bits": 5, "version": "q", "variant": "k", "quality": None},
    "q5_k_s": {"bits": 5, "version": "q", "variant": "k", "quality": "s"},
    "q5_k_m": {"bits": 5, "version": "q", "variant": "k", "quality": "m"},
    "q6_k": {"bits": 6, "version": "q", "variant": "k", "quality": None},
    "q8_k": {"bits": 8, "version": "q", "variant": "k", "quality": None},
    "iq1_s": {"bits": 1, "version": "iq", "variant": "s", "quality": None},
    "iq1_m": {"bits": 1, "version": "iq", "variant": "m", "quality": None},
    "iq2_xxs": {"bits": 2, "version": "iq", "variant": "xxs", "quality": None},
    "iq2_xs": {"bits": 2, "version": "iq", "variant": "xs", "quality": None},
    "iq2_s": {"bits": 2, "version": "iq", "variant": "s", "quality": None},
    "iq3_xxs": {"bits": 3, "version": "iq", "variant": "xxs", "quality": None},
    "iq3_s": {"bits": 3, "version": "iq", "variant": "s", "quality": None},
    "iq4_nl": {"bits": 4, "version": "iq", "variant": "nl", "quality": None},
    "iq4_xs": {"bits": 4, "version": "iq", "variant": "xs", "quality": None},
    "tq1_0": {"bits": 1, "version": "tq", "variant": "0", "quality": None},
    "tq2_0": {"bits": 2, "version": "tq", "variant": "0", "quality": None},
    # Microscaling formats embed their width in the name (variant == "").
    "mxfp4": {"bits": 4, "version": "mxfp", "variant": "", "quality": None},
    "nvfp4": {"bits": 4, "version": "nvfp", "variant": "", "quality": None},
}
_GGUF_DEFAULT_BITS_ALIAS_BY_WIDTH = {
    1: "q1_0",
    2: "q2_0",
    3: "q3_k",
    4: "q4_0",
    5: "q5_k_m",
    6: "q6_k",
    8: "q8_0",
}
_GGUF_APPROX_BITS_PER_WEIGHT_BY_ALIAS = {
    "q1_0": 1.125,
    "q1_0_g128": 1.125,
    "q2_0": 2.25,
    "q4_0": 4.5,
    "q4_1": 5.0,
    "q5_0": 5.5,
    "q5_1": 6.0,
    "q8_0": 8.5,
    "q8_1": 9.0,
    "q2_k": 2.625,
    "q2_k_s": 2.625,
    "q2_k_m": 2.625,
    "q3_k": 3.4375,
    "q3_k_s": 3.4375,
    "q3_k_m": 3.4375,
    "q3_k_l": 3.4375,
    "q4_k": 4.5,
    "q4_k_s": 4.5,
    "q4_k_m": 4.5,
    "q5_k": 5.5,
    # `q5_k_s` is stored as uniform Q5_K, whose blocks are 5.5 bpw.
    "q5_k_s": 5.5,
    "q5_k_m": 5.5,
    "q6_k": 6.0,
    "q8_k": 9.125,
    "iq1_s": 1.5625,
    "iq1_m": 1.75,
    "iq2_xxs": 2.0625,
    "iq2_xs": 2.3125,
    "iq2_s": 2.5625,
    "iq3_xxs": 3.0625,
    "iq3_s": 3.4375,
    "iq4_nl": 4.5,
    "iq4_xs": 4.25,
    "tq1_0": 1.6875,
    "tq2_0": 2.0625,
    "mxfp4": 4.25,
    "nvfp4": 4.5,
}


@total_ordering
class BaseComplexBits(ABC):
    """Comparable bit-spec base class for non-scalar bit encodings."""

    @classmethod
    @abstractmethod
    def from_string(cls, value: str) -> "BaseComplexBits":
        """Parse a serialized bit specification into an instance."""

        raise NotImplementedError

    @abstractmethod
    def to_string(self) -> str:
        """Serialize the bit specification into its canonical string form."""

        raise NotImplementedError

    @property
    def width(self) -> int:
        """Return the integer width represented by this bit encoding."""

        return self.bits

    @property
    def name(self) -> str:
        """Return the canonical string name for this bit encoding."""

        return self.to_string()

    def _coerce_bits(self, other: Any) -> Any:
        """Convert compatible operands into raw bit widths for arithmetic."""

        if isinstance(other, BaseComplexBits):
            return other.bits
        if isinstance(other, int):
            return other
        if isinstance(other, str) and other.strip().isdigit():
            return int(other.strip())
        return NotImplemented

    def __str__(self) -> str:
        """Render the canonical string form for logging and serialization."""

        return self.to_string()

    def __hash__(self) -> int:
        """Hash bit encodings by their integer width."""

        return hash(self.bits)

    def __int__(self) -> int:
        """Expose the bit width as an integer."""

        return self.bits

    def __index__(self) -> int:
        """Allow the bit width to participate in index-style conversions."""

        return self.bits

    def __float__(self) -> float:
        """Expose the bit width as a float."""

        return float(self.bits)

    def __eq__(self, other: Any) -> bool:
        """Compare complex bit encodings against strings, ints, or peers."""

        if isinstance(other, BaseComplexBits):
            return self.to_string() == other.to_string()
        if isinstance(other, int):
            return self.bits == other
        if isinstance(other, str):
            normalized = other.strip().lower().replace("-", "_")
            if normalized.isdigit():
                return self.bits == int(normalized)
            return self.to_string() == normalized
        return False

    def __lt__(self, other: Any) -> bool:
        """Order bit encodings by their effective width."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self.bits < coerced

    def __add__(self, other: Any) -> int:
        """Add the effective bit width to another scalar-like operand."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self.bits + coerced

    def __radd__(self, other: Any) -> int:
        """Support right-hand addition with scalar-like operands."""

        return self.__add__(other)

    def __sub__(self, other: Any) -> int:
        """Subtract another scalar-like operand from this bit width."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self.bits - coerced

    def __rsub__(self, other: Any) -> int:
        """Support right-hand subtraction against this bit width."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return coerced - self.bits

    def __mul__(self, other: Any) -> int:
        """Multiply the bit width by another scalar-like operand."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self.bits * coerced

    def __rmul__(self, other: Any) -> int:
        """Support right-hand multiplication with scalar-like operands."""

        return self.__mul__(other)

    def __floordiv__(self, other: Any) -> int:
        """Floor-divide the bit width by another scalar-like operand."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self.bits // coerced

    def __rfloordiv__(self, other: Any) -> int:
        """Support right-hand floor division against this bit width."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return coerced // self.bits

    def __truediv__(self, other: Any) -> float:
        """True-divide the bit width by another scalar-like operand."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self.bits / coerced

    def __rtruediv__(self, other: Any) -> float:
        """Support right-hand true division against this bit width."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return coerced / self.bits

    def __mod__(self, other: Any) -> int:
        """Take the modulo of the bit width with another scalar-like operand."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self.bits % coerced

    def __rmod__(self, other: Any) -> int:
        """Support right-hand modulo against this bit width."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return coerced % self.bits

    def __pow__(self, other: Any) -> int:
        """Raise the bit width to another scalar-like operand."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self.bits ** coerced

    def __rpow__(self, other: Any) -> int:
        """Support right-hand exponentiation against this bit width."""

        coerced = self._coerce_bits(other)
        if coerced is NotImplemented:
            return NotImplemented
        return coerced ** self.bits


@dataclass(frozen=True, eq=False)
class GGUFBits(BaseComplexBits):
    """Structured GGUF bit specification with version and variant tags."""

    bits: int
    version: str
    variant: str
    quality: Optional[str] = None

    def __post_init__(self):
        """Validate the GGUF bit-spec components after construction."""

        if isinstance(self.bits, bool) or not isinstance(self.bits, int) or self.bits <= 0:
            raise ValueError("GGUFBits: `bits` must be a positive integer.")
        if self.version not in {"q", "iq", "tq", "mxfp", "nvfp"}:
            raise ValueError("GGUFBits: `version` must be one of `[q, iq, tq, mxfp, nvfp]`.")
        if self.variant not in {"", "0", "1", "k", "xxs", "xs", "s", "m", "nl"}:
            raise ValueError(
                "GGUFBits: `variant` must be one of `['', 0, 1, k, xxs, xs, s, m, nl]`."
            )
        if self.quality not in {None, "xs", "s", "m", "l", "g128"}:
            raise ValueError("GGUFBits: `quality` must be one of `[None, xs, s, m, l, g128]`.")

    @classmethod
    def from_string(cls, value: str) -> "GGUFBits":
        """Parse a GGUF alias such as ``q4_k_m`` into a typed bit spec."""

        normalized = str(value).strip().lower().replace("-", "_")
        info = _GGUF_BITS_ALIAS_INFO.get(normalized)
        if info is None:
            supported = ", ".join(sorted(_GGUF_BITS_ALIAS_INFO))
            raise ValueError(f"Unsupported GGUF bits `{value}`. Supported values: {supported}.")
        return cls(
            bits=info["bits"],
            version=info["version"],
            variant=info["variant"],
            quality=info["quality"],
        )

    def to_string(self) -> str:
        """Serialize this GGUF bit spec back to its alias form."""

        alias = f"{self.version}{self.bits}"
        if self.variant:
            alias = f"{alias}_{self.variant}"
        if self.quality is not None:
            alias = f"{alias}_{self.quality}"
        return alias

    @classmethod
    def from_alias(cls, value: str) -> "GGUFBits":
        """Backward-compatible alias parser for GGUF bit specs."""

        return cls.from_string(value)

    def serialize(self) -> str:
        """Return the canonical serialized form used in config payloads."""

        return self.to_string()

    def __repr__(self) -> str:
        """Return a debug-friendly constructor-style representation."""

        return f"GGUFBits({self.to_string()!r})"

    def to_public_format(self) -> str:
        """Return the GGUF public subtype string without the width prefix."""

        if not self.variant:
            # Width-in-name formats (mxfp4, nvfp4) cannot strip the bit width.
            return self.to_string()
        public_format = f"{self.version}_{self.variant}"
        if self.quality is not None:
            public_format = f"{public_format}_{self.quality}"
        return public_format


# Backward-compatible alias for the earlier wrapper-based refactor.
QuantBits = GGUFBits


_GGUF_PUBLIC_FORMAT_RE = pcre.compile(r"^(q|iq|tq)_(0|1|k|xxs|xs|s|m|nl)(?:_(xs|s|m|l|g128))?$")


def _gguf_public_format_from_bits(bits: GGUFBits) -> str:
    """Project a full GGUF bit spec into its public subtype token."""

    return bits.to_public_format()


def _normalize_gguf_public_format(value: Any) -> Optional[str]:
    """Normalize GGUF subtype aliases into their public format string."""

    if value is None:
        return None

    if isinstance(value, GGUFBits):
        return _gguf_public_format_from_bits(value)

    if isinstance(value, FORMAT):
        value = value.value

    normalized = str(value).strip().lower().replace("-", "_")
    if normalized in {"", FORMAT.GGUF.value}:
        return None
    if normalized in _GGUF_BITS_ALIAS_INFO:
        return _gguf_public_format_from_bits(GGUFBits.from_alias(normalized))
    if _GGUF_PUBLIC_FORMAT_RE.fullmatch(normalized):
        return normalized

    raise ValueError(
        "GGUFConfig: `format` must be a GGUF subtype like `q_0`, `q_k`, `q_k_s`, or `q_k_m`."
    )


def _gguf_bits_spec_from_format_value(value: Any) -> Optional[GGUFBits]:
    """Return the width-bearing spec when ``value`` names a full GGUF alias.

    A full subtype (``q8_0``, ``q4_k_m``, ``mxfp4``) carries its own bit width.
    Projecting it to the width-less public token before comparing it with an
    explicit ``bits`` discarded that width and let a conflict resolve to the
    wrong subtype. Callers use this helper to compare the requested widths
    first; width-less public tokens (``q_0``, ``q_k``) return ``None``.
    """

    if isinstance(value, GGUFBits):
        return value
    if isinstance(value, FORMAT):
        value = value.value
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower().replace("-", "_")
    if normalized in _GGUF_BITS_ALIAS_INFO:
        return GGUFBits.from_alias(normalized)
    return None


def _gguf_requested_value_label(value: Any) -> str:
    """Render a requested GGUF bits/format value for a rejection message."""

    if isinstance(value, GGUFBits):
        return value.to_string()
    if isinstance(value, FORMAT):
        return value.value
    return str(value)


def _default_gguf_public_format(bits: int) -> str:
    """Return the default GGUF subtype for a supported bit width."""

    alias = _GGUF_DEFAULT_BITS_ALIAS_BY_WIDTH.get(bits)
    if alias is None:
        raise ValueError(f"GGUFConfig: no default GGUF format exists for `{bits}`-bit quantization.")
    return _gguf_public_format_from_bits(GGUFBits.from_alias(alias))


def _gguf_bits_from_components(bits: int, public_format: str) -> GGUFBits:
    """Build a validated ``GGUFBits`` object from width and subtype parts."""

    if public_format in _GGUF_BITS_ALIAS_INFO:
        # Full-alias subtypes (e.g. ``mxfp4``, ``nvfp4``) do not fit the
        # ``version_variant[_quality]`` grammar; resolve them directly.
        bits_spec = GGUFBits.from_alias(public_format)
        if bits_spec.bits != bits:
            raise ValueError(
                f"Unsupported GGUF combination: bits={bits}, format={public_format}."
            )
        return bits_spec

    match = _GGUF_PUBLIC_FORMAT_RE.fullmatch(public_format)
    if match is None:
        raise ValueError(
            "GGUFConfig: `format` must be a GGUF subtype like `q_0`, `q_k`, `q_k_s`, `q_k_m`, "
            "`iq_xxs`, or `mxfp4`."
        )

    version_name, variant, quality = match.groups()
    bits_spec = GGUFBits(bits=bits, version=version_name, variant=variant, quality=quality)
    if bits_spec.to_string() not in _GGUF_BITS_ALIAS_INFO:
        raise ValueError(
            f"Unsupported GGUF combination: bits={bits}, format={public_format}."
        )
    return bits_spec


def _normalize_gguf_config(
    bits: Union[int, str, GGUFBits],
    format_value: Optional[Union[str, FORMAT, GGUFBits]],
) -> Tuple[int, str, GGUFBits]:
    """Resolve GGUF bits and format inputs into a consistent typed triple."""

    bits_spec_from_bits: Optional[GGUFBits] = None
    normalized_bits = bits

    if isinstance(bits, GGUFBits):
        bits_spec_from_bits = bits
        normalized_bits = bits.bits
    elif isinstance(bits, bool):
        raise ValueError(f"GGUFConfig: `bits` must be an integer bit width, not `{bits}`.")
    elif isinstance(bits, float):
        if not math.isfinite(bits):
            raise ValueError("GGUFConfig: `bits` must be finite.")
        if not bits.is_integer():
            raise ValueError(
                _fractional_bits_error(bits, field="bits", format_value=FORMAT.GGUF)
            )
        normalized_bits = int(bits)
    elif isinstance(bits, str):
        raw_bits = bits.strip().lower().replace("-", "_")
        try:
            numeric_bits = float(raw_bits)
        except ValueError:
            numeric_bits = None

        if numeric_bits is not None:
            if not math.isfinite(numeric_bits):
                raise ValueError("GGUFConfig: `bits` must be finite.")
            if not numeric_bits.is_integer():
                raise ValueError(
                    _fractional_bits_error(
                        numeric_bits, field="bits", format_value=FORMAT.GGUF
                    )
                )
            normalized_bits = int(numeric_bits)
        else:
            bits_spec_from_bits = GGUFBits.from_alias(raw_bits)
            normalized_bits = bits_spec_from_bits.bits
    elif not isinstance(bits, int):
        raise ValueError(
            f"GGUFConfig: `bits` must be an integer bit width, got `{bits!r}`."
        )

    normalized_bits = int(normalized_bits)
    valid_bit_widths = METHOD_SUPPORTED_BITS[METHOD.GGUF]
    if normalized_bits not in valid_bit_widths:
        raise ValueError(
            _unsupported_bits_error(
                normalized_bits,
                valid_bit_widths,
                method=METHOD.GGUF,
            )
        )

    # A full subtype such as ``q8_0`` names its own width. Compare it with the
    # explicit ``bits`` before projecting it to the width-less public token;
    # otherwise the projection erases the 8 and the subtype is rebuilt from the
    # conflicting width (issue #5106).
    format_bits_spec = _gguf_bits_spec_from_format_value(format_value)
    if format_bits_spec is not None and format_bits_spec.bits != normalized_bits:
        raise ValueError(
            "Unsupported GGUF combination: "
            f"bits={_gguf_requested_value_label(bits)}, "
            f"format={_gguf_requested_value_label(format_value)}."
        )

    normalized_format = _normalize_gguf_public_format(format_value)
    if normalized_format is None:
        if bits_spec_from_bits is not None:
            bits_spec = bits_spec_from_bits
            normalized_format = _gguf_public_format_from_bits(bits_spec)
        else:
            normalized_format = _default_gguf_public_format(normalized_bits)
            bits_spec = _gguf_bits_from_components(normalized_bits, normalized_format)
    else:
        bits_spec = _gguf_bits_from_components(normalized_bits, normalized_format)
        if bits_spec_from_bits is not None and bits_spec_from_bits != bits_spec:
            raise ValueError(
                "Unsupported GGUF combination: "
                f"bits={_gguf_requested_value_label(bits)}, "
                f"format={_gguf_requested_value_label(format_value)}."
            )

    return normalized_bits, normalized_format, bits_spec


_GGUF_K_QUALITY_ALIASES = frozenset({"s", "m", "l"})


def _gguf_bits_implies_format(bits: Any) -> bool:
    """Return True when a ``bits`` value already names a ggml subtype.

    A subtype such as ``q6_k`` fixes the ggml format on its own. Treating it as
    a bare width and inheriting the global subtype rejected valid recipes like
    ``Q4_K_M`` with a per-module ``Q6_K`` layer.
    """

    if isinstance(bits, GGUFBits):
        return True
    if isinstance(bits, str):
        try:
            float(bits.strip().lower().replace("-", "_"))
        except ValueError:
            return True
    return False


def _warn_gguf_quality_alias(bits_spec: GGUFBits) -> None:
    """Warn that `q*_k_s`/`q*_k_m`/`q*_k_l` store a uniform K-quant.

    llama.cpp's `_s`/`_m`/`_l` names select a per-tensor mixture (for example
    Q6_K for `attn_v`/`ffn_down` in the `use_more_bits` layers). GPT-QModel
    packs every tensor with the base K type, so the alias name overstates the
    saved checkpoint's quality.
    """

    if bits_spec.variant != "k" or bits_spec.quality not in _GGUF_K_QUALITY_ALIASES:
        return
    log.warn(
        "GGUFConfig: `%s` aliases to uniform `Q%d_K`; the llama.cpp per-tensor "
        "`_s`/`_m`/`_l` quality mixture is not implemented. The saved "
        "checkpoint is lower quality than its name implies.",
        bits_spec.to_string(),
        bits_spec.bits,
    )


def _fractional_bits_error(
    bits: float,
    *,
    field: str,
    format_value: Optional[FORMAT] = None,
) -> str:
    """Build the rejection message for a fractional bit width."""

    floored_width = max(1, int(math.floor(bits)))
    if format_value == FORMAT.EXL3:
        return (
            f"EXL3Config: `{field}={bits:g}` is not an integer trellis width. "
            "Use `EXL3Config` with `codebook='mul1'` for native 1.5, 2.5, or 3.5 bpw. "
            "Use per-module `dynamic` widths to target other mixed-rate averages."
        )
    return (
        f"QuantizeConfig: `{field}={bits:g}` is not an integer bit width. "
        "Quantization packs an integer number of bits per weight, so a fractional "
        f"width cannot be realised and would silently quantize at {floored_width} bits. "
        "Pass an integer `bits` and express a fractional average with per-module "
        "`dynamic` widths."
    )


def _unsupported_bits_error(
    bits: int,
    valid_bit_widths: Tuple[int, ...],
    *,
    field: str = "bits",
    method: Optional[METHOD] = None,
) -> str:
    """Build the rejection message for an out-of-range bit width."""

    scope = f" for method `{method.value}`" if method is not None else ""
    return (
        f"QuantizeConfig: `{field}={bits}` is not supported{scope}; "
        f"supported bit widths are `{list(valid_bit_widths)}`."
    )


def _normalize_quant_bits(
    bits: Union[int, float, str, GGUFBits],
    format_value: Optional[Union[str, FORMAT]] = None,
    *,
    field: str = "bits",
    valid_bit_widths: Optional[Tuple[int, ...]] = None,
    method: Optional[METHOD] = None,
) -> Union[int, GGUFBits]:
    """Normalize and validate a generic quant bit field.

    Bit widths are integers: every packed layout stores an integer number of
    bits per weight, so a fractional request cannot be realised. ``method``
    narrows the accepted widths to what that method's packer and kernels
    support; without it the generic 1-8 range is used.
    """

    if isinstance(format_value, str):
        format_value = _normalize_format(format_value)

    if valid_bit_widths is None:
        # 12 is NF12's lossless width. `quant_bits_width` reaches this helper
        # with no format or method hint, so the generic table has to admit it;
        # format- and method-specific callers pass their own table instead.
        valid_bit_widths = (*range(1, 9), 12)
    valid_bit_widths = tuple(int(width) for width in valid_bit_widths)

    if isinstance(bits, bool):
        raise ValueError(
            f"QuantizeConfig: `{field}` must be an integer bit width, not `{bits}`."
        )

    if isinstance(bits, GGUFBits):
        normalized = bits
    elif isinstance(bits, float):
        if not math.isfinite(bits):
            raise ValueError(f"QuantizeConfig: `{field}` must be finite.")
        if not bits.is_integer():
            raise ValueError(
                _fractional_bits_error(bits, field=field, format_value=format_value)
            )
        normalized = int(bits)
    elif isinstance(bits, int):
        normalized = bits
    elif isinstance(bits, str):
        raw = bits.strip().lower().replace("-", "_")
        try:
            numeric = float(raw)
        except ValueError:
            numeric = None

        if numeric is not None:
            if not math.isfinite(numeric):
                raise ValueError(f"QuantizeConfig: `{field}` must be finite.")
            if not numeric.is_integer():
                raise ValueError(
                    _fractional_bits_error(numeric, field=field, format_value=format_value)
                )
            normalized = int(numeric)
        else:
            normalized = GGUFBits.from_alias(raw)
    else:
        raise ValueError(
            f"QuantizeConfig: `{field}` must be an integer bit width, got `{bits!r}`."
        )

    normalized_width = normalized.bits if isinstance(normalized, GGUFBits) else normalized
    if normalized_width not in valid_bit_widths:
        raise ValueError(
            _unsupported_bits_error(
                normalized_width,
                valid_bit_widths,
                field=field,
                method=method,
            )
        )

    if format_value == FORMAT.GGUF and not isinstance(normalized, GGUFBits):
        default_alias = _GGUF_DEFAULT_BITS_ALIAS_BY_WIDTH.get(normalized_width)
        if default_alias is None:
            raise ValueError(
                f"QuantizeConfig: no default GGUF bits alias exists for `{normalized_width}`-bit quantization."
            )
        normalized = GGUFBits.from_alias(default_alias)

    if isinstance(normalized, GGUFBits) and format_value is not None and format_value != FORMAT.GGUF:
        raise ValueError("QuantizeConfig: GGUF bit encodings require `format=gguf`.")

    return normalized


def resolve_quant_format(
    format_value: Optional[Union[str, FORMAT]],
    method: Optional[Union[str, METHOD]] = None,
    quant_method: Optional[Union[str, METHOD]] = None,
) -> FORMAT:
    """Infer the effective quantization format from method and format hints."""

    if method is None:
        method = quant_method

    if isinstance(method, str):
        method = _normalize_quant_method(method)

    if method == METHOD.GGUF:
        return FORMAT.GGUF
    if method == METHOD.FP8:
        return FORMAT.FP8
    if method == METHOD.BITSANDBYTES:
        return FORMAT.BITSANDBYTES
    if method == METHOD.EXL3:
        return FORMAT.EXL3
    if method == METHOD.PARO:
        return FORMAT.PARO
    if method == METHOD.MACAQ:
        if isinstance(format_value, (str, FORMAT)) and str(getattr(format_value, "value", format_value)).strip().lower() == FORMAT.MXFP4.value:
            return FORMAT.MXFP4
        return FORMAT.MXFP4_MACAQ
    if method == METHOD.NVFP4:
        return FORMAT.NVFP4
    if method == METHOD.NF12:
        return FORMAT.NF12
    if method == METHOD.CPTC:
        return FORMAT.CPTC
    if method == METHOD.SINQ:
        return FORMAT.SINQ

    if isinstance(format_value, FORMAT):
        return format_value

    try:
        if _normalize_gguf_public_format(format_value) is not None:
            return FORMAT.GGUF
    except ValueError:
        pass

    if _looks_like_fp8_fmt(format_value):
        return FORMAT.FP8
    if _looks_like_bitsandbytes_format(format_value):
        return FORMAT.BITSANDBYTES

    if format_value is None:
        return FORMAT.GPTQ

    return _normalize_format(format_value)


def _looks_like_gguf_bits(bits: Any) -> bool:
    """Return ``True`` when a value resembles a GGUF alias or bit spec."""

    if isinstance(bits, GGUFBits):
        return True
    if not isinstance(bits, str):
        return False
    normalized = bits.strip().lower().replace("-", "_")
    return normalized in _GGUF_BITS_ALIAS_INFO


def quant_bits_width(bits: Union[int, str, GGUFBits]) -> int:
    """Return the integer width represented by a quant bits field."""

    if isinstance(bits, float):
        if bits <= 0:
            raise ValueError("QuantizeConfig: EXL3 bits per weight must be greater than 0.")
        return max(1, int(math.floor(bits)))
    normalized = _normalize_quant_bits(bits)
    return normalized.bits if isinstance(normalized, GGUFBits) else normalized


def serialize_quant_bits(bits: Union[int, str, GGUFBits]) -> Union[int, str]:
    """Serialize a quant bits field for JSON-compatible output payloads."""

    if isinstance(bits, float):
        return float(bits)
    normalized = _normalize_quant_bits(bits)
    return normalized.serialize() if isinstance(normalized, GGUFBits) else normalized


def _normalize_exl3_bits(
    bits: Union[int, float, str], *, codebook: str | None, field: str = "bits"
) -> int | float:
    """Keep the exact EXL3 trellis rate and check the codebook when resolved."""

    if isinstance(bits, bool):
        raise ValueError(
            f"EXL3Config: `{field}` must be an integer trellis width, not `{bits}`."
        )
    if isinstance(bits, str):
        bits = float(bits.strip())
    elif isinstance(bits, int):
        bits = float(bits)
    elif not isinstance(bits, float):
        raise ValueError(f"EXL3Config: unsupported bits specification `{bits}`.")

    if not math.isfinite(bits):
        raise ValueError(f"EXL3Config: `{field}` must be finite.")
    if bits < 1.0 or bits > 8.0:
        raise ValueError(f"EXL3Config: `{field}` must be between 1.0 and 8.0.")
    if codebook == "q4nx" and bits not in Q4NX_RATES:
        raise ValueError(f"EXL3Config: q4nx supports 2.5, 3.0, or 3.5 bpw, got `{field}={bits:g}`.")
    if codebook == "r4nx" and bits not in R4NX_RATES:
        raise ValueError(f"EXL3Config: r4nx supports 2.5, 3.0, 3.5, or 4.0 bpw, got `{field}={bits:g}`.")
    if bits.is_integer():
        return int(bits)
    if bits in HALF_RATES and codebook in (None, "mul1", "q4nx", "r4nx"):
        return bits
    raise ValueError(
        f"EXL3Config: `{field}={bits:g}` is not an integer trellis width. "
        "Native half-bit rates are 1.5, 2.5, and 3.5 bpw with `codebook='mul1'`. "
        f"An integer conversion would change this rate to {int(bits)} bpw. "
        "Use per-module `dynamic` widths for a mixed-rate average."
    )


# Canonical FP8 aliases are normalized here before validating torch runtime
# support so config payloads can use either shorthand or exact dtype names.
_FP8_FMT_ALIASES = {
    "e4m3": "float8_e4m3fn",
    "float8_e4m3": "float8_e4m3fn",
    "float8_e4m3fn": "float8_e4m3fn",
    "e5m2": "float8_e5m2",
    "float8_e5m2": "float8_e5m2",
    "e4m3fnuz": "float8_e4m3fnuz",
    "float8_e4m3fnuz": "float8_e4m3fnuz",
    "e5m2fnuz": "float8_e5m2fnuz",
    "float8_e5m2fnuz": "float8_e5m2fnuz",
    "e8m0": "float8_e8m0fnu",
    "e8m0fnu": "float8_e8m0fnu",
    "float8_e8m0": "float8_e8m0fnu",
    "float8_e8m0fnu": "float8_e8m0fnu",
}
_FP8_WEIGHT_SCALE_METHODS = {"tensor", "row", "block"}
# Production checkpoints multiply by `weight_scale_inv` (transformers
# `FineGrainedFP8`, DeepSeek/Qwen, ModelOpt). `inverse` is accepted only so
# legacy GPT-QModel checkpoints keep loading; it is not an output.
_FP8_SCALE_SEMANTICS = {"multiplier", "inverse"}
_BITSANDBYTES_4BIT_FORMATS = {"fp4", "nf4"}
_BITSANDBYTES_8BIT_FORMATS = {"int8"}
_BITSANDBYTES_FORMATS = _BITSANDBYTES_4BIT_FORMATS | _BITSANDBYTES_8BIT_FORMATS
_BITSANDBYTES_BLOCK_SIZES = {32, 64, 128, 256, 512, 1024, 2048, 4096}


def _looks_like_fp8_fmt(value: Any) -> bool:
    """Return ``True`` when a value matches a supported FP8 format alias."""

    if value is None:
        return False
    normalized = str(value).strip().lower()
    return normalized in _FP8_FMT_ALIASES


def _normalize_fp8_fmt(value: Optional[str]) -> str:
    """Resolve FP8 format aliases to the canonical PyTorch dtype name."""

    if isinstance(value, FORMAT):
        if value != FORMAT.FP8:
            raise ValueError(f"FP8Config: unsupported `format` `{value}`.")
        value = None

    normalized = "float8_e4m3fn" if value is None else str(value).strip().lower()
    if normalized in {"", FORMAT.FP8.value}:
        normalized = "float8_e4m3fn"
    resolved = _FP8_FMT_ALIASES.get(normalized)
    if resolved is None:
        supported = ", ".join(sorted(_FP8_FMT_ALIASES))
        raise ValueError(f"FP8Config: unsupported `format` `{value}`. Supported values: {supported}.")
    if not hasattr(torch, resolved):
        raise ValueError(f"FP8Config: current PyTorch build does not provide `{resolved}`.")
    return resolved


def _normalize_fp8_weight_block_size(value: Optional[Union[List[int], Tuple[int, int]]]) -> Optional[Tuple[int, int]]:
    """Validate and normalize FP8 block-scale dimensions."""

    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("FP8Config: `weight_block_size` must be a 2-item list/tuple or None.")
    rows, cols = int(value[0]), int(value[1])
    if rows <= 0 or cols <= 0:
        raise ValueError("FP8Config: `weight_block_size` entries must be positive integers.")
    return rows, cols


def _normalize_fp8_weight_scale_method(
    value: Optional[str],
    *,
    weight_block_size: Optional[Tuple[int, int]],
) -> str:
    """Resolve the FP8 weight scaling strategy from config inputs."""

    normalized = "block" if weight_block_size is not None and value is None else (value or "tensor")
    normalized = str(normalized).strip().lower()
    if normalized not in _FP8_WEIGHT_SCALE_METHODS:
        supported = ", ".join(sorted(_FP8_WEIGHT_SCALE_METHODS))
        raise ValueError(
            f"FP8Config: `weight_scale_method` must be one of {{{supported}}}, got `{value}`."
        )
    if normalized == "block" and weight_block_size is None:
        raise ValueError("FP8Config: `weight_scale_method='block'` requires `weight_block_size`.")
    if normalized != "block" and weight_block_size is not None:
        raise ValueError(
            "FP8Config: `weight_block_size` is only valid when `weight_scale_method='block'`."
        )
    return normalized


def _normalize_fp8_scale_semantics(value: Optional[str]) -> str:
    """Normalize FP8 scale semantics to the supported enum-like string."""

    normalized = "multiplier" if value is None else str(value).strip().lower()
    if normalized not in _FP8_SCALE_SEMANTICS:
        supported = ", ".join(sorted(_FP8_SCALE_SEMANTICS))
        raise ValueError(
            f"FP8Config: `weight_scale_semantics` must be one of {{{supported}}}, got `{value}`."
        )
    return normalized


def _looks_like_bitsandbytes_format(value: Any) -> bool:
    """Return ``True`` when a value matches a bitsandbytes format alias."""

    if value is None:
        return False
    normalized = str(value).strip().lower().replace("-", "_")
    return normalized in _BITSANDBYTES_FORMATS


def _normalize_bitsandbytes_format(value: Optional[str], *, bits: Optional[int] = None) -> str:
    """Normalize bitsandbytes format aliases for the requested bit width."""

    default_format = "int8" if bits == 8 else "fp4"
    normalized = default_format if value is None else str(value).strip().lower().replace("-", "_")
    if normalized in {"", FORMAT.BITSANDBYTES.value}:
        normalized = default_format

    if bits == 4:
        allowed_formats = _BITSANDBYTES_4BIT_FORMATS
    elif bits == 8:
        allowed_formats = _BITSANDBYTES_8BIT_FORMATS
    else:
        allowed_formats = _BITSANDBYTES_FORMATS

    if normalized not in allowed_formats:
        supported = ", ".join(sorted(allowed_formats))
        raise ValueError(
            f"BitsAndBytesConfig: `format` must be one of {{{supported}}}, got `{value}`."
        )
    return normalized


def _normalize_bitsandbytes_quant_type(value: Optional[str]) -> str:
    """Normalize the legacy 4-bit bitsandbytes quant type field."""

    return _normalize_bitsandbytes_format(value, bits=4)


def _normalize_bitsandbytes_block_size(value: Optional[int]) -> int:
    """Validate and normalize the bitsandbytes block size setting."""

    normalized = 64 if value is None else int(value)
    if normalized not in _BITSANDBYTES_BLOCK_SIZES:
        supported = ", ".join(str(item) for item in sorted(_BITSANDBYTES_BLOCK_SIZES))
        raise ValueError(
            f"BitsAndBytesConfig: `block_size` must be one of {{{supported}}}, got `{value}`."
        )
    return normalized


def _validate_smooth_number(
    owner: str,
    field: str,
    value: Any,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    include_minimum: bool = True,
    include_maximum: bool = True,
    range_text: str,
) -> float:
    """Validate one numeric smoother parameter and return it as a float."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{owner}: `{field}` must be a number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{owner}: `{field}` must be a finite number, got {value!r}.")
    if minimum is not None and (
        number < minimum or (not include_minimum and number == minimum)
    ):
        raise ValueError(f"{owner}: `{field}` must be {range_text}, got {value!r}.")
    if maximum is not None and (
        number > maximum or (not include_maximum and number == maximum)
    ):
        raise ValueError(f"{owner}: `{field}` must be {range_text}, got {value!r}.")
    return number


def _validate_finite_float(
    owner: str,
    field: str,
    value: Any,
    *,
    minimum: Optional[float] = None,
    range_text: str = "non-negative",
) -> float:
    """Validate a calibration option that must be finite and in range.

    ``NaN`` comparisons are always false, so a plain ``value < minimum`` check
    lets ``NaN`` through and the feature silently disables itself later
    (#5307). Validate the normalized float instead.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{owner}: `{field}` must be a number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{owner}: `{field}` must be a finite number, got {value!r}.")
    if minimum is not None and number < minimum:
        raise ValueError(f"{owner}: `{field}` must be {range_text}, got {value!r}.")
    return number


def _validate_group_size(owner: str, value: Any) -> int:
    """Validate `group_size`: ``-1`` (per-channel) or a positive integer.

    The shared ``group_size != -1 and group_size <= 0`` check is always false
    for ``NaN``, so a non-finite value used to slip through and the packing
    path either divided by it or silently fell back to per-channel (#5437).
    Non-finite and non-integral values are rejected here; the existing
    supported-set check still produces its own message for out-of-range
    integers.
    """

    if isinstance(value, bool):
        raise ValueError(f"{owner}: `group_size` must be an integer, got {value!r}.")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{owner}: `group_size` must be a finite integer, got {value!r}.")
        if not value.is_integer():
            raise ValueError(f"{owner}: `group_size` must be an integer, got {value!r}.")
        return int(value)
    if not isinstance(value, int):
        raise ValueError(f"{owner}: `group_size` must be an integer, got {value!r}.")
    return value


def _validate_smooth_int(
    owner: str,
    field: str,
    value: Any,
    *,
    minimum: Optional[int] = None,
    range_text: str = "a valid integer",
) -> int:
    """Validate one integer smoother parameter."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{owner}: `{field}` must be an integer, got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{owner}: `{field}` must be {range_text}, got {value!r}.")
    return value


def _validate_smooth_percentile(owner: str, field: str, value: Any) -> float:
    """Validate a percentile on the 0-100 scale used by ``_quantile``.

    Values at or below 1 are rejected explicitly: the public examples use
    ``99`` for the 99th percentile, so ``0.99`` is a fraction passed by mistake
    and clamps nearly every weight to the row minimum (#4953).
    """

    number = _validate_smooth_number(
        owner,
        field,
        value,
        minimum=0.0,
        maximum=100.0,
        include_minimum=False,
        include_maximum=True,
        range_text="on a 0-100 scale with 1 < value <= 100",
    )
    if number <= 1.0:
        raise ValueError(
            f"{owner}: `{field}` is on a 0-100 scale (99 = 99th percentile), "
            f"got {value!r}; a value <= 1 looks like a fraction and clamps almost "
            "every weight. Valid range is (1, 100]."
        )
    return number


def _validate_asymmetric_percentile_bounds(owner: str, low: float, high: float) -> None:
    """Reject fraction bounds for the asymmetric percentile clip (#5005).

    ``SmoothPercentileAsymmetric`` reads the same 0-100 scale as
    ``SmoothPercentile`` through ``fallback_smooth._quantile``. A ``high`` at or
    below 1 puts the upper bound next to the row minimum, so ``_clamp_block``
    pins almost every weight to the bottom tail and the model is destroyed with
    no error: ``high=0.995`` is the fraction form of 99.5 (#4953, #4970).

    ``low`` legitimately sits below 1 (the documented default is the 0.5th
    percentile), so it cannot use the same rule. A non-zero ``low`` below 0.1
    clips nothing at any realistic group size (0.1% of a 4096-wide block is 4
    elements, and the smoother normally runs at ``group_size >= 128``), so it is
    either a fraction typo or dead configuration; ``0`` stays the explicit "no
    lower clip".
    """

    if high <= 1.0:
        raise ValueError(
            f"{owner}: `high` is on a 0-100 scale (99.5 = 99.5th percentile), "
            f"got {high!r}; a value <= 1 looks like a fraction and clamps almost "
            "every weight to the row minimum. Valid range is (1, 100]."
        )
    if 0.0 < low < 0.1:
        raise ValueError(
            f"{owner}: `low` is on a 0-100 scale (0.5 = 0.5th percentile), "
            f"got {low!r}; a lower percentile below 0.1 clips nothing and looks "
            "like a fraction. Use 0 to disable the lower clip, or a value in "
            "[0.1, high)."
        )


@dataclass
class SmoothMethod:
    """Base smoother descriptor shared by all smoothing strategies."""

    name: str
    # Apply the smoother only when group size >= this threshold.
    group_size_threshold: int = 128

    def __post_init__(self) -> None:
        """Reject a threshold that would silently disable or always apply."""

        owner = type(self).__name__
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"{owner}: `name` must be a non-empty string, got {self.name!r}.")
        self.group_size_threshold = _validate_smooth_int(
            owner,
            "group_size_threshold",
            self.group_size_threshold,
            minimum=0,
            range_text=">= 0",
        )


@dataclass
class SmoothPercentile(SmoothMethod):
    """
    +----------------+-------------------------------------------+
    | math           | clip(|w|) at p-th percentile             |
    | config         | SmoothPercentile(percentile=p)           |
    +----------------+-------------------------------------------+
    +----------------+-------------------------------------------+
    | percentile (p) | percentile of |w| used as clip threshold |
    | effect         | higher p = less clipping                  |
    +----------------+-------------------------------------------+
    """
    percentile: float = 99.0

    def __init__(self, percentile: float = 99.0, group_size_threshold: int = 128):
        """Configure percentile clipping with an optional group-size floor."""

        super().__init__(name="percentile", group_size_threshold=group_size_threshold)
        self.percentile = _validate_smooth_percentile(
            type(self).__name__, "percentile", percentile
        )


@dataclass
class SmoothPercentileAsymmetric(SmoothMethod):
    """
    +-------------------+-------------------------------------------+
    | math              | clip to [p_low, p_high] percentiles      |
    | config            | SmoothPercentileAsymmetric(low, high)    |
    +-------------------+-------------------------------------------+
    +-------------------+-------------------------------------------+
    | low/high          | percentile bounds on raw weights         |
    | effect            | asymmetric clipping of tails             |
    +-------------------+-------------------------------------------+
    """
    low: float = 0.5
    high: float = 99.5

    def __init__(self, low: float = 0.5, high: float = 99.5, group_size_threshold: int = 128):
        """Configure asymmetric percentile clipping bounds."""

        super().__init__(name="percentile_asym", group_size_threshold=group_size_threshold)
        owner = type(self).__name__
        self.low = _validate_smooth_number(
            owner, "low", low, minimum=0.0, maximum=100.0, range_text="0 <= value <= 100"
        )
        self.high = _validate_smooth_number(
            owner, "high", high, minimum=0.0, maximum=100.0, range_text="0 <= value <= 100"
        )
        if self.low >= self.high:
            raise ValueError(
                f"{owner}: `low` must be < `high`, got low={low!r}, high={high!r}."
            )
        _validate_asymmetric_percentile_bounds(owner, self.low, self.high)


@dataclass
class SmoothMAD(SmoothMethod):
    """
    +----------------+-------------------------------------------+
    | math           | median +/- K * MAD                        |
    | config         | SmoothMAD(k=K)                            |
    +----------------+-------------------------------------------+
    +----------------+-------------------------------------------+
    | K              | width multiplier for MAD window           |
    | effect         | higher K = less clipping                  |
    +----------------+-------------------------------------------+

    The window only trims a weight when the clamp moves it by at most half of
    one quantization step of its row's range (``row_range / maxq``). A larger
    move keeps the original weight: LLM rows are heavy tailed, a handful of
    "super weights" dominate the row's dot product, and replacing them with
    the window edge collapsed RTN quality at every ``k`` (#6174). The smoother
    is therefore a small range trim, not a tail cut, and is safe to enable on
    decoder projections or as a fallback smoother.
    """
    k: float = 2.75

    def __init__(self, k: float = 2.75, group_size_threshold: int = 128):
        """Configure MAD-based clipping width and activation threshold.

        The clip is bounded to the quantizer's own rounding error; see the
        class docstring. The bound follows the grid width of the consumer.
        """

        super().__init__(name="mad", group_size_threshold=group_size_threshold)
        self.k = _validate_smooth_number(
            type(self).__name__, "k", k, minimum=0.0, include_minimum=False, range_text="> 0"
        )


@dataclass
class SmoothMSE(SmoothMethod):
    """
    +----------------+-------------------------------------------+
    | math           | grid-search shrink p in [1..maxshrink]    |
    | config         | SmoothMSE(steps=N, maxshrink=S)           |
    +----------------+-------------------------------------------+
    +----------------+-------------------------------------------+
    | steps (N)      | number of shrink candidates               |
    | maxshrink (S)  | smallest range multiplier                 |
    | objective      | importance-weighted weight error          |
    | effect         | more steps = better fit, slower           |
    +----------------+-------------------------------------------+
    """
    steps: int = 32
    maxshrink: float = 0.8
    # The dict/JSON parser reads the dataclass field default, not the
    # constructor signature, so this override must match ``__init__`` or
    # ``smooth="mse"`` keeps the clipping smoothers' 128 default (#5572).
    group_size_threshold: int = 0

    def __init__(self, steps: int = 32, maxshrink: float = 0.8, group_size_threshold: int = 0):
        """Configure search granularity for MSE-based shrinking.

        The search runs per group, so it has no reason to skip small groups.
        The shared ``128`` default belongs to the clipping smoothers, whose
        statistics are unreliable on short groups; inheriting it here made
        ``SmoothMSE()`` a silent no-op at the common g32/g64 sizes (#5530).
        An explicit threshold is still honored.
        """

        super().__init__(name="mse", group_size_threshold=group_size_threshold)
        owner = type(self).__name__
        self.steps = _validate_smooth_int(
            owner, "steps", steps, minimum=1, range_text=">= 1"
        )
        self.maxshrink = _validate_smooth_number(
            owner,
            "maxshrink",
            maxshrink,
            minimum=0.0,
            maximum=1.0,
            include_minimum=False,
            include_maximum=True,
            range_text="0 < value <= 1",
        )


@dataclass
class SmoothOutlier(SmoothMethod):
    """
    +----------------+-------------------------------------------+
    | math           | clip by kth |w|, keep (100-pct)% mass     |
    | config         | SmoothOutlier(pct=p)                      |
    +----------------+-------------------------------------------+
    +----------------+-------------------------------------------+
    | pct (p)        | top-pct of |w| treated as outliers        |
    | effect         | higher p = more clipping                  |
    +----------------+-------------------------------------------+
    """
    pct: float = 1.0

    def __init__(self, pct: float = 1.0, group_size_threshold: int = 128):
        """Configure top-percent outlier clipping behavior."""

        super().__init__(name="outlier", group_size_threshold=group_size_threshold)
        self.pct = _validate_smooth_number(
            type(self).__name__,
            "pct",
            pct,
            minimum=0.0,
            maximum=100.0,
            include_minimum=True,
            include_maximum=False,
            range_text="0 <= value < 100",
        )


@dataclass
class SmoothSoftNorm(SmoothMethod):
    """
    +----------------+-------------------------------------------+
    | math           | z=(w-mean)/rms, clip z to +/-K            |
    | config         | SmoothSoftNorm(k=K)                       |
    +----------------+-------------------------------------------+
    +----------------+-------------------------------------------+
    | K              | z-score clip limit                        |
    | effect         | higher K = less clipping                  |
    +----------------+-------------------------------------------+
    """
    k: float = 3.0

    def __init__(self, k: float = 3.0, group_size_threshold: int = 128):
        """Configure z-score clipping strength for soft normalization."""

        super().__init__(name="softnorm", group_size_threshold=group_size_threshold)
        self.k = _validate_smooth_number(
            type(self).__name__, "k", k, minimum=0.0, include_minimum=False, range_text="> 0"
        )


@dataclass
class SmoothLog(SmoothMethod):
    """
    +----------------+-------------------------------------------+
    | math           | log1p(mu*|w|) percentile, invert to clip  |
    | config         | SmoothLog(percentile=p, mu=mu)            |
    +----------------+-------------------------------------------+
    +----------------+-------------------------------------------+
    | percentile (p) | percentile in log space for clip          |
    | mu             | log companding strength                   |
    | effect         | higher mu compresses outliers more        |
    +----------------+-------------------------------------------+
    """
    percentile: float = 99.0
    mu: float = 8.0

    def __init__(self, percentile: float = 99.0, mu: float = 8.0, group_size_threshold: int = 128):
        """Configure log-domain smoothing with percentile and companding strength."""

        super().__init__(name="log", group_size_threshold=group_size_threshold)
        owner = type(self).__name__
        self.percentile = _validate_smooth_percentile(owner, "percentile", percentile)
        self.mu = _validate_smooth_number(
            owner, "mu", mu, minimum=0.0, include_minimum=False, range_text="> 0"
        )


@dataclass
class SmoothRowCol(SmoothMethod):
    """
    +----------------+-------------------------------------------+
    | math           | divide by row/col RMS, re-scale after     |
    | config         | SmoothRowCol(axis="row"|"col")            |
    +----------------+-------------------------------------------+
    +----------------+-------------------------------------------+
    | axis           | apply RMS scale per "row" or "col"        |
    | effect         | normalizes dynamic range before quant     |
    +----------------+-------------------------------------------+
    """
    axis: str = "row"

    def __init__(self, axis: str = "row", group_size_threshold: int = 128):
        """Configure RMS normalization over rows or columns."""

        super().__init__(name="rowcol", group_size_threshold=group_size_threshold)
        normalized = str(axis).strip().lower()
        if normalized not in ("row", "col"):
            raise ValueError(
                f"{type(self).__name__}: `axis` must be 'row' or 'col', got {axis!r}."
            )
        self.axis = normalized


class GcMode(str, Enum):
    """Policies for when staged garbage collection should run."""

    INTERVAL = "interval"
    ON_STAGE_END = "on_stage_end"


@dataclass
class Fallback:
    """Low-sample fallback strategy for modules with weak calibration coverage."""

    strategy: FallbackStrategy = FallbackStrategy.RTN # enable fallback by default due to moe routing behavior breaking calibration based quantization

    # int/float = if captured module fwd tokens is less than value, trigger strategy
    # string = if string is int/float followed by %, then if captured module fwd tokens is less than value in percentage relative to calibration, trigger strategy
    threshold: int | float | str = "0.5%" # if less than 0.5% of calibration reaches module (think moe) then we trigger per-module fallback quantization

    # Smoothers can help some low-sample fallback cases, but a static default can
    # hurt whole-model RTN quality. Leave smoothing opt-in.
    smooth: Optional[SmoothMethod] = None

    def __post_init__(self) -> None:
        """Validate the smoother and threshold at construction (#5578).

        ``threshold`` used to be accepted unchecked, so ``NaN`` or a negative
        value silently disabled the low-sample fallback (``observed < NaN`` is
        always false) and ``NaN`` reached ``quantize_config.json`` as invalid
        JSON. Bad strings failed only when ``quantize()`` started. Validate the
        same parse the runtime uses, but keep the documented off forms
        (``0``/``None``/``False``/``""``) and the ``True`` sentinel.
        """

        self.smooth = _parse_smooth_method(self.smooth)

        threshold = self.threshold
        if threshold is None or threshold is False:
            return
        if isinstance(threshold, str) and not threshold.strip():
            return
        if threshold is True:
            return

        from ..utils.fallback import _parse_threshold

        value, _ = _parse_threshold(threshold)
        if value is None:
            raise ValueError(
                f"Fallback: `threshold` must be a number, percentage, or True/0/None, got {threshold!r}."
            )
        _validate_finite_float(
            type(self).__name__,
            "threshold",
            value,
            minimum=0.0,
            range_text=">= 0 (use 0 to disable the fallback)",
        )


@dataclass
class WeightOnlyConfig:
    """Configuration for weight-only fallback quantization flows."""

    method: WeightOnlyMethod = WeightOnlyMethod.RTN
    # Whole-model RTN is noticeably more stable without a smoother by default.
    smooth: Optional[SmoothMethod] = None

    def __post_init__(self):
        """Normalize the weight-only method and optional smoother settings."""

        if isinstance(self.method, str):
            try:
                self.method = WeightOnlyMethod(self.method.lower())
            except ValueError as exc:
                raise ValueError(
                    f"WeightOnlyConfig: `method` must be one of {[v.value for v in WeightOnlyMethod]}."
                ) from exc
        elif not isinstance(self.method, WeightOnlyMethod):
            raise ValueError(
                f"WeightOnlyConfig: `method` must be one of {[v.value for v in WeightOnlyMethod]}."
            )

        self.smooth = _parse_smooth_method(self.smooth)


@dataclass
class BasePreProcessorConfig:
    """Base payload for preprocessing stages emitted into config JSON."""

    code: ClassVar[str] = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the preprocessor config into a minimal dictionary."""

        return {"code": self.code}


@dataclass
class SmootherConfig(BasePreProcessorConfig):
    """Serialized wrapper for a configured smoothing preprocessor."""

    code: ClassVar[str] = PreProcessorCode.SMOOTHER.value
    smooth: Optional[SmoothMethod] = None

    def __post_init__(self):
        """Normalize the smoother payload into a typed smoother instance."""

        self.smooth = _parse_smooth_method(self.smooth)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the smoother config, including the smoother payload."""

        payload = super().to_dict()
        payload["smooth"] = _serialize_smooth_method(self.smooth)
        return payload


@dataclass
class AutoModuleDecoderConfig(BasePreProcessorConfig):
    """Configure automatic module-local decode behavior for checkpoint dtypes such as FP8."""

    code: ClassVar[str] = PreProcessorCode.AUTO_MODULE_DECODER.value
    source_dtype: str = "auto"
    target_dtype: Union[str, torch.dtype] = torch.bfloat16
    # ``native`` is an optional first-pass execution view.  ``decode`` is the
    # portable fallback used when a source dtype or wrapper is unavailable.
    passthrough_forward_policy: str = "native"
    # Saved artifacts must contain standard dense/W4 weights, never a wrapper.
    passthrough_save_policy: str = "decode"

    def __post_init__(self):
        """Normalize the decoder payload into canonical string and dtype values."""

        source_dtype = str(self.source_dtype).strip().lower()
        if source_dtype != "auto":
            raise ValueError(
                f"AutoModuleDecoderConfig: unsupported `source_dtype` `{self.source_dtype}`."
            )
        self.source_dtype = source_dtype

        target_dtype = self.target_dtype
        if isinstance(target_dtype, torch.dtype):
            normalized_dtype = target_dtype
        else:
            normalized_dtype = _DECODER_TARGET_DTYPE_MAP.get(str(target_dtype).strip().lower())
        if normalized_dtype not in {torch.float16, torch.bfloat16}:
            raise ValueError(
                "AutoModuleDecoderConfig: `target_dtype` must be `torch.float16` or `torch.bfloat16`."
            )
        self.target_dtype = normalized_dtype

        forward_policy = str(self.passthrough_forward_policy).strip().lower()
        if forward_policy not in {"native", "decode"}:
            raise ValueError(
                "AutoModuleDecoderConfig: `passthrough_forward_policy` must be `native` or `decode`."
            )
        self.passthrough_forward_policy = forward_policy

        save_policy = str(self.passthrough_save_policy).strip().lower()
        if save_policy != "decode":
            raise ValueError(
                "AutoModuleDecoderConfig: `passthrough_save_policy` must be `decode`."
            )
        self.passthrough_save_policy = save_policy

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the decoder config with a stable dtype string payload."""

        payload = super().to_dict()
        payload["source_dtype"] = self.source_dtype
        payload["target_dtype"] = str(self.target_dtype).split(".")[-1]
        payload["passthrough_forward_policy"] = self.passthrough_forward_policy
        payload["passthrough_save_policy"] = self.passthrough_save_policy
        return payload


@dataclass
class TensorParallelPadderConfig(BasePreProcessorConfig):
    """Configure tensor-parallel-safe column padding derived from module weight shapes."""

    code: ClassVar[str] = PreProcessorCode.TENSOR_PARALLEL_PADDER.value


@dataclass(frozen=True)
class TelemetryConfig:
    """Diagnostic controls; never part of quantization/resume algorithm identity."""

    device: bool = False

    def __post_init__(self):
        if type(self.device) is not bool:
            raise ValueError("TelemetryConfig.device must be a boolean")


@dataclass
class HessianConfig:
    """Controls for chunked Hessian accumulation during GPTQ calibration."""

    # Hessian accumulation controls (GPTQ only)
    chunk_size: Optional[int] = field(default=None, metadata={"help": "Maximum rows per Hessian chunk"})
    chunk_bytes: Optional[int] = field(default=None, metadata={"help": "Memory budget (in bytes) for Hessian chunk staging"})
    staging_dtype: Union[str, torch.dtype] = field(
        default=torch.float32,
        metadata={"help": "Stage Hessian chunks in a lower precision dtype when supported"},
    )
    dedup_shared_inputs: bool = field(
        default=True,
        metadata={
            "help": "Collect the Hessian once per explicit `:in=<tag>` shared-input group and copy it to the "
                    "other group members instead of accumulating it separately for each module"
        },
    )
    # ``desc_act=True`` switches ``act_group_aware`` off, and with it the
    # per-group scale protection that keeps a handful of massive-activation
    # ("attention sink") rows from dominating ``X^T X``. Without protection the
    # sink channels are ordered first, get a tiny ``Hinv[i, i]``, and their
    # quantization error is amplified into the columns correlated with them
    # (issue #4742). Capping each row's norm before the outer product keeps the
    # sink row's direction but bounds its weight in the Hessian.
    sink_row_cap_median_multiple: Optional[float] = field(
        default=4.0,
        metadata={
            "help": "Cap each calibration row's norm at `min(p99.9, N x median)` before `X^T X` when "
                    "`desc_act=True` disables `act_group_aware`; 0 or None disables the cap"
        },
    )

    def __post_init__(self):
        """Validate Hessian chunking and staging dtype settings."""

        if not isinstance(self.dedup_shared_inputs, bool):
            raise ValueError("HessianConfig: `dedup_shared_inputs` must be a bool.")

        multiple = self.sink_row_cap_median_multiple
        if multiple is not None:
            self.sink_row_cap_median_multiple = _validate_finite_float(
                "HessianConfig",
                "sink_row_cap_median_multiple",
                multiple,
                minimum=0.0,
            )

        if self.chunk_size is not None:
            if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int):
                raise ValueError("HessianConfig: `chunk_size` must be an integer or None.")
            if self.chunk_size <= 0:
                raise ValueError("HessianConfig: `chunk_size` must be a positive integer.")

        if self.chunk_bytes is not None:
            if isinstance(self.chunk_bytes, bool) or not isinstance(self.chunk_bytes, int):
                raise ValueError("HessianConfig: `chunk_bytes` must be an integer or None.")
            if self.chunk_bytes <= 0:
                raise ValueError("HessianConfig: `chunk_bytes` must be a positive integer amount of bytes.")

        if isinstance(self.staging_dtype, str):
            self.staging_dtype = self.staging_dtype.lower()
            if self.staging_dtype not in ["float32", "float16", "bfloat16"]:
                raise ValueError("HessianConfig: `staging_dtype` must be float32, float16, or bfloat16.")
            self.staging_dtype = getattr(torch, self.staging_dtype)
        elif isinstance(self.staging_dtype, torch.dtype):
            if self.staging_dtype not in [torch.float32, torch.float16, torch.bfloat16]:
                raise ValueError("HessianConfig: `staging_dtype` must be float32, float16, or bfloat16.")
        else:
            raise ValueError("HessianConfig: `staging_dtype` must be a torch.dtype or string.")


_MSE_BUDGET_UNITS = {"K": 10, "M": 20, "G": 30}


def _normalize_budget_bytes(value: Union[int, str, None], field_name: str) -> Optional[int]:
    """Normalize a workspace budget to bytes.

    ``int`` is a byte count; a string may carry a ``K``/``M``/``G`` postfix
    (``"256M"``, ``"1G"``) with an optional trailing ``B``. ``None`` keeps the
    device-derived default.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"MSEConfig: `{field_name}` must be bytes (int) or a '256M'/'1G' string.")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"MSEConfig: `{field_name}` must be a non-negative amount of bytes.")
        return value
    if isinstance(value, str):
        text = value.strip().upper()
        if text.endswith("B"):
            text = text[:-1]
        unit = _MSE_BUDGET_UNITS.get(text[-1:], 0)
        if unit:
            text = text[:-1]
        if text.isdigit():
            return int(text) << unit
    raise ValueError(f"MSEConfig: `{field_name}` must be bytes (int) or a '256M'/'1G' string.")


@dataclass
class MSEConfig:
    """MSE shrink-grid search controls used at calibration.

    ``norm`` is the exponent of the ``|deq(x)-x|^norm`` objective; ``0``
    disables the search. The GPTQ/QQQ MSE shrink grid and the AWQ clip grid
    evaluate candidates in batched chunks; the budget fields bound each
    chunk's workspace in bytes (ints) or postfixed strings (``"256M"``,
    ``"1G"``). They are chunk-sizing targets, not limits on total process
    memory: the AWQ path sizes several scratch buffers independently, and a
    single candidate or minimum product tile can exceed the target.

    ``None`` selects a device-derived default (16 MiB on CPU, 256 MiB on GPU);
    ``0`` forces single-candidate chunking (and one-token product tiles for
    AWQ). When the active caching allocator pins ``max_split_size_mb``, the AWQ
    clip budget is additionally capped just below that size so its scratch
    segments stay splittable; that cap only changes chunk sizes, never the
    selected bounds. These settings only affect calibration-time scratch, never
    the stored quantized weights.
    """

    norm: float = field(
        default=0.0,
        metadata={"help": "Exponent of the MSE objective; 0 disables the shrink-grid search"},
    )
    grid_budget: Optional[Union[int, str]] = field(
        default=None,
        metadata={"help": "Workspace budget per candidate chunk for the GPTQ/QQQ MSE shrink grid (bytes, or '256M'/'1G')"},
    )
    clip_grid_budget: Optional[Union[int, str]] = field(
        default=None,
        metadata={"help": "Workspace budget per scratch buffer for the AWQ clip grid (bytes, or '256M'/'1G')"},
    )

    def __post_init__(self):
        self.norm = _validate_finite_float(
            "MSEConfig", "norm", self.norm, minimum=0.0
        )
        self.grid_budget = _normalize_budget_bytes(self.grid_budget, "grid_budget")
        self.clip_grid_budget = _normalize_budget_bytes(self.clip_grid_budget, "clip_grid_budget")

    def __bool__(self):
        return self.norm > 0.0

    @staticmethod
    def resolve_budget_bytes(budget: Optional[int], device: torch.device) -> int:
        """Resolve a byte budget; ``None`` uses the device default."""
        if budget is None:
            budget = (16 if device.type == "cpu" else 256) << 20
        return budget

    def grid_budget_bytes(self, device: torch.device) -> int:
        return self.resolve_budget_bytes(self.grid_budget, device)

    def clip_grid_budget_bytes(self, device: torch.device) -> int:
        return self.resolve_budget_bytes(self.clip_grid_budget, device)


# Activation operand formats accepted by the W4A stream. `w4afp8` carries E4M3
# codes with one FP32 scale per token; `w4a_nvfp4` carries E2M1 codes with one
# E4M3 scale per 16-element block plus one FP32 global scale per tensor.
W4A_ACTIVATION_MODES: Tuple[str, ...] = ("w4afp8", "w4a_nvfp4")
# Legacy aliases (`lsq`, `lsq_headroom`, `lsq_grid`) are expanded by
# `normalize_nvfp4_recipe` before this set is applied.
W4A_NVFP4_RECIPES: Tuple[str, ...] = (
    "nvidia",
    "nvidia_headroom",
    "four_six",
    "least_squares",
    "least_squares_headroom",
    "least_squares_grid",
)


@dataclass
class ActivationAttentionConfig:
    """Activation policy for the attention projection group.

    Attention defaults to the narrow-range FP8 operand. Every measured
    configuration in this release puts attention on FP8 and the MLP on NVFP4:
    the 4-bit activation grid is far more damaging on attention, and attention
    is only about a sixth of the projection work in a Llama decoder.

    Attributes:
        mode: `w4afp8` (default) or `w4a_nvfp4`.
        recipe: NVFP4 block-scale recipe. Only valid for `w4a_nvfp4`, and
            inherited from the stream-level recipe when omitted.
    """

    mode: str = "w4afp8"
    recipe: Optional[str] = None

    def __post_init__(self):
        if self.mode not in W4A_ACTIVATION_MODES:
            raise ValueError(
                f"ActivationAttentionConfig: `mode` must be one of {list(W4A_ACTIVATION_MODES)}."
            )
        if self.mode == "w4afp8":
            if self.recipe is not None:
                raise ValueError(
                    "ActivationAttentionConfig: FP8 attention does not use an NVFP4 scale recipe."
                )
            return
        from .activation_floatx import normalize_nvfp4_recipe

        if self.recipe is None:
            raise ValueError(
                "ActivationAttentionConfig: NVFP4 attention requires a resolved `recipe`."
            )
        self.recipe = normalize_nvfp4_recipe(self.recipe)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the attention policy, omitting an absent FP8 recipe."""

        payload: Dict[str, Any] = {"mode": self.mode}
        if self.recipe is not None:
            payload["recipe"] = self.recipe
        return payload


@dataclass
class ActivationMlpConfig:
    """Per-layer activation policy override for the MLP projection group.

    `layers` names decoder layers whose MLP boundaries carry FP8 instead of the
    stream default. The saved INT4 weight tensors are unchanged; only the
    activation staging of the named layers moves. Promoting every layer is
    equivalent to an all-FP8 MLP and is the ceiling this knob interpolates
    toward.

    Attributes:
        mode: Always `w4afp8`; the stream default already carries the
            wide-range operand, so promotion is the only direction offered.
        layers: Non-empty decoder layer indices, sorted and de-duplicated.
    """

    mode: str = "w4afp8"
    layers: Tuple[int, ...] = ()

    def __post_init__(self):
        if self.mode != "w4afp8":
            raise ValueError(
                "ActivationMlpConfig: `mode` only promotes layers to `w4afp8`; the stream "
                "default already carries the wide-range operand."
            )
        if not isinstance(self.layers, (list, tuple)):
            raise ValueError("ActivationMlpConfig: `layers` must be a list or tuple.")
        layers = tuple(self.layers)
        if (not layers
                or any(isinstance(index, bool) or not isinstance(index, int) or index < 0
                       for index in layers)
                or len(set(layers)) != len(layers)):
            raise ValueError(
                "ActivationMlpConfig: `layers` must be a non-empty list of unique "
                "non-negative decoder layer indices."
            )
        self.layers = tuple(sorted(layers))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the MLP promotion policy."""

        return {"mode": self.mode, "layers": list(self.layers)}


@dataclass
class ActivationConfig:
    """W4A activation stream policy for GPTQ INT4 checkpoints.

    Weights stay native GPTQ INT4 packed in INT32 tensors. `activation` selects
    the operand format that selected Linear modules consume, and the transport
    contract used between them.

    Modes:
        `w4afp8`: E4M3 codes with one FP32 scale per token.
        `w4a_nvfp4`: E2M1 codes with one E4M3 scale per 16-element block plus
            one FP32 global scale per tensor. For non-headroom recipes, the
            RMSNorm code-reuse shortcut engages when the norm weights are
            fused into the projections (Hadamard rotation), which the stream
            validates at install time. Headroom recipes pack the normalized
            operand with its calibrated scale even when the norms are fused.

    A bare string (`activation="w4afp8"`) is shorthand for that mode. A dict
    may add `recipe`, `attention`, `mlp`, and `global_scales`.

    Attributes:
        mode: Default activation format for both projection groups.
        recipe: NVFP4 block-scale recipe. Only valid when `mode="w4a_nvfp4"`.
            Defaults to `least_squares`.
        attention: Optional per-group override for attention. See
            `ActivationAttentionConfig`.
        mlp: Optional per-layer override for the MLP. See `ActivationMlpConfig`.
        global_scales: Optional producer-to-scale map of calibrated FP32 global
            scales. Requires NVFP4.
    """

    mode: str = "w4afp8"
    recipe: Optional[str] = None
    attention: Optional[ActivationAttentionConfig] = None
    mlp: Optional[ActivationMlpConfig] = None
    global_scales: Optional[Dict[str, float]] = None

    def __post_init__(self):
        if self.mode not in W4A_ACTIVATION_MODES:
            raise ValueError(
                f"ActivationConfig: `mode` must be one of {list(W4A_ACTIVATION_MODES)}."
            )
        if self.mode == "w4afp8":
            if self.recipe is not None:
                raise ValueError("ActivationConfig: `w4afp8` does not use an NVFP4 scale recipe.")
        else:
            from .activation_floatx import normalize_nvfp4_recipe

            if self.recipe is None:
                self.recipe = "least_squares"
            self.recipe = normalize_nvfp4_recipe(self.recipe)
        for name in ("attention", "mlp"):
            if getattr(self, name) is None:
                continue
            if self.mode != "w4a_nvfp4":
                raise ValueError(
                    f"ActivationConfig: `{name}` only refines an NVFP4 activation stream."
                )
        if self.global_scales is not None:
            if self.mode != "w4a_nvfp4":
                raise ValueError(
                    "ActivationConfig: calibrated producer scales require NVFP4."
                )
            producer_recipes = {self.recipe}
            if self.attention is not None and self.attention.mode == "w4a_nvfp4":
                producer_recipes.add(self.attention.recipe)
            if not producer_recipes <= {"nvidia", "four_six", "least_squares", "least_squares_grid"}:
                raise ValueError(
                    "ActivationConfig: producer global_scales cannot be combined with legacy "
                    "headroom recipes."
                )
            self.global_scales = _normalize_activation_global_scales(self.global_scales)

    @classmethod
    def from_value(cls, value: Any) -> Optional["ActivationConfig"]:
        """Normalize a string, dict, or existing config into an ActivationConfig.

        Returns `None` for `None`, so callers can distinguish "no activation
        stream" from a validation failure.
        """

        if value is None:
            return None
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            payload: Dict[str, Any] = {"mode": value}
            if value == "w4a_nvfp4":
                payload["recipe"] = "least_squares"
            return cls.from_dict(payload)
        if not isinstance(value, dict):
            raise ValueError(
                "ActivationConfig: `activation` must be a mode string, a dict, or an ActivationConfig."
            )
        return cls.from_dict(value)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ActivationConfig":
        """Validate and normalize a raw `activation` mapping."""

        supported = {"mode", "recipe", "attention", "mlp", "global_scales"}
        unknown = sorted(set(payload) - supported)
        if unknown:
            raise ValueError(
                f"ActivationConfig: unsupported field(s) {unknown}. "
                f"Supported fields are {sorted(supported)}."
            )
        if "mode" not in payload:
            raise ValueError("ActivationConfig: `activation` must contain `mode`.")

        mode = payload["mode"]

        recipe = payload.get("recipe")
        resolved_recipe = recipe
        if mode == "w4a_nvfp4" and resolved_recipe is None:
            resolved_recipe = "least_squares"

        attention = payload.get("attention")
        if attention is not None:
            if not isinstance(attention, dict):
                raise ValueError("ActivationConfig: `attention` must be a dict containing `mode`.")
            unknown_attention = sorted(set(attention) - {"mode", "recipe"})
            if unknown_attention:
                raise ValueError(
                    "ActivationConfig: `attention` only supports `mode` and `recipe`."
                )
            if "mode" not in attention:
                raise ValueError("ActivationConfig: `attention` must contain `mode`.")
            # An NVFP4 attention group inherits the stream recipe when it does
            # not name one, so the two groups cannot silently disagree.
            attention_payload = dict(attention)
            if attention_payload["mode"] == "w4a_nvfp4" and "recipe" not in attention_payload:
                attention_payload["recipe"] = resolved_recipe
            attention = ActivationAttentionConfig(**attention_payload)

        mlp = payload.get("mlp")
        if mlp is not None:
            if not isinstance(mlp, dict):
                raise ValueError("ActivationConfig: `mlp` must be a dict containing `mode` and `layers`.")
            unknown_mlp = sorted(set(mlp) - {"mode", "layers"})
            if unknown_mlp:
                raise ValueError("ActivationConfig: `mlp` only supports `mode` and `layers`.")
            if "mode" not in mlp or "layers" not in mlp:
                raise ValueError("ActivationConfig: `mlp` must contain `mode` and `layers`.")
            mlp = ActivationMlpConfig(**mlp)

        return cls(
            mode=mode,
            recipe=recipe,
            attention=attention,
            mlp=mlp,
            global_scales=payload.get("global_scales"),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to the canonical `quantize_config.json` payload."""

        payload: Dict[str, Any] = {"mode": self.mode}
        if self.recipe is not None:
            payload["recipe"] = self.recipe
        if self.attention is not None:
            payload["attention"] = self.attention.to_dict()
        if self.mlp is not None:
            payload["mlp"] = self.mlp.to_dict()
        if self.global_scales is not None:
            payload["global_scales"] = dict(self.global_scales)
        return payload


def _normalize_activation_global_scales(scales: Any) -> Dict[str, float]:
    """Validate a producer-to-scale map and round each value through FP32."""

    if not isinstance(scales, dict) or not scales:
        raise ValueError("ActivationConfig: global_scales must be a nonempty producer-to-scale mapping.")
    normalized: Dict[str, float] = {}
    for producer, scale in scales.items():
        if (not isinstance(producer, str) or not producer.startswith("model.layers.")
                or isinstance(scale, bool) or not isinstance(scale, (int, float))
                or not math.isfinite(scale) or scale <= 0):
            raise ValueError(
                "ActivationConfig: producer names and positive finite global scales are required."
            )
        value = torch.tensor(scale, dtype=torch.float32).item()
        if not math.isfinite(value) or value <= 0:
            raise ValueError("ActivationConfig: global scale is outside the positive FP32 range.")
        normalized[producer] = value
    return normalized


@dataclass
class GPTAQConfig:
    alpha: float = field(default=0.25)
    device: Union[str, torch.device] = field(default="auto")

    def __post_init__(self):
        self.alpha = _validate_finite_float(
            "GPTAQConfig", "alpha", self.alpha, minimum=0.0
        )
        if isinstance(self.device, str):
            if not self.device:
                raise ValueError("GPTAQConfig: `device` must be a non-empty string or torch.device.")
        elif not isinstance(self.device, torch.device):
            raise ValueError("GPTAQConfig: `device` must be a string or torch.device.")


@dataclass
class FOEMConfig:
    r"""Configuration parameters for the FOEM calibration process, including `alpha` and `beta`.

    The parameter `alpha` follows the same definition and role as in GPTAQ.
    Note: although GPTAQ does not explicitly mention this coefficient in the paper,
    its official implementation applies it to the rightmost term of Eq.18.

    The parameter `beta` is introduced by FOEM. Please refer to the paper for details:
    https://ojs.aaai.org/index.php/AAAI/article/view/40123.

    Special cases:
        - alpha = 0, beta = 0:
            Equivalent to GPTQ.
        - alpha > 0, beta = 0:
            Equivalent to GPTAQ. The recommended value for `alpha` is 0.25.
        - alpha = 0, beta > 0:
            Equivalent to FOEM. Empirically, setting `beta` in the range [0.1, 0.25] yields good performance.
        - alpha > 0, beta > 0:
            Equivalent to FOEM + GPTAQ. Using the default best settings
            (alpha = 0.25, beta = 0.2) generally produces strong results,
            although it is not consistently superior to using FOEM alone.

    Args:
        alpha (float, optional): Default is 0.
        beta (float, optional): Default is 0.2.
    """
    alpha: float = field(default=0)
    beta: float = field(default=0.2)
    device: Union[str, torch.device] = field(default="auto")

    def __post_init__(self):
        self.alpha = _validate_finite_float(
            "FOEMConfig", "alpha", self.alpha, minimum=0.0
        )
        self.beta = _validate_finite_float(
            "FOEMConfig", "beta", self.beta, minimum=0.0
        )
        if isinstance(self.device, str):
            if not self.device:
                raise ValueError("FOEMConfig: `device` must be a non-empty string or torch.device.")
        elif not isinstance(self.device, torch.device):
            raise ValueError("FOEMConfig: `device` must be a string or torch.device.")


@dataclass
class G2PTQConfig:
    r"""Configuration for the G2PTQ GPTQ-family solver.

    G2PTQ ("Improving LLM Post-Training Quantization with Generalized Gradient
    Compensation", arXiv:2609.31009) keeps GPTQ's second-order compensation and
    adds an exact first-order term under a block-wise objective. Before each
    Transformer block (or each sequential subset) it refreshes a Fisher-style
    Hessian and the weight gradient, then bounds the first-order step with a
    trust region.

    Args:
        alpha_mse: Trust-region budget for block-wise MSE blocks.
        alpha_kl: Trust-region budget for the final block, which uses KL.
        num_groups: Output-channel groups that share one Hessian (GuidedQuant
            style). ``1`` keeps one Hessian per linear layer.
        kl_last_block: Use the KL objective on the final quantized block when
            logits are reachable; otherwise the final block also uses MSE.
        seed: Seed for the block-refresh Fisher noise and KL label sampling.
            The draws are derived from this seed and the layer index, so a
            repeated run is reproducible without depending on the ambient
            process RNG state.

    The paper autotunes the trust-region budget per block with a grid search
    (Appendix C.2). This port takes the budget from the run configuration
    instead; the paper reports that transferring one optimized threshold
    across bit widths and model variants keeps the average absolute difference
    across layers within 0.4.
    """

    alpha_mse: float = field(default=0.01)
    alpha_kl: float = field(default=0.05)
    num_groups: int = field(default=4)
    kl_last_block: bool = field(default=True)
    seed: int = field(default=0)

    def __post_init__(self):
        self.alpha_mse = _validate_finite_float(
            "G2PTQConfig", "alpha_mse", self.alpha_mse, minimum=0.0
        )
        self.alpha_kl = _validate_finite_float(
            "G2PTQConfig", "alpha_kl", self.alpha_kl, minimum=0.0
        )
        if isinstance(self.num_groups, bool) or not isinstance(self.num_groups, int):
            raise ValueError("G2PTQConfig: `num_groups` must be a positive integer.")
        if self.num_groups < 1:
            raise ValueError("G2PTQConfig: `num_groups` must be a positive integer.")
        if not isinstance(self.kl_last_block, bool):
            raise ValueError("G2PTQConfig: `kl_last_block` must be a boolean.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("G2PTQConfig: `seed` must be a non-negative integer.")
        if self.seed < 0:
            raise ValueError("G2PTQConfig: `seed` must be a non-negative integer.")


@dataclass
class EBSSConfig:
    """Expert-Balanced Self-Sampling search parameters.

    The defaults follow the MoEQuant paper's ablation (``width=4``,
    ``temperature=1.2``) and the paper's 128 x 512 calibration budget.  The
    number of sentences and the generated length stay explicit because the
    paper treats them as inputs to Algorithm 1 rather than tuned constants.
    """

    num_sentences: int = 128
    seq_len: int = 512
    width: int = 4
    temperature: float = 1.2
    seed: int = 0

    def __post_init__(self):
        for name, minimum in (
            ("num_sentences", 1),
            ("seq_len", 1),
            ("width", 1),
            ("seed", 0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"EBSSConfig: `{name}` must be an integer >= {minimum}.")
        self.temperature = _validate_finite_float(
            "EBSSConfig", "temperature", self.temperature, minimum=0.0
        )
        if self.temperature <= 0:
            raise ValueError("EBSSConfig: `temperature` must be > 0.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MoEQuantConfig:
    """MoEQuant calibration controls for GPTQ and AWQ.

    ``agq`` enables Affinity-Guided Quantization (paper Eq. 18).  ``ebss``
    enables Expert-Balanced Self-Sampling (paper Algorithm 1) and replaces the
    caller-provided calibration text with token sequences generated by the
    model itself.  The checkpoint format and ``quant_method`` are unchanged.
    """

    agq: bool = True
    ebss: Optional[EBSSConfig] = None

    def __post_init__(self):
        if not isinstance(self.agq, bool):
            raise TypeError("MoEQuantConfig: `agq` must be a bool.")
        self.ebss = _normalize_ebss(self.ebss)
        if not self.agq and self.ebss is None:
            raise ValueError("MoEQuantConfig: enable `agq`, `ebss`, or both.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agq": self.agq,
            "ebss": self.ebss.to_dict() if self.ebss is not None else None,
        }


def _normalize_ebss(
    value: Optional[Union[EBSSConfig, Dict[str, Any], bool]],
) -> Optional[EBSSConfig]:
    """Normalize ``ebss`` from an object, a dictionary, a boolean, or ``None``."""

    if value is None:
        return None
    if isinstance(value, bool):
        return EBSSConfig() if value else None
    if isinstance(value, dict):
        return EBSSConfig(**value)
    if not isinstance(value, EBSSConfig):
        raise TypeError("MoEQuantConfig: `ebss` must be an EBSSConfig, dictionary, boolean, or None.")
    value.__post_init__()
    return value


def _normalize_moequant(
    value: Optional[Union[MoEQuantConfig, Dict[str, Any], bool]],
) -> Optional[MoEQuantConfig]:
    """Normalize ``moequant`` from an object, a dictionary, a boolean, or ``None``."""

    if value is None:
        return None
    if isinstance(value, bool):
        return MoEQuantConfig() if value else None
    if isinstance(value, dict):
        return MoEQuantConfig(**value)
    if not isinstance(value, MoEQuantConfig):
        raise TypeError("QuantizeConfig: `moequant` must be a MoEQuantConfig, dictionary, boolean, or None.")
    value.__post_init__()
    return value


@dataclass
class JointQConfig:
    r"""Configuration of the JointQ scale-and-integer refinement.

    JointQ (Kimura and Ichikawa, "JointQ: Joint Scale-and-Integer Quantization
    for Large Language Models", arXiv:2611.20384) refines a GPTQ solution by
    optimizing the group scales jointly with the integer assignments while
    keeping the GPTQ checkpoint format. It is nested inside
    :class:`GPTQConfig` the same way ``foem`` and ``gptaq`` are; it is not a
    separate quantization method.

    Args:
        regularization: ``"paper"`` selects the layer-type-specific diagonal
            Tikhonov strengths from Table 6 of the paper for the five settings
            the authors tuned (W4G128, W4 per-channel, W3G128, W3 per-channel
            and W2G32). Any other setting falls back to ``0``. A nonnegative
            float applies that strength to every layer instead.
        eta: exponent of the activation-energy regularizer (paper: ``0.5``).
        adaptive_retry: ``None`` follows the paper: a layer assigned
            ``lambda == 0`` is re-quantized with ``retry_regularization`` when
            its relative weight error reaches ``retry_ratio``. The retry is
            disabled for 2-bit settings. ``True`` or ``False`` overrides that.
        retry_ratio: relative weight-error threshold that triggers the retry.
        retry_regularization: regularization used by the retry.
        tolerance: absolute tolerance of the integer search and of the scale
            re-solve acceptance test.
        inner_stall_fraction: fraction of rows without an improving move that
            stops one group search.
        outer_active_fraction: fraction of active rows below which the layer
            search stops.
        re_solve_low: lower row-selection threshold for the joint scale re-solve.
        re_solve_high: upper row-selection threshold for the joint scale re-solve.
        max_iterations_per_group: cap of one group search; ``None`` uses the
            paper's ``10 * group size``.
        max_passes: safety cap on the number of layer passes.
        device: device of the refinement; ``"auto"`` follows the Hessian.
        dtype: solver precision; ``"float64"`` matches the paper.
    """

    regularization: Union[str, float] = field(default="paper")
    eta: float = field(default=0.5)
    adaptive_retry: Optional[bool] = field(default=None)
    retry_ratio: float = field(default=0.2)
    retry_regularization: float = field(default=0.01)
    tolerance: float = field(default=1e-12)
    inner_stall_fraction: float = field(default=0.1)
    outer_active_fraction: float = field(default=0.1)
    re_solve_low: float = field(default=0.2)
    re_solve_high: float = field(default=0.6)
    max_iterations_per_group: Optional[int] = field(default=None)
    max_passes: int = field(default=100)
    device: Union[str, torch.device] = field(default="auto")
    dtype: str = field(default="float64")

    def meta_payload(self) -> Dict[str, Any]:
        """Return the ``meta.jointq`` mapping written into checkpoints."""

        device = self.device
        return {
            "regularization": self.regularization,
            "eta": self.eta,
            "adaptive_retry": self.adaptive_retry,
            "retry_ratio": self.retry_ratio,
            "retry_regularization": self.retry_regularization,
            "tolerance": self.tolerance,
            "inner_stall_fraction": self.inner_stall_fraction,
            "outer_active_fraction": self.outer_active_fraction,
            "re_solve_low": self.re_solve_low,
            "re_solve_high": self.re_solve_high,
            "max_iterations_per_group": self.max_iterations_per_group,
            "max_passes": self.max_passes,
            "device": device if isinstance(device, str) else str(device),
            "dtype": self.dtype,
        }

    def __post_init__(self):
        if isinstance(self.regularization, str):
            if self.regularization.lower() != "paper":
                raise ValueError(
                    "JointQConfig: `regularization` must be `\"paper\"` or a nonnegative float."
                )
            self.regularization = "paper"
        else:
            self.regularization = _validate_finite_float(
                "JointQConfig", "regularization", self.regularization, minimum=0.0
            )
        self.eta = _validate_finite_float("JointQConfig", "eta", self.eta, minimum=0.0)
        if self.adaptive_retry is not None and not isinstance(self.adaptive_retry, bool):
            raise ValueError("JointQConfig: `adaptive_retry` must be a boolean or None.")
        self.retry_ratio = _validate_finite_float(
            "JointQConfig", "retry_ratio", self.retry_ratio, minimum=0.0
        )
        self.retry_regularization = _validate_finite_float(
            "JointQConfig", "retry_regularization", self.retry_regularization, minimum=0.0
        )
        self.tolerance = _validate_finite_float(
            "JointQConfig", "tolerance", self.tolerance, minimum=0.0
        )
        if self.tolerance <= 0.0:
            raise ValueError("JointQConfig: `tolerance` must be positive.")
        for name in ("inner_stall_fraction", "outer_active_fraction"):
            value = _validate_finite_float(
                "JointQConfig", name, getattr(self, name), minimum=0.0
            )
            if not 0.0 < value <= 1.0:
                raise ValueError(f"JointQConfig: `{name}` must be in (0, 1], got {value!r}.")
            setattr(self, name, value)
        for name in ("re_solve_low", "re_solve_high"):
            value = _validate_finite_float(
                "JointQConfig", name, getattr(self, name), minimum=0.0
            )
            if value > 1.0:
                raise ValueError(f"JointQConfig: `{name}` must be in [0, 1], got {value!r}.")
            setattr(self, name, value)
        if self.re_solve_low >= self.re_solve_high:
            raise ValueError("JointQConfig: `re_solve_low` must be smaller than `re_solve_high`.")
        if self.max_iterations_per_group is not None:
            value = self.max_iterations_per_group
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("JointQConfig: `max_iterations_per_group` must be an integer >= 1 or None.")
        if isinstance(self.max_passes, bool) or not isinstance(self.max_passes, int) or self.max_passes < 1:
            raise ValueError("JointQConfig: `max_passes` must be an integer >= 1.")
        if isinstance(self.device, str):
            if not self.device:
                raise ValueError("JointQConfig: `device` must be a non-empty string or torch.device.")
        elif not isinstance(self.device, torch.device):
            raise ValueError("JointQConfig: `device` must be a string or torch.device.")
        if self.dtype not in ("float64", "float32"):
            raise ValueError("JointQConfig: `dtype` must be `float64` or `float32`.")


@dataclass
class BaseMoERouting:
    pass


MOE_ALL_EXPERTS = "all"


@dataclass
class ExpertsRoutingOverride(BaseMoERouting):
    num_experts_per_tok: Union[int, str] = MOE_ALL_EXPERTS

    def __post_init__(self):
        # Handle string values
        if isinstance(self.num_experts_per_tok, str):
            raw = self.num_experts_per_tok.strip()

            # Numeric string -> int (must be > 0)
            if raw.isdigit():
                value = int(raw)
                if value <= 0:
                    raise ValueError(
                        f"num_experts_per_tok must be a positive int or '{MOE_ALL_EXPERTS}', "
                        f"got '{self.num_experts_per_tok}'"
                    )
                self.num_experts_per_tok = value
                return

            # Normalize keyword string
            value = raw.lower()
            if value != MOE_ALL_EXPERTS:
                raise ValueError(
                    f"num_experts_per_tok must be a positive int or '{MOE_ALL_EXPERTS}', "
                    f"got '{self.num_experts_per_tok}'"
                )

            self.num_experts_per_tok = value
            return

        # Validate integer values
        if not isinstance(self.num_experts_per_tok, int) or self.num_experts_per_tok <= 0:
            raise ValueError(
                f"num_experts_per_tok must be a positive int or '{MOE_ALL_EXPERTS}', "
                f"got {self.num_experts_per_tok}"
            )


# MoE quantization: forward whole calibration dataset to each expert instead of only routed data
# This ensures all experts receive sufficient calibration samples but increases quantization time
_BYPASS_BATCH_SIZE_ERROR = "ExpertsRoutingBypass.batch_size must be a positive int or None"


def normalize_bypass_batch_size(batch_size: Any) -> Optional[int]:
    """Validate ``ExpertsRoutingBypass.batch_size`` and coerce numeric strings.

    The batching runs behind a ``batch_size > 0`` guard in the staged executor,
    so zero or a negative value silently degrades to "one chunk" - the VRAM
    pressure this option exists to avoid. Numeric strings are coerced the same
    way ``ExpertsRoutingOverride`` coerces ``num_experts_per_tok``, so a value
    that came through JSON still works.
    """

    if batch_size is None:
        return None
    if isinstance(batch_size, bool):
        raise ValueError(f"{_BYPASS_BATCH_SIZE_ERROR}, got bool: {batch_size!r}")
    if isinstance(batch_size, str):
        raw = batch_size.strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
        raise ValueError(f"{_BYPASS_BATCH_SIZE_ERROR}, got str: {batch_size!r}")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(
            f"{_BYPASS_BATCH_SIZE_ERROR}, got {type(batch_size).__name__}: {batch_size!r}"
        )
    return batch_size


@dataclass
class ExpertsRoutingBypass(BaseMoERouting):
    # Number of modules to process in a single batch to reduce VRAM pressure during quantization
    # For example, with batch_size=10 and 20 expert modules (gate_proj + up_proj for 10 experts):
    # - First batch processes 10 modules (could be gate_proj for experts 0-9, or a mix depending on sorting)
    # - Second batch processes remaining 10 modules
    batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Number of modules to process in a single batch during MoE quantization. "
                          "Numeric strings are coerced; zero and negatives are rejected."}
    )

    def __post_init__(self):
        self.batch_size = normalize_bypass_batch_size(self.batch_size)


@dataclass
class MoEConfig:
    routing: BaseMoERouting

    def __post_init__(self):
        if not isinstance(self.routing, BaseMoERouting):
            raise ValueError(
                f"routing must be an instance of BaseMoERouting, "
                f"got {type(self.routing).__name__}"
            )

    def routing_bypass(self) -> bool:
        return isinstance(self.routing, ExpertsRoutingBypass)

    def routing_override(self, num_experts: int) -> Union[int, None]:
        """
        Resolve MoE routing top-k override.

        Returns the effective number of experts per token if routing override
        is enabled, otherwise None.

        - "all" resolves to `num_experts`
        - integer value is returned directly
        """
        if isinstance(self.routing, ExpertsRoutingOverride):
            # Resolve "all" to full expert count
            if isinstance(self.routing.num_experts_per_tok, str) and self.routing.num_experts_per_tok.lower().strip() == MOE_ALL_EXPERTS:
                return num_experts

            assert isinstance(self.routing.num_experts_per_tok, int)
            top_k = self.routing.num_experts_per_tok

            # Clamp to valid range and warn user if needed
            if top_k > num_experts:
                log.info(f"MoEConfig: MoE routing override num_experts_per_tok ({top_k}) exceeds "
                    f"num_experts ({num_experts}); clamping to {num_experts}.",)
                top_k = num_experts

            return top_k

        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "routing": {
                "class": self.routing.__class__.__name__,
                **asdict(self.routing),
            }
        }


QUANT_METHOD_FORMAT_MAPPING = {
    METHOD.GPTQ: {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GPTQ_P,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
    },
    # ADMM-Q writes ordinary GPTQ-packed tensors, so it shares that format set.
    METHOD.ADMMQ: {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GPTQ_P,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
    },
    # OSTQuant fuses its transforms before the GPTQ solve, so the exported
    # checkpoint is an ordinary GPTQ layout.
    METHOD.OSTQUANT: {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GPTQ_P,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
    },
    METHOD.FP8: {
        FORMAT.FP8,
    },
    METHOD.BITSANDBYTES: {
        FORMAT.BITSANDBYTES,
    },
    METHOD.EXL3: {
        FORMAT.EXL3,
    },
    METHOD.GGUF: {
        FORMAT.GGUF,
    },
    METHOD.QQQ: {
        FORMAT.QQQ,
    },
    METHOD.AWQ: {
        FORMAT.GEMM,
        FORMAT.GEMV,
        FORMAT.GEMV_FAST,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
        FORMAT.LLM_AWQ,
    },
    METHOD.PARO: {
        FORMAT.PARO,
    },
    METHOD.VPTQ: {
        FORMAT.VPTQ,
    },
    METHOD.MACAQ: {
        FORMAT.MXFP4_MACAQ,
        FORMAT.MXFP4,
    },
    METHOD.NVFP4: {
        FORMAT.NVFP4,
    },
    METHOD.NF12: {
        FORMAT.NF12,
    },
    METHOD.CPTC: {FORMAT.CPTC},
    METHOD.SINQ: {FORMAT.SINQ},
}

GPTQ_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.GPTQ,
    FORMAT.GPTQ_V2,
    FORMAT.GPTQ_P,
    FORMAT.MARLIN,
    FORMAT.BITBLAS,
)
AWQ_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.GEMM,
    FORMAT.GEMV,
    FORMAT.GEMV_FAST,
    FORMAT.MARLIN,
    FORMAT.BITBLAS,
    FORMAT.LLM_AWQ,
)
PARO_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.PARO,
)
# Keep Paro channel-scale clamps configurable so users can relax or
# tighten the safeguard without patching the optimizer code.
PARO_OPT_SCALE_CLAMP_MIN_DEFAULT = 1e-2
PARO_OPT_SCALE_CLAMP_MAX_DEFAULT = 1e2
QQQ_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.QQQ,
)
# FP8 storage layouts this build can read. Not an export target: FP8 is load-only.
FP8_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.FP8,
)
BITSANDBYTES_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.BITSANDBYTES,
)
EXL3_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.EXL3,
)
RTN_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.GPTQ,
    FORMAT.GPTQ_V2,
    FORMAT.GPTQ_P,
    FORMAT.GEMM,
    FORMAT.GEMV,
    FORMAT.GEMV_FAST,
    FORMAT.LLM_AWQ,
)
GGUF_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.GGUF,
)
VPTQ_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.VPTQ,
)
# Per-layer rotations MACaQ supports: the block Hadamard, or none.
MACAQ_ROTATIONS: Tuple[str, ...] = ("hadamard", "none")
# MACaQ reuses `rotation` for its per-layer transform, so checkpoints carry
# it under its own key and leave the shared model-wide `rotation` null.
MACAQ_ROTATION_FIELD = "macaq_rotation"

MACAQ_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.MXFP4_MACAQ,
    FORMAT.MXFP4,
)
NVFP4_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.NVFP4,
)
NF12_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.NF12,
)
TT_BLOCKFLOAT_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.TT_BLOCKFLOAT,
)
SINQ_EXPORT_FORMATS: Tuple[FORMAT, ...] = (
    FORMAT.SINQ,
)
#: Group sizes the native SINQ kernel advertises. The algorithm can normalize
#: any 1D tile, but this first version keeps the same grouped layout as the
#: GPTQ-shaped packer and rejects unadvertised sizes at config time.
SINQ_SUPPORTED_GROUP_SIZES: Tuple[int, ...] = (
    -1,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
)

_UNAMBIGUOUS_EXPORT_METHOD_BY_FORMAT = {
    FORMAT.GPTQ: METHOD.GPTQ,
    FORMAT.GPTQ_V2: METHOD.GPTQ,
    FORMAT.GPTQ_P: METHOD.GPTQ,
    FORMAT.FP8: METHOD.FP8,
    FORMAT.BITSANDBYTES: METHOD.BITSANDBYTES,
    FORMAT.EXL3: METHOD.EXL3,
    FORMAT.GGUF: METHOD.GGUF,
    FORMAT.BITBLAS: METHOD.GPTQ,
    FORMAT.GEMM: METHOD.AWQ,
    FORMAT.GEMV: METHOD.AWQ,
    FORMAT.GEMV_FAST: METHOD.AWQ,
    FORMAT.LLM_AWQ: METHOD.AWQ,
    FORMAT.PARO: METHOD.PARO,
    FORMAT.QQQ: METHOD.QQQ,
    FORMAT.VPTQ: METHOD.VPTQ,
    FORMAT.MXFP4_MACAQ: METHOD.MACAQ,
    FORMAT.MXFP4: METHOD.MACAQ,
    FORMAT.NVFP4: METHOD.NVFP4,
    FORMAT.NF12: METHOD.NF12,
    FORMAT.CPTC: METHOD.CPTC,
    FORMAT.TT_BLOCKFLOAT: METHOD.TT_BLOCKFLOAT,
    FORMAT.SINQ: METHOD.SINQ,
}

# inference only methods should go here
QUANTIZE_BLACK_LIST = {
    # Tenstorrent block-float is a checkpoint format, not a quantization pass.
    # The grid solve runs in `scripts/tt_quantize_blockfloat.py`, which writes
    # codes directly; there is no looper processor that can pack a dense model
    # into it, so asking `quantize()` for it must fail with the documented
    # message instead of producing a weight-only plan with no implementation
    # behind it.
    METHOD.TT_BLOCKFLOAT: "inference-only: use scripts/tt_quantize_blockfloat.py",
}

# compat
QUANT_CONFIG_ARG_SYNONYMS = {
    "w_bit": BITS_FIELD_CODE,

    # QQQ compat
    "wbits": BITS_FIELD_CODE,
    "q_group_size": GROUP_SIZE_FIELD_CODE,

    # AWQ compat
    "version" : FORMAT_FIELD_CODE,

    # map deprecated aliases to canonical fields
    FORMAT_FIELD_CHECKPOINT: FORMAT_FIELD_CODE,
    QUANT_METHOD_FIELD: METHOD_FIELD_CODE,
    "bnb_quant_type": FORMAT_FIELD_CODE,
    "bnb_block_size": "block_size",
    "bnb_compress_statistics": "compress_statistics",
}

# compat (values are negated)
QUANT_CONFIG_ARG_SYNONYMS_NEGATED = {
    # AWQ compat
    "zero_point": SYMMETRIC_FIELD_CODE,
}
DYNAMIC_FIELD_SYNONYMS = {}

# Sentinel used by the dynamic override cache to indicate no pattern matched.
_DYNAMIC_NO_MATCH = object()

# Dynamic configurations are mutable user data.  These wrappers provide an
# O(1) mutation token so the exact-pattern fast path can remain O(1) per lookup
# without ever reusing a result after an in-place edit.
class _TrackedDict(dict):
    """Dict whose nested edits advance one shared root mutation version."""

    def __init__(self, *args, _root=None, **kwargs):
        dict.__init__(self)
        self._root = _root if _root is not None else self
        if self._root is self:
            self._mutation_version = 0
            self._dynamic_lock = threading.RLock()
        if args or kwargs:
            source = dict(*args, **kwargs)
            for key, value in source.items():
                dict.__setitem__(self, key, _track_dynamic_value(value, self._root))
        if self._root is self:
            self._reorder_exclusions_first()

    @staticmethod
    def _is_exclusion_key(key) -> bool:
        return isinstance(key, str) and key.startswith("-:")

    def _reorder_exclusions_first(self):
        """Keep ``-:`` exclusion rules ahead of every positive rule.

        ``dynamic`` resolves first-match in insertion order, so an exclusion
        appended after construction would lose to an earlier positive rule
        while the same rules reloaded from JSON would win (``__post_init__``
        reorders). Normalize the order on every root-level mutation so the
        in-process lookup, the saved JSON and the reloaded config agree.
        """

        items = list(dict.items(self))
        ordered = [item for item in items if self._is_exclusion_key(item[0])]
        ordered.extend(item for item in items if not self._is_exclusion_key(item[0]))
        if [key for key, _ in ordered] == [key for key, _ in items]:
            return
        dict.clear(self)
        for key, value in ordered:
            dict.__setitem__(self, key, value)

    def _touch(self):
        # Nested tracked containers point at the same root, so any edit
        # invalidates fingerprints computed for the complete dynamic config.
        self._root._mutation_version += 1

    def __eq__(self, other):
        return dict.__eq__(self, other)

    __hash__ = None

    def __setitem__(self, key, value):
        with self._root._dynamic_lock:
            dict.__setitem__(self, key, _track_dynamic_value(value, self._root))
            if self._root is self and self._is_exclusion_key(key):
                self._reorder_exclusions_first()
            self._touch()

    def __delitem__(self, key):
        with self._root._dynamic_lock:
            dict.__delitem__(self, key)
            self._touch()

    def clear(self):
        with self._root._dynamic_lock:
            if self:
                dict.clear(self)
                self._touch()

    def pop(self, key, *args):
        with self._root._dynamic_lock:
            value = dict.pop(self, key, *args)
            self._touch()
            return value

    def popitem(self):
        with self._root._dynamic_lock:
            value = dict.popitem(self)
            self._touch()
            return value

    def setdefault(self, key, default=None):
        with self._root._dynamic_lock:
            if key in self:
                return self[key]
            self[key] = default
            return self[key]

    def update(self, *args, **kwargs):
        with self._root._dynamic_lock:
            source = dict(*args, **kwargs)
            for key, value in source.items():
                self[key] = value

    def __ior__(self, other):
        self.update(other)
        return self

    def __deepcopy__(self, memo):
        with self._root._dynamic_lock:
            payload = {copy.deepcopy(key, memo): copy.deepcopy(value, memo) for key, value in self.items()}
            result = _track_dynamic_value(payload, None)
            memo[id(self)] = result
            return result

    def __reduce__(self):
        # Default dict-subclass unpickling inserts items before restoring
        # ``_root``, so __setitem__ would try to touch a missing root. Rebuild
        # the complete tracked subtree from plain containers instead.
        with self._root._dynamic_lock:
            return (_track_dynamic_value, (_untrack_dynamic_value(self), None))


class _TrackedList(list):
    """List counterpart to ``_TrackedDict`` for nested dynamic values."""

    def __init__(self, iterable=(), *, _root=None):
        self._root = _root
        if self._root is None:
            self._root = self
            self._mutation_version = 0
            self._dynamic_lock = threading.RLock()
        list.__init__(self, (_track_dynamic_value(value, self._root) for value in iterable))

    def _touch(self):
        # Use the root token so edits below a dynamic mapping are visible to
        # the same cache-key check as edits to the mapping itself.
        self._root._mutation_version += 1

    def __eq__(self, other):
        return list.__eq__(self, other)

    def __ne__(self, other):
        return list.__ne__(self, other)

    def __setitem__(self, index, value):
        with self._root._dynamic_lock:
            if isinstance(index, slice):
                value = [_track_dynamic_value(item, self._root) for item in value]
            else:
                value = _track_dynamic_value(value, self._root)
            list.__setitem__(self, index, value)
            self._touch()

    def __delitem__(self, index):
        with self._root._dynamic_lock:
            list.__delitem__(self, index)
            self._touch()

    def append(self, value):
        with self._root._dynamic_lock:
            list.append(self, _track_dynamic_value(value, self._root))
            self._touch()

    def extend(self, values):
        with self._root._dynamic_lock:
            list.extend(self, (_track_dynamic_value(value, self._root) for value in values))
            self._touch()

    def __iadd__(self, values):
        self.extend(values)
        return self

    def __imul__(self, count):
        with self._root._dynamic_lock:
            list.__imul__(self, count)
            self._touch()
            return self

    def insert(self, index, value):
        with self._root._dynamic_lock:
            list.insert(self, index, _track_dynamic_value(value, self._root))
            self._touch()

    def pop(self, index=-1):
        with self._root._dynamic_lock:
            value = list.pop(self, index)
            self._touch()
            return value

    def remove(self, value):
        with self._root._dynamic_lock:
            list.remove(self, value)
            self._touch()

    def clear(self):
        with self._root._dynamic_lock:
            if self:
                list.clear(self)
                self._touch()

    def reverse(self):
        with self._root._dynamic_lock:
            list.reverse(self)
            self._touch()

    def sort(self, *args, **kwargs):
        with self._root._dynamic_lock:
            list.sort(self, *args, **kwargs)
            self._touch()

    def __deepcopy__(self, memo):
        with self._root._dynamic_lock:
            result = _track_dynamic_value([copy.deepcopy(value, memo) for value in self], None)
            memo[id(self)] = result
            return result

    def __reduce__(self):
        with self._root._dynamic_lock:
            return (_track_dynamic_value, (_untrack_dynamic_value(self), None))


def _untrack_dynamic_value(value):
    if isinstance(value, dict):
        return {key: _untrack_dynamic_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_untrack_dynamic_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_untrack_dynamic_value(item) for item in value)
    return value


def _track_dynamic_value(value, root):
    # Preserve the user's container shape while sharing one mutation counter
    # across every mutable descendant.
    if isinstance(value, dict):
        tracked = _TrackedDict(_root=root)
        root = tracked._root
        for key, item in value.items():
            dict.__setitem__(tracked, key, _track_dynamic_value(item, root))
        if root is tracked:
            tracked._reorder_exclusions_first()
        return tracked
    if isinstance(value, (list, tuple)):
        tracked = _TrackedList(_root=root)
        root = tracked._root
        for item in value:
            list.append(tracked, _track_dynamic_value(item, root))
        return tracked if isinstance(value, list) else tuple(tracked)
    return value


class _BoundedLRUCache(OrderedDict):
    """Bounded LRU map; callers serialize access with the cache lock."""

    def __init__(self, maxsize: int):
        super().__init__()
        self.maxsize = int(maxsize)
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.peak_size = 0

    def ensure_capacity(self, capacity: int) -> None:
        """Grow for the largest configured working set; never shrink later."""
        if capacity < 1:
            raise ValueError("cache capacity must be positive")
        self.maxsize = max(self.maxsize, int(capacity))

    def resize(self, capacity: int) -> None:
        """Release entries beyond a departed model's reservation."""
        if capacity < 1:
            raise ValueError("cache capacity must be positive")
        self.maxsize = int(capacity)
        while len(self) > self.maxsize:
            self.popitem(last=False)
            self.evictions += 1

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.hits += 1
        super().__delitem__(key)
        super().__setitem__(key, value)
        return value

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            self.misses += 1
            return default

    def clear(self):
        super().clear()
        self.hits = self.misses = self.evictions = self.peak_size = 0
        identity_cache = globals().get("_DYNAMIC_IDENTITY_CACHE")
        if identity_cache is not None and self is not identity_cache:
            OrderedDict.clear(identity_cache)

    def __setitem__(self, key, value):
        if key in self:
            super().__delitem__(key)
        super().__setitem__(key, value)
        while len(self) > self.maxsize:
            self.popitem(last=False)
            self.evictions += 1
        self.peak_size = max(self.peak_size, len(self))


_DYNAMIC_PATTERN_CACHE_MAXSIZE = 256
_DYNAMIC_OVERRIDE_CACHE_MAXSIZE = 8192
_DYNAMIC_EXACT_LOOKUP_CACHE_MAXSIZE = 256
_DYNAMIC_ALL_EXACT_CACHE_MAXSIZE = 256
_DYNAMIC_REGEX_PATTERN_CACHE_MAXSIZE = 256
_DYNAMIC_IDENTITY_CACHE_MAXSIZE = 128

# All five public/internal caches are bounded and keyed by content
# fingerprints.  The identity cache below is only a bounded acceleration layer;
# correctness always requires object identity *and* a mutation token match.
_DYNAMIC_PATTERN_CACHE = _BoundedLRUCache(_DYNAMIC_PATTERN_CACHE_MAXSIZE)
_DYNAMIC_OVERRIDE_CACHE = _BoundedLRUCache(_DYNAMIC_OVERRIDE_CACHE_MAXSIZE)
_DYNAMIC_EXACT_LOOKUP_CACHE = _BoundedLRUCache(_DYNAMIC_EXACT_LOOKUP_CACHE_MAXSIZE)
_DYNAMIC_ALL_EXACT_CACHE = _BoundedLRUCache(_DYNAMIC_ALL_EXACT_CACHE_MAXSIZE)
_DYNAMIC_REGEX_PATTERN_CACHE = _BoundedLRUCache(_DYNAMIC_REGEX_PATTERN_CACHE_MAXSIZE)
_DYNAMIC_IDENTITY_CACHE = _BoundedLRUCache(_DYNAMIC_IDENTITY_CACHE_MAXSIZE)
# Always acquire a tracked root's lock before this shared-plan lock. Matching
# runs after the shared lock is released, so separate configs can match in parallel.
_DYNAMIC_CACHE_LOCK = threading.RLock()


def _dynamic_lock_for(dynamic):
    """Serialize one tracked configuration, or the standalone fallback."""
    if isinstance(dynamic, _TrackedDict):
        return dynamic._root._dynamic_lock
    return _DYNAMIC_CACHE_LOCK


def _dynamic_capacity_for(module_count: int) -> int:
    target = max(_DYNAMIC_OVERRIDE_CACHE_MAXSIZE, (module_count * 5 + 3) // 4)
    return 1 << (target - 1).bit_length()


def _reserved_dynamic_capacity(root) -> int:
    module_count = sum(count for _, count in root._dynamic_model_working_sets.values())
    return max(
        getattr(root, "_dynamic_manual_capacity", _DYNAMIC_OVERRIDE_CACHE_MAXSIZE),
        _dynamic_capacity_for(module_count),
    )


def configure_dynamic_override_cache(*, module_count: int,
                                     layer_count: Optional[int] = None,
                                     expert_count: Optional[int] = None,
                                     dynamic=None) -> int:
    """Reserve 25% headroom for a tracked config or standalone fallback."""
    if module_count < 0:
        raise ValueError("module_count must be non-negative")
    capacity = _dynamic_capacity_for(module_count)
    with _dynamic_lock_for(dynamic):
        cache = _dynamic_override_cache_for(dynamic)
        if isinstance(dynamic, _TrackedDict):
            root = dynamic._root
            root._dynamic_manual_capacity = max(
                getattr(root, "_dynamic_manual_capacity", _DYNAMIC_OVERRIDE_CACHE_MAXSIZE), capacity,
            )
        cache.ensure_capacity(capacity)
        capacity = cache.maxsize
    log.debug(
        "Dynamic cache: modules=%s layers=%s experts/layer=%s override capacity=%s",
        module_count, layer_count, expert_count, capacity,
    )
    return capacity


def _dynamic_override_cache_for(dynamic) -> _BoundedLRUCache:
    """Tie resolved results to a tracked dynamic mapping's lifetime."""
    if not isinstance(dynamic, _TrackedDict):
        return _DYNAMIC_OVERRIDE_CACHE
    root = dynamic._root
    with root._dynamic_lock:
        cache = getattr(root, "_dynamic_override_cache", None)
        if cache is None:
            cache = _BoundedLRUCache(_DYNAMIC_OVERRIDE_CACHE_MAXSIZE)
            root._dynamic_override_cache = cache
        reservations = getattr(root, "_dynamic_model_working_sets", None)
        if reservations:
            # Prune under the root lock on access. A weakref callback acquiring
            # this lock could deadlock if GC ran while another lock was held.
            expired = [model_id for model_id, (model_ref, _) in reservations.items() if model_ref() is None]
            if expired:
                for model_id in expired:
                    del reservations[model_id]
                cache.resize(_reserved_dynamic_capacity(root))
        return cache


def _reserve_dynamic_model_working_set(dynamic, model, module_count: int) -> int:
    """Cover all live models sharing one config; prune dead model reservations."""
    root = dynamic._root
    with root._dynamic_lock:
        cache = _dynamic_override_cache_for(dynamic)
        if not hasattr(root, "_dynamic_model_working_sets"):
            root._dynamic_model_working_sets = {}
        model_id = id(model)
        try:
            model_ref = weakref.ref(model)
        except TypeError:
            cache.ensure_capacity(_dynamic_capacity_for(module_count))
            return cache.maxsize
        root._dynamic_model_working_sets[model_id] = (model_ref, module_count)
        cache.resize(_reserved_dynamic_capacity(root))
        return cache.maxsize


def configure_dynamic_override_cache_for_model(
    model, quantize_config, *, layer_modules=None, layer_prefixes=None,
) -> int:
    """Size for physical modules and the expanded dynamic module plan."""
    dynamic = getattr(quantize_config, "dynamic", None)
    if not dynamic or not hasattr(model, "named_modules"):
        return _dynamic_override_cache_for(dynamic).maxsize
    prefixes = set(layer_prefixes or ())
    seen_containers = set()
    physical_count = layer_count = 0
    # Include aliased paths: callers address modules by name, not by identity.
    for name, module in model.named_modules(remove_duplicate=False):
        physical_count += bool(name)
        if name in prefixes and id(module) not in seen_containers:
            seen_containers.add(id(module))
            layer_count += len(module) if isinstance(module, torch.nn.ModuleList) else 1

    # full_layer_modules() expands MoE placeholders even when Transformers keeps
    # the experts in fused tensors and named_modules() exposes no expert leaves.
    relative_names = {
        name.split(":", 1)[0]
        for group in (layer_modules or ()) for name in group if name
    }
    logical_count = len(relative_names) * (layer_count + 1)
    working_set = max(physical_count, logical_count)
    if isinstance(dynamic, _TrackedDict):
        capacity = _reserve_dynamic_model_working_set(dynamic, model, working_set)
        log.debug(
            "Dynamic cache: modules=%s layers=%s override capacity=%s",
            working_set, layer_count, capacity,
        )
    else:
        capacity = configure_dynamic_override_cache(
            module_count=working_set, layer_count=layer_count, dynamic=dynamic,
        )
    log.debug("Dynamic cache: physical modules=%s logical paths=%s", physical_count, logical_count)
    with _dynamic_lock_for(dynamic):
        exact_rules = sum(
            _extract_literal_regex_pattern(pattern[2:] if pattern.startswith(("-:", "+:")) else pattern)
            is not None
            for pattern in dynamic
        )
        rule_count = len(dynamic)
    log.debug(
        "Dynamic cache: dynamic rules=%s regex rules=%s exact rules=%s",
        rule_count, rule_count - exact_rules, exact_rules,
    )
    return capacity


def dynamic_override_cache_stats(dynamic=None) -> Dict[str, int]:
    """Return counters for one tracked config, or the standalone fallback."""
    with _dynamic_lock_for(dynamic):
        cache = _dynamic_override_cache_for(dynamic)
        return {
            "hits": cache.hits,
            "misses": cache.misses,
            "evictions": cache.evictions,
            "peak_size": cache.peak_size,
            "size": len(cache),
            "maxsize": cache.maxsize,
        }


def log_dynamic_override_cache_stats(
    stats_before: Optional[Dict[str, int]] = None, *, dynamic=None,
) -> None:
    stats = dynamic_override_cache_stats(dynamic)
    before = stats_before or {"hits": 0, "misses": 0, "evictions": 0}
    hits = stats["hits"] - before["hits"]
    misses = stats["misses"] - before["misses"]
    evictions = stats["evictions"] - before["evictions"]
    lookups = hits + misses
    hit_rate = 100 * hits / lookups if lookups else 0
    log.debug("Dynamic cache (configuration since snapshot): lookups=%s hits=%s misses=%s evictions=%s "
              "size=%s peak_size=%s capacity=%s hit_rate=%.2f%%",
              lookups, hits, misses, evictions, stats["size"],
              stats["peak_size"], stats["maxsize"], hit_rate)


def _dynamic_value_fingerprint(value):
    """Return a hashable, ordered fingerprint that preserves nested value types."""
    if isinstance(value, Mapping):
        # Mapping insertion order is significant: the first matching pattern
        # wins, including for an otherwise equivalent reordered dictionary.
        return ("mapping", tuple(
            (_dynamic_value_fingerprint(key), _dynamic_value_fingerprint(item))
            for key, item in value.items()
        ), None, None)
    if isinstance(value, list):
        return ("list", tuple(_dynamic_value_fingerprint(item) for item in value), None, None)
    if isinstance(value, tuple):
        return ("tuple", tuple(_dynamic_value_fingerprint(item) for item in value), None, None)
    if isinstance(value, set):
        return ("set", tuple(sorted((_dynamic_value_fingerprint(item) for item in value), key=repr)), None, None)
    if isinstance(value, frozenset):
        return (
            "frozenset",
            tuple(sorted((_dynamic_value_fingerprint(item) for item in value), key=repr)),
            None,
            None,
        )
    if isinstance(value, Enum):
        enum_type = type(value)
        return (
            "enum",
            enum_type.__module__,
            enum_type.__qualname__,
            _dynamic_value_fingerprint(value.value),
        )
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return (type(value).__name__, value, None, None)
    if is_dataclass(value) and not isinstance(value, type):
        # Typed configuration leaves such as ``MSEConfig`` are mutable and are
        # deliberately left untracked by ``_track_dynamic_value``. Fingerprint
        # their fields structurally so an in-place attribute edit changes the
        # content key even when a class overrides ``__repr__``.
        value_type = type(value)
        return (
            "dataclass",
            value_type.__module__,
            value_type.__qualname__,
            tuple((item.name, _dynamic_value_fingerprint(getattr(value, item.name))) for item in fields(value)),
        )
    value_type = type(value)
    return ("object", value_type.__module__, value_type.__qualname__, repr(value))


def _dynamic_has_untracked_leaf(value) -> bool:
    """Return True when ``value`` contains a mutable leaf outside tracking.

    ``_TrackedDict``/``_TrackedList`` advance a shared mutation token for every
    container edit, but typed leaves (for example ``MSEConfig``) are stored as
    plain objects. Such a leaf can be edited in place without changing the
    token, so the identity+version fast path is not a correctness proof for a
    tree that contains one. Primitive and immutable leaves keep the fast path.
    """
    if isinstance(value, Mapping):
        return any(_dynamic_has_untracked_leaf(item) for item in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_dynamic_has_untracked_leaf(item) for item in value)
    if isinstance(value, Enum):
        return False
    return value is not None and not isinstance(value, (bool, int, float, str, bytes))


def _dynamic_fingerprint(dynamic):
    # The canonical representation preserves order, nested content, and value
    # types before hashing it into a compact cache key.
    canonical = repr(_dynamic_value_fingerprint(dynamic)).encode("utf-8")
    return hashlib.sha256(canonical).digest()


def _dynamic_requires_content_key(dynamic) -> bool:
    """Cache whether one tracked tree contains an untracked mutable leaf.

    The answer only changes when the tracked container token advances, so it is
    memoized on the root. Typed-leaf edits intentionally do not advance the
    token; the memoized ``True`` then keeps every lookup content-keyed.
    """
    root = dynamic._root
    token = root._mutation_version
    cached = getattr(root, "_dynamic_content_key_cache", None)
    if cached is not None and cached[0] == token:
        return cached[1]
    requires_content_key = _dynamic_has_untracked_leaf(dynamic)
    root._dynamic_content_key_cache = (token, requires_content_key)
    return requires_content_key


def _dynamic_cache_key(dynamic):
    if isinstance(dynamic, _TrackedDict):
        with dynamic._root._dynamic_lock:
            identity_key = id(dynamic)
            version = dynamic._root._mutation_version
            # Typed leaves can be edited in place without advancing the
            # container token, so only a tree made entirely of tracked
            # containers and immutable leaves may use the identity shortcut.
            content_keyed = _dynamic_requires_content_key(dynamic)
            with _DYNAMIC_CACHE_LOCK:
                if not content_keyed:
                    record = _DYNAMIC_IDENTITY_CACHE.get(identity_key)
                    if record is not None and record[0]() is dynamic and record[1] == version:
                        # Identity and version checks keep this acceleration safe.
                        return record[2]
                fingerprint = _dynamic_fingerprint(dynamic)
                _DYNAMIC_IDENTITY_CACHE[identity_key] = (weakref.ref(dynamic), version, fingerprint)
                return fingerprint
    # Untracked mappings are still correct; they simply pay fingerprint cost
    # because arbitrary in-place mutations cannot expose a safe O(1) token.
    return _dynamic_fingerprint(dynamic)
_MODULE_INCLUDE_PATTERN_CACHE: Dict[Tuple[str, ...], Tuple[Any, ...]] = {}

def _extract_literal_regex_pattern(raw: str) -> Optional[str]:
    """If `raw` is a regex that matches a single literal string, return that string."""
    # PCRE `.match()` is start-anchored only, so a trailing `$` is required for a
    # true exact full-string match.  A leading `^` is also required to avoid
    # matching arbitrary prefixes.
    if not raw.startswith("^") or not raw.endswith("$"):
        return None
    raw = raw[1:-1]
    out = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\":
            if i + 1 >= n:
                return None
            nxt = raw[i + 1]
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
            if nxt.isalnum():
                # Regex escape such as \d, \w, \1, \x, etc.
                return None
            # Escaped special character -> literal.
            out.append(nxt)
            i += 2
            continue
        if ch in ".^$*+?{}[]()|":
            return None
        out.append(ch)
        i += 1
    return "".join(out)


def _get_dynamic_patterns(dynamic: Dict[str, Dict[str, Any]]):
    """Return a stable compiled matching plan for this dynamic mapping."""

    with _dynamic_lock_for(dynamic):
        cache_key = _dynamic_cache_key(dynamic)
        with _DYNAMIC_CACHE_LOCK:
            patterns = _DYNAMIC_PATTERN_CACHE.get(cache_key)
            exact_lookup = _DYNAMIC_EXACT_LOOKUP_CACHE.get(cache_key)
            all_exact = _DYNAMIC_ALL_EXACT_CACHE.get(cache_key)
            regex_patterns = _DYNAMIC_REGEX_PATTERN_CACHE.get(cache_key)
            if (patterns is not None and exact_lookup is not None
                    and all_exact is not None and regex_patterns is not None):
                return exact_lookup, all_exact, regex_patterns

            patterns = []
            exact_lookup = {}
            regex_patterns = []
            all_exact = True
            if dynamic is not None:
                for index, (pattern, overrides) in enumerate(dynamic.items()):
                    # Cache entries own snapshots, so later edits cannot change them.
                    override_snapshot = copy.deepcopy(dict(overrides))
                    is_negative = pattern.startswith("-:")
                    raw = pattern[2:] if pattern.startswith(("-:", "+:")) else pattern
                    exact_literal = _extract_literal_regex_pattern(raw)
                    if exact_literal is None:
                        all_exact = False
                        try:
                            compiled = pcre.compile(raw)
                        except Exception as exc:
                            raise ValueError(f"QuantizeConfig: invalid dynamic pattern `{pattern}`") from exc
                        regex_patterns.append((index, is_negative, compiled, override_snapshot))
                    else:
                        compiled = None
                        if exact_literal not in exact_lookup:
                            exact_lookup[exact_literal] = (
                                index,
                                False if is_negative else override_snapshot,
                            )
                    patterns.append((is_negative, compiled, override_snapshot, exact_literal, index))
            _DYNAMIC_PATTERN_CACHE[cache_key] = patterns
            _DYNAMIC_EXACT_LOOKUP_CACHE[cache_key] = exact_lookup
            _DYNAMIC_ALL_EXACT_CACHE[cache_key] = all_exact
            _DYNAMIC_REGEX_PATTERN_CACHE[cache_key] = regex_patterns
            return exact_lookup, all_exact, regex_patterns


def _get_module_include_patterns(patterns: Tuple[str, ...]) -> Tuple[Any, ...]:
    """Compile and cache ordered positive module-include patterns."""

    cached = _MODULE_INCLUDE_PATTERN_CACHE.get(patterns)
    if cached is not None:
        return cached

    compiled = []
    for pattern in patterns:
        try:
            compiled.append(pcre.compile(pattern))
        except Exception as exc:
            raise ValueError(f"EXL3Config: invalid module_include pattern `{pattern}`") from exc
    result = tuple(compiled)
    _MODULE_INCLUDE_PATTERN_CACHE[patterns] = result
    return result

def _match_dynamic_rule(
    dynamic: Dict[str, Dict[str, Any]],
    module_name: str,
) -> Tuple[Optional[str], Union[Dict[str, Any], bool, None]]:
    """Return the first rule and its cached payload while the caller holds the dynamic lock."""
    patterns = list(dynamic.keys())
    exact_lookup, all_exact, regex_patterns = _get_dynamic_patterns(dynamic)
    exact_entry = exact_lookup.get(module_name)
    if all_exact:
        if exact_entry is None:
            return None, None
        return patterns[exact_entry[0]], exact_entry[1]

    best_index = exact_entry[0] if exact_entry is not None else None
    for index, is_negative, compiled, overrides in regex_patterns:
        if best_index is not None and index > best_index:
            break
        if compiled.match(module_name):
            return patterns[index], False if is_negative else overrides
    if exact_entry is not None:
        return patterns[best_index], exact_entry[1]
    return None, None


def _cached_dynamic_rule(dynamic, module_name):
    """Read or publish one ordered match under the dynamic configuration lock."""
    cache_key = _dynamic_cache_key(dynamic)
    override_cache = _dynamic_override_cache_for(dynamic)
    lookup_key = (cache_key, module_name)
    result = override_cache.get(lookup_key, _DYNAMIC_NO_MATCH)
    if result is _DYNAMIC_NO_MATCH:
        result = _match_dynamic_rule(dynamic, module_name)
        override_cache[lookup_key] = result
    return result


def _resolve_dynamic_override(
    dynamic: Dict[str, Dict[str, Any]],
    module_name: str,
) -> Union[Dict[str, Any], bool, None]:
    """Return the first matching dynamic override dict, False for negative, or None."""

    def clone_result(value):
        # Dynamic configs with equal content intentionally share cache entries.
        # Never expose a cached mutable payload to callers, including nested
        # containers returned by dynamic_get(module, key).
        if value is None or value is False:
            return value
        return copy.deepcopy(value)

    if dynamic is None:
        return None

    with _dynamic_lock_for(dynamic):
        _, matched = _cached_dynamic_rule(dynamic, module_name)
        return clone_result(matched)

def dict_scale_dtype_to_str(d: Dict[str, Any]) -> None:
    """
    Checks whether the passed dictionary and its nested dicts have a *scale_dtype* key and if it's not None,
    converts torch.dtype to a string of just the type. For example, `torch.float32` get converted into *"float32"*
    string, which can then be stored in the json format.
    """
    if d.get("scale_dtype", None) is not None and not isinstance(d["scale_dtype"], str):
        d["scale_dtype"] = str(d["scale_dtype"]).split(".")[1]
    for value in d.values():
        if isinstance(value, dict):
            dict_scale_dtype_to_str(value)


# Accepted payload fields and constructor converters per smoother type. The
# dict/JSON parser and the protocol compiler share this table, so a new
# smoother field cannot be accepted on one path and dropped on the other.
# Defaults are read from the dataclasses themselves: `GPTQConfig(smoother=
# "mad")` used to hard-code ``k=3.0`` while ``SmoothMAD()`` defaults to 2.75.
_SMOOTH_METHOD_BUILDERS = {
    "percentile": (SmoothPercentile, {"percentile": float}),
    "percentile_asym": (SmoothPercentileAsymmetric, {"low": float, "high": float}),
    "percentile_asymmetric": (SmoothPercentileAsymmetric, {"low": float, "high": float}),
    "mad": (SmoothMAD, {"k": float}),
    "mse": (SmoothMSE, {"steps": int, "maxshrink": float}),
    "outlier": (SmoothOutlier, {"pct": float}),
    "softnorm": (SmoothSoftNorm, {"k": float}),
    "log": (SmoothLog, {"percentile": float, "mu": float}),
    "rowcol": (SmoothRowCol, {"axis": str}),
}
_SMOOTH_METHOD_FIELDS: Dict[str, Tuple[str, ...]] = {
    method_type: tuple(converters)
    for method_type, (_, converters) in _SMOOTH_METHOD_BUILDERS.items()
}
_SMOOTH_METHOD_FIELDS["none"] = ()
_SMOOTH_METHOD_COMMON_FIELDS = ("type", "name", "group_size_threshold")


def _smooth_method_default(cls, field_name: str) -> Any:
    """Read a smoother dataclass default so the dict path cannot drift."""

    for field_info in fields(cls):
        if field_info.name == field_name:
            return field_info.default
    raise KeyError(f"{cls.__name__} has no field `{field_name}`.")


def _smooth_method_allowed_fields(method_type: str, *, allow_name: bool = True) -> Tuple[str, ...]:
    common = tuple(
        key for key in _SMOOTH_METHOD_COMMON_FIELDS if allow_name or key != "name"
    )
    return tuple(dict.fromkeys((*common, *_SMOOTH_METHOD_FIELDS[method_type])))


def _reject_unknown_payload_keys(
    owner: str,
    context: str,
    payload: Mapping[str, Any],
    allowed: Tuple[str, ...],
) -> None:
    """Reject a key the payload owner never reads, with a close-match hint."""

    unknown = sorted(str(key) for key in payload if key not in allowed)
    if not unknown:
        return
    details = []
    for key in unknown:
        matches = difflib.get_close_matches(key, sorted(allowed), n=1)
        details.append(f"`{key}`" + (f" (did you mean `{matches[0]}`?)" if matches else ""))
    accepted = ", ".join(f"`{key}`" for key in sorted(allowed))
    raise TypeError(
        f"{owner}: unknown {context} key(s): "
        + ", ".join(details)
        + f". Accepted {context} keys: {accepted}."
    )


def _smooth_method_type(payload: Mapping[str, Any], *, owner: str = "QuantizeConfig") -> str:
    """Return the normalized smoother type, requiring an explicit one.

    A dict without ``type``/``name`` used to return ``None`` from the builder,
    which disabled smoothing while the caller believed it was configured.
    """

    raw = payload.get("type") or payload.get("name")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        hints = []
        for key in payload:
            matches = difflib.get_close_matches(str(key), ["type", "name"], n=1)
            if matches:
                hints.append(f"`{key}` (did you mean `{matches[0]}`?)")
        hint_text = f" Unknown key(s): {', '.join(hints)}." if hints else ""
        raise ValueError(
            f"{owner}: smoother dicts require a `type` field (for example "
            "`{\"type\": \"mad\", \"k\": 2.75}`); without it smoothing is silently disabled."
            + hint_text
        )
    return str(raw).strip().lower()


def _validate_smooth_method_payload(
    payload: Mapping[str, Any],
    *,
    owner: str = "QuantizeConfig",
    allow_name: bool = True,
) -> str:
    """Validate one smoother dict and return its normalized type."""

    method_type = _smooth_method_type(payload, owner=owner)
    if method_type not in _SMOOTH_METHOD_FIELDS:
        matches = difflib.get_close_matches(method_type, sorted(_SMOOTH_METHOD_FIELDS), n=1)
        hint = f" (did you mean `{matches[0]}`?)" if matches else ""
        raise ValueError(f"{owner}: Unknown smooth type `{method_type}`{hint}.")
    _reject_unknown_payload_keys(
        owner,
        f"`{method_type}` smooth method",
        payload,
        _smooth_method_allowed_fields(method_type, allow_name=allow_name),
    )
    return method_type


def _build_smooth_method_from_dict(payload: Dict[str, Any]) -> Optional[SmoothMethod]:
    method_type = _validate_smooth_method_payload(payload)
    if method_type == "none":
        return None

    cls, converters = _SMOOTH_METHOD_BUILDERS[method_type]
    threshold = payload.get("group_size_threshold")
    if threshold is None:
        threshold = _smooth_method_default(cls, "group_size_threshold")
    kwargs = {
        name: converter(payload.get(name, _smooth_method_default(cls, name)))
        for name, converter in converters.items()
    }
    return cls(group_size_threshold=int(threshold), **kwargs)


def _parse_smooth_method(setting: Any) -> Optional[SmoothMethod]:
    if setting is None:
        return None
    if isinstance(setting, SmoothMethod):
        return setting
    if isinstance(setting, str):
        return _build_smooth_method_from_dict({"type": setting})
    if isinstance(setting, dict):
        return _build_smooth_method_from_dict(setting)
    raise ValueError("QuantizeConfig: `fallback.smooth` must be a SmoothMethod, string, or dict.")


def _serialize_smooth_method(method: Optional[SmoothMethod]) -> Optional[Dict[str, Any]]:
    if method is None:
        return None

    payload = {"type": method.name, "group_size_threshold": method.group_size_threshold}
    if isinstance(method, SmoothPercentile):
        payload["percentile"] = method.percentile
    elif isinstance(method, SmoothPercentileAsymmetric):
        payload["low"] = method.low
        payload["high"] = method.high
    elif isinstance(method, SmoothMAD):
        payload["k"] = method.k
    elif isinstance(method, SmoothMSE):
        payload["steps"] = method.steps
        payload["maxshrink"] = method.maxshrink
    elif isinstance(method, SmoothOutlier):
        payload["pct"] = method.pct
    elif isinstance(method, SmoothSoftNorm):
        payload["k"] = method.k
    elif isinstance(method, SmoothLog):
        payload["percentile"] = method.percentile
        payload["mu"] = method.mu
    elif isinstance(method, SmoothRowCol):
        payload["axis"] = method.axis
    return payload


def _serialize_dynamic_override_value(value: Any) -> Any:
    """Return a JSON-safe form for one per-module ``dynamic`` override value.

    ``dynamic`` accepts typed objects per module -- ``Fallback``, ``MSEConfig``,
    ``SmootherConfig``/``SmoothMethod``, ``torch.dtype`` and enums -- because the
    processors normalize them before use. Serialization used to copy them
    through untouched, so ``to_dict()``/``save_pretrained()`` failed with a
    ``TypeError`` from ``json.dumps`` after quantization had already finished.
    """

    if isinstance(value, torch.dtype):
        return str(value).split(".")[-1]
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return _serialize_dynamic_override_value(asdict(value))
    if isinstance(value, Mapping):
        return {key: _serialize_dynamic_override_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_dynamic_override_value(item) for item in value]
    return value


def _normalize_smoother_config(
    payload: Optional[Union[SmootherConfig, SmoothMethod, Dict[str, Any], str]]
) -> Optional[SmootherConfig]:
    if payload is None:
        return None
    if isinstance(payload, SmootherConfig):
        return payload
    if isinstance(payload, dict):
        if "type" in payload or "name" in payload:
            return SmootherConfig(smooth=payload)
        if "smooth" in payload:
            _reject_unknown_payload_keys(
                "QuantizeConfig", "smoother", payload, ("smooth",)
            )
            return SmootherConfig(smooth=payload.get("smooth"))
        # Neither accepted shape is identified. Check against the union so a
        # misspelled wrapper key such as `smoth` gets a close-match hint.
        _reject_unknown_payload_keys(
            "QuantizeConfig",
            "smoother",
            payload,
            ("smooth", "type", "name", "group_size_threshold"),
        )
        return SmootherConfig(smooth=payload)
    return SmootherConfig(smooth=payload)


def _normalize_preprocessor_config(payload: Any) -> BasePreProcessorConfig:
    if isinstance(payload, BasePreProcessorConfig):
        return payload
    if isinstance(payload, SmoothMethod):
        return SmootherConfig(smooth=payload)
    if isinstance(payload, str):
        normalized = payload.strip().lower()
        if normalized == PreProcessorCode.SMOOTHER.value:
            return SmootherConfig(smooth=None)
        if normalized == PreProcessorCode.AUTO_MODULE_DECODER.value:
            return AutoModuleDecoderConfig()
        if normalized == PreProcessorCode.TENSOR_PARALLEL_PADDER.value:
            return TensorParallelPadderConfig()
        return SmootherConfig(smooth=payload)
    if isinstance(payload, dict):
        code = str(payload.get("code", "")).strip().lower()
        if code == PreProcessorCode.AUTO_MODULE_DECODER.value:
            return AutoModuleDecoderConfig(
                source_dtype=payload.get("source_dtype", "auto"),
                target_dtype=payload.get("target_dtype", torch.bfloat16),
            )
        if code == PreProcessorCode.TENSOR_PARALLEL_PADDER.value:
            return TensorParallelPadderConfig()
        if code and code != PreProcessorCode.SMOOTHER.value:
            raise ValueError(f"QuantizeConfig: unsupported preprocessor code `{code}`.")
        if code == PreProcessorCode.SMOOTHER.value:
            _reject_unknown_payload_keys(
                "QuantizeConfig", "smoother preprocessor", payload, ("code", "smooth")
            )
            return SmootherConfig(smooth=payload.get("smooth"))
        return _normalize_smoother_config(payload)
    raise ValueError("QuantizeConfig: `preprocessors` entries must be preprocessor configs, smooth configs, dicts, or strings.")


def _normalize_preprocessors(payload: Optional[List[Any]]) -> List[BasePreProcessorConfig]:
    if payload is None:
        return []
    if not isinstance(payload, list):
        raise ValueError("QuantizeConfig: `preprocessors` must be a list or None.")
    return [_normalize_preprocessor_config(item) for item in payload]


def _validate_unique_preprocessors(preprocessors: List[BasePreProcessorConfig]) -> None:
    codes_seen = set()
    for preprocessor in preprocessors:
        if preprocessor.code in codes_seen:
            raise ValueError(f"QuantizeConfig: duplicate preprocessor `{preprocessor.code}` is not allowed.")
        codes_seen.add(preprocessor.code)


def _exact_rank_pattern(module_name: str) -> str:
    """Return a `rank_pattern` key that selects exactly one module name.

    PEFT wraps every key as `(.*\\.)?(key)$`, and that optional prefix group
    anchors the match at a dot boundary. Escaping the full dotted name is
    therefore enough: no leading `^`, which the wrapper group would invalidate
    for names that carry a `base_model.model.` prefix.
    """

    return re.escape(module_name)


def _select_dynamic_value(overrides: Mapping, key: Optional[str], default: Any, sub_key: Optional[str]) -> Any:
    if key is None:
        return overrides
    if key in overrides:
        value = overrides[key]
    elif key in DYNAMIC_FIELD_SYNONYMS:
        value = next(
            (overrides[legacy_key] for legacy_key in DYNAMIC_FIELD_SYNONYMS[key] if legacy_key in overrides),
            default,
        )
    else:
        return default

    if sub_key:
        if isinstance(value, Mapping):
            return value.get(sub_key, default)
        log.info("QuantConfig: Dynamic `sub_key`: `%s` failed extraction from `sub_value`: `%s`", sub_key, value)
        return default
    return value


def dynamic_get(dynamic: Dict[str, Dict[str, Union[int, bool]]], module_name: str, key: str = None,
                default: Union[int, bool] = None, sub_key: str = None) -> Union[Dict, int, bool]:

    if dynamic is None:
        return default

    overrides = _resolve_dynamic_override(dynamic, module_name)
    if overrides is False:
        return False
    if overrides is None:
        return default

    return _select_dynamic_value(overrides, key, default, sub_key)


def _unescape_module_pattern(pattern: str) -> Optional[str]:
    """Return `pattern` as a plain module name when it is a pure literal regex.

    `pcre.escape` (used for runtime-pruned modules) escapes every module-name
    character, so `model\\.layers\\.0\\.down_proj` names the module
    `model.layers.0.down_proj`.  Patterns that use regex syntax (anchors,
    quantifiers, alternation, character classes, or `\\d`-style escapes) are
    not plain names and are returned as ``None``.
    """

    if any(character in pattern for character in "*+?[](){}|^$"):
        return None
    out: List[str] = []
    index = 0
    while index < len(pattern):
        character = pattern[index]
        if character != "\\":
            out.append(character)
            index += 1
            continue
        if index + 1 >= len(pattern):
            return None
        escaped = pattern[index + 1]
        if escaped.isalnum():
            # Regex escape such as \d, \w, \1, \x, etc.
            return None
        if escaped not in "\\^$*+?{}[]()|.":
            return None
        out.append(escaped)
        index += 2
    return "".join(out)


def _dynamic_exclusion_patterns(dynamic, extra=()) -> List[str]:
    """Return the plain module names of every literal `-:` dynamic rule.

    The `-:` prefix is GPT-QModel's own exclusion marker; HF Transformers and
    vLLM read a plain pattern list from `modules_to_not_convert`.  Runtime-pruned
    modules are recorded as `pcre.escape(name)`; vLLM compares these entries as
    substrings, so pure-literal regexes are unescaped back to module names.
    Rules that still contain regex syntax cannot be consumed by those loaders;
    they are omitted here and resolved against the saved model by
    `AWQConfig.resolve_excluded_modules`.
    """

    patterns: List[str] = []
    for pattern in list(dynamic or ()) + list(extra or ()):
        if not isinstance(pattern, str) or not pattern.startswith("-:"):
            continue
        raw = pattern[2:]
        if not raw:
            continue
        literal = _unescape_module_pattern(raw)
        if literal is None:
            continue
        if literal not in patterns:
            patterns.append(literal)
    return patterns


# Third-party producers record module exclusions outside `dynamic`.  AutoAWQ /
# HF `AwqConfig` use `modules_to_not_convert`, llm-compressor uses `ignore`,
# and Optimum's GPTQ path uses `modules_in_block_to_quantize` (an inclusion
# list).  Fold the two exclusion lists into `-:` dynamic rules so the loader
# has one authoritative decision surface; the inclusion list needs the module
# tree and is applied by the loader.
_EXTERNAL_EXCLUSION_KEYS = ("modules_to_not_convert", "ignore")
_EXTERNAL_INCLUSION_KEY = "modules_in_block_to_quantize"


def _external_string_list(value: Any) -> List[str]:
    """Flatten a producer's string / list-of-strings / list-of-lists value."""

    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if not isinstance(value, (list, tuple)):
        return []
    result: List[str] = []
    for item in value:
        if isinstance(item, str):
            if item:
                result.append(item)
        elif isinstance(item, (list, tuple)):
            result.extend(entry for entry in item if isinstance(entry, str) and entry)
    return result


_EXTERNAL_REGEX_PREFIX = "re:"
_EXTERNAL_NAME_PREFIX = r"(?:^|.*\.)"


def _external_exclusion_name_pattern(name: str) -> Optional[str]:
    r"""Return a module-boundary regex that also matches `name`'s children.

    Producer keys name modules (``visual``, ``model.layers.0.``); HF matches
    them at module boundaries and AutoAWQ / vLLM as substrings, so a parent
    name must exclude its descendants.  ``dynamic`` matching is start-anchored,
    hence the leading ``(?:^|.*\.)``.
    """

    name = name.rstrip(".")
    if not name:
        return None
    return _EXTERNAL_NAME_PREFIX + re.escape(name) + r"(?:\..*)?$"


def _external_export_pattern(pattern: str) -> str:
    """Return the spelling to publish in `modules_to_not_convert`.

    llm-compressor's ``re:`` prefix is not part of the regex it protects, and
    HF / vLLM consume this list as names/patterns, so drop it on export.  A
    pure-literal regex (an escaped module name) becomes the plain name.
    """

    pattern = pattern.strip()
    if pattern.startswith(_EXTERNAL_REGEX_PREFIX):
        pattern = pattern[len(_EXTERNAL_REGEX_PREFIX):].strip()
    literal = _unescape_module_pattern(pattern)
    return pattern if literal is None else literal


def _external_exclusion_dynamic_pattern(pattern: str) -> Optional[str]:
    r"""Translate one producer exclusion into a `dynamic` matching pattern.

    AutoAWQ / HF / vLLM compare these entries as module-name substrings, while
    `dynamic` rules are exact literals or start-anchored regexes.  Plain names
    become a module-boundary regex that covers children
    (``(?:^|.*\.)visual(?:\..*)?$``); llm-compressor's ``re:`` prefix is
    stripped and the regex kept verbatim; anything else that already contains
    regex metacharacters is kept verbatim.
    """

    pattern = pattern.strip()
    if not pattern:
        return None
    if pattern.startswith(_EXTERNAL_REGEX_PREFIX):
        regex = pattern[len(_EXTERNAL_REGEX_PREFIX):].strip()
        if not regex:
            return None
        try:
            pcre.compile(regex)
        except Exception:
            return _external_exclusion_name_pattern(regex)
        return regex
    # A dot is ambiguous: it is both a module separator and a regex wildcard.
    # Producer keys name modules, so treat dotted plain names as literals and
    # only keep patterns with explicit regex syntax.
    if any(character in pattern for character in "*+?[](){}|^$\\"):
        try:
            pcre.compile(pattern)
            return pattern
        except Exception:
            # Producers also emit glob-style entries (e.g. `*.mlp.down_proj`).
            # Fall back to a glob-to-regex suffix instead of rejecting the
            # whole checkpoint over one unparsable pattern.
            glob_parts = pattern.split("*")
            return _EXTERNAL_NAME_PREFIX + r".*".join(re.escape(part) for part in glob_parts) + r"(?:\..*)?$"
    return _external_exclusion_name_pattern(pattern)


def _apply_external_checkpoint_module_filters(
    config: "BaseQuantizeConfig",
    exclusion_patterns: List[str],
    inclusion_patterns: Optional[List[str]],
) -> None:
    """Attach producer-declared exclusions/inclusions to a parsed config."""

    patterns = list(dict.fromkeys(exclusion_patterns))
    # `AWQConfig` keeps the compatibility field; preserve it as an exclusion
    # source as well so a config constructed without the parser still honors it.
    patterns = list(dict.fromkeys(
        patterns + _external_string_list(getattr(config, "modules_to_not_convert", None))
    ))
    if patterns:
        derived = []
        for pattern in patterns:
            dynamic_pattern = _external_exclusion_dynamic_pattern(pattern)
            if dynamic_pattern is not None:
                derived.append(dynamic_pattern)
        if derived:
            # Exclusions are authoritative and must win first-match resolution.
            merged: Dict[str, Any] = {}
            for dynamic_pattern in derived:
                merged[f"-:{dynamic_pattern}"] = {}
            for pattern, override in (config.dynamic or {}).items():
                merged.setdefault(pattern, override)
            config.dynamic = merged
        # Keep the producer's spelling (minus the `re:` marker) for export so
        # `modules_to_not_convert` stays usable by HF / vLLM, while `dynamic`
        # carries the derived module-boundary regex.
        exported = list(dict.fromkeys(
            value for value in (_external_export_pattern(pattern) for pattern in patterns) if value
        ))
        config._external_exclusion_patterns = tuple(exported)
        if getattr(config, "modules_to_not_convert", None):
            config.modules_to_not_convert = exported
    if inclusion_patterns is not None:
        config._external_module_inclusions = tuple(dict.fromkeys(inclusion_patterns))


def _checkpoint_dynamic_exclusions(dynamic: Any) -> "OrderedDict[str, Any]":
    """Return the literal `-:` rules of a `dynamic` map, preserving order."""

    if not isinstance(dynamic, Mapping):
        return OrderedDict()
    return OrderedDict(
        (pattern, override)
        for pattern, override in dynamic.items()
        if isinstance(pattern, str) and pattern.startswith("-:")
    )


def _checkpoint_declared_exclusions(payload: Any) -> "OrderedDict[str, Any]":
    """Return every exclusion a metadata payload declares, normalized.

    A parsed `AWQConfig` has already folded its compatibility exclusion lists
    (`modules_to_not_convert`, and the Optimum/llm-compressor `ignore` key —
    see `_EXTERNAL_EXCLUSION_KEYS`) into derived `-:` rules
    (`AWQConfig.__post_init__`).  The raw `config.json` payload has not been
    through that step, so translate those lists the same way before comparing.
    Without this every checkpoint whose two metadata files are byte-identical
    still looks drifted, because the derived rules only exist on the parsed
    side.
    """

    if not isinstance(payload, Mapping):
        return OrderedDict()
    exclusions = _checkpoint_dynamic_exclusions(payload.get("dynamic"))
    for key in _EXTERNAL_EXCLUSION_KEYS:
        for name in _external_string_list(payload.get(key)):
            pattern = _external_exclusion_dynamic_pattern(name)
            if pattern is not None:
                exclusions.setdefault(f"-:{pattern}", {})
    return exclusions


def _reconcile_checkpoint_dynamic_exclusions(
    config: "BaseQuantizeConfig",
    checkpoint_dir: str,
    primary_config_filename: str,
) -> None:
    """Honor `-:` exclusions declared by either checkpoint metadata file.

    GPT-QModel writes the same quantization payload to `quantize_config.json`
    and to `config.json`'s `quantization_config`, and `from_pretrained` reads
    only the first file that exists (`quantize_config.json` wins). Older
    writers and hand-edited checkpoints can disagree: the published
    Qwen1.5 dynamic checkpoint declares `-:model\\.layers\\.2\\..*` only in
    `config.json`, so a load demanded packed weights for a layer the
    checkpoint stored dense. Exclusions are additive and authoritative in
    `dynamic`, so union them (primary first) and warn about the drift instead
    of silently dropping either file's decision. Positive overrides stay from
    the primary file so a stale `config.json` cannot retune bits/group_size.
    """

    if primary_config_filename == "config.json":
        return
    config_path = join(checkpoint_dir, "config.json")
    if not os.path.isfile(config_path):
        return
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            transformers_config = json.load(handle)
    except (OSError, ValueError):
        log.warn(
            f"QuantizeConfig: Could not read `config.json` in {checkpoint_dir!r} while reconciling "
            f"`dynamic` exclusions; continuing with `{primary_config_filename}`."
        )
        return
    quantization_config = (
        transformers_config.get("quantization_config")
        if isinstance(transformers_config, dict)
        else None
    )
    if not isinstance(quantization_config, dict):
        return

    primary_exclusions = _checkpoint_dynamic_exclusions(getattr(config, "dynamic", None))
    # Compare like with like: the parsed sidecar carries rules derived from
    # `modules_to_not_convert`, so translate the raw `config.json` payload the
    # same way instead of comparing derived rules against literal ones.
    secondary_exclusions = _checkpoint_declared_exclusions(quantization_config)
    only_primary = [pattern for pattern in primary_exclusions if pattern not in secondary_exclusions]
    only_secondary = [pattern for pattern in secondary_exclusions if pattern not in primary_exclusions]
    if not only_primary and not only_secondary:
        return

    merged: Dict[str, Any] = OrderedDict()
    for pattern, override in primary_exclusions.items():
        merged[pattern] = override
    for pattern, override in secondary_exclusions.items():
        merged.setdefault(pattern, override)
    for pattern, override in (getattr(config, "dynamic", None) or {}).items():
        if isinstance(pattern, str) and pattern.startswith("-:"):
            continue
        merged.setdefault(pattern, override)
    config.dynamic = merged

    def describe(patterns: List[str]) -> str:
        return ", ".join(repr(pattern) for pattern in patterns) or "none"

    log.warn(
        "QuantizeConfig: `dynamic` exclusions disagree between "
        f"`{primary_config_filename}` and `config.json` in {checkpoint_dir!r}: "
        f"only in `{primary_config_filename}`: {describe(only_primary)}; "
        f"only in `config.json`: {describe(only_secondary)}. "
        "Using their union so an exclusion declared by either file is honored. "
        "Keep both metadata files identical when saving a checkpoint."
    )


def dynamic_matching_pattern(dynamic: Dict[str, Dict[str, Any]], module_name: str) -> Optional[str]:
    """Return the `dynamic` pattern that decides `module_name`'s override.

    Mirrors `_resolve_dynamic_override` first-match ordering. `None` means no
    rule matched, so the base `QuantizeConfig` applies to the module.
    """

    if not dynamic:
        return None

    with _dynamic_lock_for(dynamic):
        pattern, _ = _match_dynamic_rule(dynamic, module_name)
        return pattern


@dataclass(frozen=True)
class ResolvedModuleConfig:
    """Read-only snapshot of the winning dynamic rule for one module.

    Values are copied on access so nested method-specific settings cannot
    mutate the original rule or another processor's snapshot.
    """

    module_name: str
    source_pattern: Optional[str]
    excluded: bool
    _fields: Tuple[Tuple[str, Any], ...]

    @property
    def overrides(self) -> Dict[str, Any]:
        return copy.deepcopy(dict(self._fields))

    def get(self, key: Optional[str] = None, default: Any = None, sub_key: Optional[str] = None) -> Any:
        """Read a resolved field with the same fallback rules as dynamic_get."""
        if self.excluded:
            return False
        if self.source_pattern is None:
            return default
        fields = dict(self._fields)
        return copy.deepcopy(_select_dynamic_value(fields, key, default, sub_key))


def native_correction_requested(config: "BaseQuantizeConfig") -> bool:
    """Report whether the run needs the native activation capture pass.

    GPTAQ (any alpha) and FOEM with ``alpha > 0`` consume captured module
    inputs. The global options decide most runs, but a ``dynamic`` rule can
    enable the correction for only some projections; the capture pass runs for
    the whole model, so one such rule is enough to require it (#5762).
    """

    if getattr(config, "gptaq", None) is not None:
        return True
    foem = getattr(config, "foem", None)
    if foem is not None and getattr(foem, "alpha", 0.0) > 0:
        return True

    dynamic = getattr(config, "dynamic", None)
    if not dynamic:
        return False
    for values in dynamic.values():
        if not isinstance(values, dict):
            continue
        # GPTAQ always consumes a native entry, even when alpha is 0.
        if values.get("gptaq") is not None:
            return True
        override = values.get("foem")
        if override is None:
            continue
        alpha = (
            override.get("alpha", 0.0)
            if isinstance(override, dict)
            else getattr(override, "alpha", 0.0)
        )
        if alpha is not None and float(alpha) > 0:
            return True
    return False


def resolve_module_config_snapshot(config: "BaseQuantizeConfig", module_name: str) -> ResolvedModuleConfig:
    """Match one rule once and retain its ordered provenance and value snapshot."""
    dynamic = config.dynamic
    if dynamic is None:
        return ResolvedModuleConfig(module_name, None, False, ())
    with _dynamic_lock_for(dynamic):
        pattern, values = _cached_dynamic_rule(dynamic, module_name)
        return ResolvedModuleConfig(
            module_name=module_name,
            source_pattern=pattern,
            excluded=values is False,
            _fields=tuple(copy.deepcopy(values).items()) if isinstance(values, dict) else (),
        )


def _normalize_quant_method(value: Union[str, METHOD]) -> METHOD:
    if isinstance(value, str):
        value = value.lower()
        if value == LEGACY_PARO_QUANT_METHOD:
            return METHOD.PARO
        if value == LEGACY_FP8_QUANT_METHOD:
            # Checkpoints written between #5181 and #5242 publish this alias.
            # It is read-only compatibility: exports always write `fp8`.
            return METHOD.FP8
        if value == FORMAT.MARLIN:
            return METHOD.GPTQ
        if value == FORMAT.BITBLAS:
            return METHOD.GPTQ
        if value == FORMAT.FP8:
            return METHOD.FP8
        if value == FORMAT.BITSANDBYTES:
            return METHOD.BITSANDBYTES
        if value == FORMAT.EXL3:
            return METHOD.EXL3
        if value == GGUF_EXPORT_QUANT_METHOD:
            return METHOD.GGUF
        if value == SINQ_EXPORT_QUANT_METHOD:
            # Transformers owns the plain `sinq` name with a different layout;
            # GPT-QModel publishes this non-colliding alias for its native
            # SINQ checkpoint and accepts both spellings on load.
            return METHOD.SINQ
        if value == FORMAT.PARO:
            return METHOD.PARO
        try:
            return METHOD(value)
        except ValueError as exc:
            raise ValueError(f"QuantizeConfig: Unknown quantization method: `{value}`.") from exc
    if not isinstance(value, METHOD):
        raise ValueError(f"QuantizeConfig: Unsupported `method`: {value}")
    return value


def _normalize_format(value: Union[str, FORMAT]) -> FORMAT:
    if isinstance(value, str):
        if value.lower() == LEGACY_PARO_QUANT_METHOD:
            return FORMAT.PARO
        try:
            return FORMAT(value.lower())
        except ValueError as exc:
            raise ValueError(f"QuantizeConfig: Unknown quantization format: `{value}`.") from exc
    if not isinstance(value, FORMAT):
        raise ValueError(f"QuantizeConfig: Unknown quantization format: `{value}`.")
    return value


def _normalize_pack_dtype(pack_dtype: Optional[Union[str, torch.dtype]]) -> torch.dtype:
    # ``uint8`` is the natural container for the Tenstorrent block-float code
    # buffers, so it has to survive a config round-trip even though the packed
    # GPTQ layouts use signed widths. Kernels still validate their own
    # supported set, so a method that cannot use it fails with a kernel message.
    supported = (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
    if pack_dtype is None:
        return torch.int32
    if isinstance(pack_dtype, str):
        pack_dtype = pack_dtype.lower()
        if pack_dtype not in ["int64", "int32", "int16", "int8", "uint8"]:
            raise ValueError(f"QuantizeConfig: Unsupported `pack_dtype`: {pack_dtype}")
        return getattr(torch, pack_dtype)
    if isinstance(pack_dtype, torch.dtype):
        if pack_dtype not in supported:
            raise ValueError(f"QuantizeConfig: Unsupported `pack_dtype`: {pack_dtype}")
        return pack_dtype
    raise ValueError(f"QuantizeConfig: Unsupported `pack_dtype`: {pack_dtype}")


def _normalize_paro_best_state_dtype(best_state_dtype: Optional[Union[str, torch.dtype]]) -> str:
    """Canonicalize the Paro best-state snapshot dtype into a serialized string."""
    if best_state_dtype is None:
        return "fp32"
    if isinstance(best_state_dtype, str):
        normalized = best_state_dtype.strip().lower()
        if normalized in {"fp16", "float16"}:
            return "fp16"
        if normalized in {"bf16", "bfloat16"}:
            return "bf16"
        if normalized in {"fp32", "float32"}:
            return "fp32"
    elif isinstance(best_state_dtype, torch.dtype):
        if best_state_dtype == torch.float16:
            return "fp16"
        if best_state_dtype == torch.bfloat16:
            return "bf16"
        if best_state_dtype == torch.float32:
            return "fp32"
    raise ValueError(
        "ParoConfig: `opt_best_state_dtype` must be one of {'fp16', 'bf16', 'fp32'} "
        "or torch.float16/torch.bfloat16/torch.float32."
    )


# Fields one `fallback` dict may set. The legacy `smooth_*`/`clip_method`
# aliases predate `smooth` and remain accepted.
_FALLBACK_KEYS = ("strategy", "threshold", "smooth")
_FALLBACK_LEGACY_KEYS = (
    "smooth_method",
    "clip_method",
    "smooth_percentile",
    "smooth_mad_k",
    "smooth_mse_steps",
    "smooth_mse_maxshrink",
    "smooth_outlier_pct",
    "smooth_rms_k",
    "smooth_log_mu",
    "smooth_axis",
)


def _normalize_fallback(fallback: Optional[Union[Fallback, Dict[str, Any], str, int, float]]) -> Optional[Fallback]:
    if fallback is None:
        return None
    if isinstance(fallback, dict):
        _reject_unknown_payload_keys(
            "QuantizeConfig",
            "fallback",
            fallback,
            _FALLBACK_KEYS + _FALLBACK_LEGACY_KEYS,
        )
        strategy = fallback.get("strategy", FallbackStrategy.RTN)
        # The dataclass default is the single source of truth.  A dict that only
        # sets `strategy` or `smooth` must not silently double the threshold from
        # 0.5% to 1.0%, which moves experts from GPTQ to RTN.
        threshold = fallback.get("threshold", Fallback.threshold)
        smooth = fallback.get("smooth")
        if smooth is None:
            smooth = fallback.get("smooth_method")
        if smooth is None and "clip_method" in fallback:
            smooth = fallback.get("clip_method")
        smooth = _parse_smooth_method(smooth)
        if smooth is None:
            if "smooth_percentile" in fallback:
                smooth = SmoothPercentile(percentile=float(fallback.get("smooth_percentile", 99.0)))
            elif "smooth_mad_k" in fallback:
                smooth = SmoothMAD(k=float(fallback.get("smooth_mad_k", 3.0)))
            elif "smooth_mse_steps" in fallback or "smooth_mse_maxshrink" in fallback:
                smooth = SmoothMSE(
                    steps=int(fallback.get("smooth_mse_steps", 32)),
                    maxshrink=float(fallback.get("smooth_mse_maxshrink", 0.8)),
                )
            elif "smooth_outlier_pct" in fallback:
                smooth = SmoothOutlier(pct=float(fallback.get("smooth_outlier_pct", 1.0)))
            elif "smooth_rms_k" in fallback:
                smooth = SmoothSoftNorm(k=float(fallback.get("smooth_rms_k", 3.0)))
            elif "smooth_log_mu" in fallback:
                smooth = SmoothLog(
                    percentile=float(fallback.get("smooth_percentile", 99.0)),
                    mu=float(fallback.get("smooth_log_mu", 8.0)),
                )
            elif "smooth_axis" in fallback:
                smooth = SmoothRowCol(axis=str(fallback.get("smooth_axis", "row")))
        fallback = Fallback(strategy=strategy, threshold=threshold, smooth=smooth)
    elif isinstance(fallback, (str, int, float)):
        fallback = Fallback(strategy=FallbackStrategy.RTN, threshold=fallback)
    elif not isinstance(fallback, Fallback):
        raise ValueError("QuantizeConfig: `fallback` must be a Fallback config, dict, string, int, float, or None.")

    if isinstance(fallback.strategy, str):
        try:
            fallback.strategy = FallbackStrategy(fallback.strategy.lower())
        except ValueError as exc:
            raise ValueError(
                f"QuantizeConfig: `fallback.strategy` must be one of {[v.value for v in FallbackStrategy]}."
            ) from exc
    elif not isinstance(fallback.strategy, FallbackStrategy):
        raise ValueError(
            f"QuantizeConfig: `fallback.strategy` must be one of {[v.value for v in FallbackStrategy]}."
        )

    fallback.smooth = _parse_smooth_method(fallback.smooth)
    return fallback


def _normalize_weight_only(
    weight_only: Optional[Union[WeightOnlyConfig, Dict[str, Any], str]]
) -> Optional[WeightOnlyConfig]:
    if weight_only is None:
        return None
    if isinstance(weight_only, dict):
        method = weight_only.get("method", WeightOnlyMethod.RTN)
        smooth = weight_only.get("smooth")
        if smooth is None:
            smooth = weight_only.get("smooth_method")
        return WeightOnlyConfig(method=method, smooth=smooth)
    if isinstance(weight_only, str):
        return WeightOnlyConfig(method=weight_only)
    if not isinstance(weight_only, WeightOnlyConfig):
        raise ValueError(
            "QuantizeConfig: `weight_only` must be a WeightOnlyConfig, dict, string, or None."
        )
    return weight_only


def _normalize_hessian(hessian: Optional[Union[HessianConfig, Dict[str, Any]]]) -> HessianConfig:
    if hessian is None:
        return HessianConfig()
    if isinstance(hessian, dict):
        return HessianConfig(**hessian)
    if not isinstance(hessian, HessianConfig):
        raise ValueError("QuantizeConfig: `hessian` must be a HessianConfig, dict, or None.")
    return hessian


def _normalize_mse(
    mse: Optional[Union[MSEConfig, Dict[str, Any], int, float]],
    base: Optional[MSEConfig] = None,
) -> MSEConfig:
    """Normalize a ``mse`` config value into an ``MSEConfig``.

    A bare number is the legacy ``mse`` exponent: it becomes ``norm`` and, when
    ``base`` is given (e.g. a per-layer dynamic override), keeps the base's
    workspace budgets. Dicts merge onto ``base`` field-wise.
    """
    if mse is None:
        return base if base is not None else MSEConfig()
    if isinstance(mse, MSEConfig):
        return mse
    if isinstance(mse, dict):
        payload = asdict(base) if base is not None else {}
        return MSEConfig(**{**payload, **mse})
    if isinstance(mse, (int, float)) and not isinstance(mse, bool):
        if base is not None:
            return replace(base, norm=float(mse))
        return MSEConfig(norm=float(mse))
    raise ValueError("QuantizeConfig: `mse` must be a MSEConfig, dict, number, or None.")


def apply_scalar_module_overrides(config: "BaseQuantizeConfig", resolved_cfg: ResolvedModuleConfig) -> None:
    """Apply the shared GPTQ/QQQ per-module fields to a cloned config."""
    if resolved_cfg.excluded:
        raise ValueError(f"Cannot apply excluded module config: {resolved_cfg.module_name}")
    if resolved_cfg.source_pattern is None:
        return
    for field_name in ("bits", "sym", "group_size", "damp_percent", "static_groups"):
        setattr(config, field_name, resolved_cfg.get(field_name, getattr(config, field_name)))
    config.mse = _normalize_mse(resolved_cfg.get("mse", None), base=config.mse)
    # GPTQ reads `damp_auto_increment` from the per-module config while it
    # rebuilds the Hessian, but this helper never copied it, so the rule was
    # saved and ignored (#5573).
    if hasattr(config, "damp_auto_increment"):
        damp_auto_increment = resolved_cfg.get("damp_auto_increment", None)
        if damp_auto_increment is not None:
            config.damp_auto_increment = damp_auto_increment
    desc_act = resolved_cfg.get("desc_act", None)
    if desc_act is not None:
        config.desc_act = desc_act
    act_group_aware = resolved_cfg.get("act_group_aware", None)
    if act_group_aware is not None:
        config.act_group_aware = act_group_aware
    # ADMM-Q owns its solver controls. They are validated by
    # `_validate_dynamic_numeric_overrides` at construction, so copying the
    # resolved value here cannot introduce an unchecked setting.
    for field_name in _ADMMQ_SOLVER_FIELDS:
        value = resolved_cfg.get(field_name, None)
        if value is not None and hasattr(config, field_name):
            setattr(config, field_name, value)
    config._resolve_activation_ordering(desc_act, act_group_aware)


def _merge_dynamic_kernel_policy(
    config: "BaseQuantizeConfig",
    value: Union[KernelConfig, Mapping],
) -> KernelConfig:
    """Merge one per-module ``kernel`` rule onto the run-level policy.

    A rule is a partial override: unset fields keep the policy the API boundary
    resolved for the run. A ``KernelConfig`` instance is already complete and is
    used verbatim.
    """

    if isinstance(value, KernelConfig):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("QuantizeConfig: `kernel` must be a KernelConfig, dict, or None.")
    base = resolve_kernel_config(config)
    known = {kernel_field.name for kernel_field in fields(KernelConfig)}
    unknown = sorted(str(key) for key in value if key not in known)
    if unknown:
        raise TypeError(
            "QuantizeConfig: unknown per-module `kernel` option(s): "
            + ", ".join(f"`{key}`" for key in unknown)
            + "."
        )
    return replace(base, **dict(value))


def apply_module_overrides(config: "BaseQuantizeConfig", resolved_cfg: ResolvedModuleConfig) -> None:
    """Apply *every* field of one resolved ``dynamic`` rule to a config clone.

    The processors used to copy a hand-written subset of the rule, so a key
    that ``dynamic`` accepted, validated and saved was silently dropped
    (#5573). MACaQ's ``preprocess`` already applied the whole rule and
    re-ran ``__post_init__``; this is that contract, shared.
    """

    if resolved_cfg.excluded:
        raise ValueError(f"Cannot apply excluded module config: {resolved_cfg.module_name}")
    if resolved_cfg.source_pattern is None:
        return
    # Nested `dynamic` values that own their own dataclass are rebuilt through
    # the same normalizer the top-level path uses, so the clone holds the
    # validated object the processors read.
    normalizers: Dict[str, Callable[[Any], Any]] = {
        "fallback": _normalize_fallback,
        "foem": _normalize_foem,
        "g2ptq": _normalize_g2ptq,
        "jointq": _normalize_jointq,
        "gptaq": _normalize_gptaq,
        "gsq": normalize_gsq_config,
        "hessian": _normalize_hessian,
        "preprocessors": _normalize_preprocessors,
    }
    for key, value in resolved_cfg.overrides.items():
        canonical = QUANT_CONFIG_ARG_SYNONYMS.get(key, key)
        if value is None:
            # `None` means "no override": the rule inherits the run-level value,
            # the same way the numeric validators already read it. Applying it
            # overwrote the clone with `None` and the next `__post_init__` died
            # with a bare TypeError (#5659).
            if canonical in ("gsq", "jointq"):
                # These refinements use an explicit None to disable the
                # run-level setting for the matched module.
                setattr(config, canonical, None)
            continue
        if canonical in ("smoother", "smooth"):
            config.smoother = _normalize_smoother_config(value)
            continue
        if canonical == "mse":
            # Merge partial dict rules onto the run-level value so a rule that
            # only sets `grid_budget` keeps the configured `norm`.
            config.mse = _normalize_mse(value, base=getattr(config, "mse", None))
            continue
        if canonical == "kernel":
            # A per-module `kernel` rule is a partial override of the run-level
            # policy. Publish the merged policy as the clone's resolved kernel
            # too, because `resolve_kernel_config()` prefers that attribute
            # over `kernel` (#5689).
            config.kernel = _merge_dynamic_kernel_policy(config, value)
            config._resolved_kernel = config.kernel
            continue
        normalizer = normalizers.get(canonical)
        if normalizer is not None:
            setattr(config, canonical, normalizer(value))
            continue
        setattr(config, canonical, value)


def clone_config_for_module(
    config: "BaseQuantizeConfig",
    module_full_name: str,
    *,
    resolved_cfg: Optional[ResolvedModuleConfig] = None,
) -> Optional["BaseQuantizeConfig"]:
    """Clone ``config`` with every per-module override applied and re-validated.

    Returns ``None`` for an excluded module. The clone is independent of the
    caller's config, so a processor can read per-module values without
    mutating the run-level config.
    """

    if resolved_cfg is None:
        resolved_cfg = config.resolve_module_config(module_full_name)
    elif isinstance(resolved_cfg, Mapping):
        # Some processors attach a plain resolved-values dict to the module
        # (synthetic fixtures and the fallback tests). Treat it as a snapshot
        # so the clone still receives those values.
        resolved_cfg = ResolvedModuleConfig(
            module_name=module_full_name,
            source_pattern="<resolved>",
            excluded=False,
            _fields=tuple(resolved_cfg.items()),
        )
    if resolved_cfg.excluded:
        return None
    clone = copy.deepcopy(config)
    apply_module_overrides(clone, resolved_cfg)
    clone.__post_init__()
    return clone


def _legacy_optional_number(value: Any) -> Optional[float]:
    """Return `value` as a float when it is a real number, else `None`."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _normalize_gptaq(
    gptaq: Optional[Union[GPTAQConfig, Dict[str, Any], bool]],
    *,
    legacy_alpha: Any = None,
    legacy_device: Any = None,
) -> Optional[GPTAQConfig]:
    """Normalize `gptaq` from an object, a dict, or the legacy boolean.

    GPTQModel 5.4.x serialized `"gptaq": false|true` into the checkpoint
    `meta` and stored the coefficient and memory device in the sibling
    `gptaq_alpha` / `gptaq_memory_device` keys. `False` means "GPTAQ off", so
    it maps to `None`; `True` means "GPTAQ on", so it maps to a
    `GPTAQConfig` that keeps the legacy coefficient when one was written.
    """

    if gptaq is None:
        return None
    if isinstance(gptaq, bool):
        if not gptaq:
            return None
        alpha = _legacy_optional_number(legacy_alpha)
        device = legacy_device if isinstance(legacy_device, str) and legacy_device else "auto"
        return GPTAQConfig(
            alpha=GPTAQConfig().alpha if alpha is None else alpha,
            device=device,
        )
    if isinstance(gptaq, dict):
        return GPTAQConfig(**gptaq)
    if not isinstance(gptaq, GPTAQConfig):
        raise ValueError("QuantizeConfig: `gptaq` must be a GPTAQConfig, dict, boolean, or None.")
    return gptaq


def _normalize_foem(
    foem: Optional[Union[FOEMConfig, Dict[str, Any], bool]],
) -> Optional[FOEMConfig]:
    """Normalize `foem`; a legacy boolean follows the same on/off contract.

    No released GPTQModel wrote a boolean `meta.foem`, but the sibling
    normalizer accepted the same shapes as `gptaq` before the object form, and
    a boolean here has an unambiguous meaning. Rejecting it would reintroduce
    the checkpoint-compatibility bug for any producer that mirrored the GPTAQ
    encoding.
    """

    if foem is None:
        return None
    if isinstance(foem, bool):
        return FOEMConfig() if foem else None
    if isinstance(foem, dict):
        return FOEMConfig(**foem)
    if not isinstance(foem, FOEMConfig):
        raise ValueError("QuantizeConfig: `foem` must be a FOEMConfig, dict, boolean, or None.")
    return foem


def _normalize_g2ptq(
    g2ptq: Optional[Union[G2PTQConfig, Dict[str, Any], bool]],
) -> Optional[G2PTQConfig]:
    """Normalize `g2ptq` from an object, a dict, or an on/off boolean."""

    if g2ptq is None:
        return None
    if isinstance(g2ptq, bool):
        return G2PTQConfig() if g2ptq else None
    if isinstance(g2ptq, dict):
        return G2PTQConfig(**g2ptq)
    if not isinstance(g2ptq, G2PTQConfig):
        raise ValueError("QuantizeConfig: `g2ptq` must be a G2PTQConfig, dict, boolean, or None.")
    return g2ptq


def _normalize_jointq(
    jointq: Optional[Union[JointQConfig, Dict[str, Any], bool]],
) -> Optional[JointQConfig]:
    """Normalize the nested ``jointq`` option.

    ``True`` enables the paper defaults and ``False``/``None`` disable it, the
    same on/off contract the sibling ``foem`` and ``gptaq`` options use.
    """

    if jointq is None:
        return None
    if isinstance(jointq, bool):
        return JointQConfig() if jointq else None
    if isinstance(jointq, dict):
        return JointQConfig(**jointq)
    if not isinstance(jointq, JointQConfig):
        raise ValueError("QuantizeConfig: `jointq` must be a JointQConfig, dict, boolean, or None.")
    return jointq


def _normalize_dense_vram_strategy(value: Union[str, VramStrategy]) -> VramStrategy:
    """Validate one user-supplied dense-pool placement strategy value."""

    if isinstance(value, str):
        try:
            return VramStrategy(value.lower())
        except ValueError as exc:
            raise ValueError(
                f"QuantizeConfig: `dense_vram_strategy` must be one of {[v.value for v in VramStrategy]}."
            ) from exc
    if not isinstance(value, VramStrategy):
        raise ValueError(
            f"QuantizeConfig: `dense_vram_strategy` must be one of {[v.value for v in VramStrategy]}."
        )
    return value


def _normalize_moe_vram_strategy(value: Union[str, VramStrategy]) -> VramStrategy:
    """Validate one user-supplied MoE expert-pool placement strategy value."""

    if isinstance(value, str):
        try:
            return VramStrategy(value.lower())
        except ValueError as exc:
            raise ValueError(
                f"QuantizeConfig: `moe_vram_strategy` must be one of {[v.value for v in VramStrategy]}."
            ) from exc
    if not isinstance(value, VramStrategy):
        raise ValueError(
            f"QuantizeConfig: `moe_vram_strategy` must be one of {[v.value for v in VramStrategy]}."
        )
    return value


def _normalize_strategy_devices(
    value: Optional[List[Union[str, torch.device]]],
    *,
    field_name: str,
) -> Optional[List[str]]:
    """Normalize one user-facing strategy device pool to stable device strings."""

    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"QuantizeConfig: `{field_name}` must be a list of device strings or torch.device values.")
    if not value:
        raise ValueError(f"QuantizeConfig: `{field_name}` must not be empty when provided.")

    # Import lazily to keep config parsing light and avoid depending on looper
    # modules unless the caller actually configures explicit device pools.
    from ..utils.looper_helpers import normalize_device_like

    normalized_devices: List[str] = []
    seen = set()
    for raw_device in value:
        normalized = normalize_device_like(raw_device)
        if normalized is None:
            raise ValueError(f"QuantizeConfig: `{field_name}` contains an unsupported device value: {raw_device!r}.")
        key = str(normalized)
        if key in seen:
            continue
        seen.add(key)
        normalized_devices.append(key)
    return normalized_devices


def _normalize_gc_mode(value: Union[str, GcMode]) -> GcMode:
    if isinstance(value, str):
        try:
            return GcMode(value.lower())
        except ValueError as exc:
            raise ValueError(
                f"QuantizeConfig: `gc_mode` must be one of {[v.value for v in GcMode]}."
            ) from exc
    if not isinstance(value, GcMode):
        raise ValueError(
            f"QuantizeConfig: `gc_mode` must be one of {[v.value for v in GcMode]}."
        )
    return value


def _normalize_p2p_config(
    value: Optional[Union[P2PConfig, Dict[str, Any]]],
) -> Optional[P2PConfig]:
    if value is None:
        return None
    if isinstance(value, P2PConfig):
        return value
    if not isinstance(value, dict):
        raise ValueError("QuantizeConfig: `p2p` must be a P2PConfig, dict, or None.")
    return P2PConfig(**value)


def _normalize_kernel_config(
    value: Optional[Union[KernelConfig, Dict[str, Any]]],
) -> Optional[KernelConfig]:
    if value is None:
        return None
    if isinstance(value, KernelConfig):
        return value
    if not isinstance(value, dict):
        raise ValueError("QuantizeConfig: `kernel` must be a KernelConfig, dict, or None.")
    return KernelConfig(**value)


def _normalize_moe_config(value: Optional[Union[MoEConfig, Dict[str, Any]]]) -> Optional[MoEConfig]:
    if value is None:
        return None
    if isinstance(value, MoEConfig):
        return value
    if not isinstance(value, dict):
        raise ValueError("QuantizeConfig: `moe` must be a MoEConfig, dict, or None.")

    routing = value.get("routing")
    if isinstance(routing, BaseMoERouting):
        return MoEConfig(routing=routing)
    if not isinstance(routing, dict):
        raise ValueError("QuantizeConfig: `moe.routing` must be a BaseMoERouting, dict, or None.")

    routing_class = routing.get("class")
    if routing_class == ExpertsRoutingOverride.__name__:
        routing_obj = ExpertsRoutingOverride(
            num_experts_per_tok=routing.get("num_experts_per_tok", MOE_ALL_EXPERTS)
        )
    elif routing_class == ExpertsRoutingBypass.__name__:
        routing_obj = ExpertsRoutingBypass(batch_size=routing.get("batch_size"))
    else:
        raise ValueError(f"QuantizeConfig: Unknown `moe.routing.class`: `{routing_class}`.")

    return MoEConfig(routing=routing_obj)


def _resolve_dynamic_group_size_error() -> str:
    return "QuantizeConfig: `group_size` must be one of `[-1, 16, 32, 64, 128, 256, 512, 1024]`."


_TYPE_HINTS_CACHE: Dict[type, Dict[str, Any]] = {}

#: Keys a ``dynamic`` per-module rule may carry beyond the config field names.
#: ``fmt`` is the documented legacy alias for ``format``; ``nested`` is an opaque
#: passthrough whose contents the dynamic fingerprint and defensive-copy paths
#: preserve verbatim, so it is accepted as-is rather than inspected. The
#: ``bnb_*`` names are the legacy synonyms ``QUANT_CONFIG_ARG_SYNONYMS`` maps at
#: the top level; the BnB per-module normalizer still translates them, so the
#: key check must let them through (#4728).
_DYNAMIC_LEGACY_KEYS = frozenset(
    {
        "fmt",
        "nested",
        "bnb_quant_type",
        "bnb_block_size",
        "bnb_compress_statistics",
        # `optimize/requant_embed_lm_head.py` used to publish this no-op knob in
        # every embed/lm_head override, so checkpoints it wrote carry it. No
        # quantization config has the field; accept it on load (and strip it on
        # save) instead of refusing a checkpoint GPT-QModel itself wrote (#5206).
        "scale_search",
    }
)


def _resolved_type_hints(cls) -> Dict[str, Any]:
    """Cached ``get_type_hints`` that never raises for a forward-declared class."""

    cached = _TYPE_HINTS_CACHE.get(cls)
    if cached is None:
        try:
            cached = get_type_hints(cls)
        except Exception:
            cached = {}
        _TYPE_HINTS_CACHE[cls] = cached
    return cached


def _is_optional_bool(hint) -> bool:
    """True for an ``Optional[bool]`` / ``bool | None`` annotation."""

    return hint is not bool and set(get_args(hint)) == {bool, type(None)}


def _bool_annotated_fields(cls) -> List[Tuple[str, bool]]:
    """Return ``(name, optional)`` for every ``bool``/``Optional[bool]`` field."""

    hints = _resolved_type_hints(cls)
    out = []
    for field_info in fields(cls):
        hint = hints.get(field_info.name)
        optional = _is_optional_bool(hint)
        if hint is bool or optional:
            out.append((field_info.name, optional))
    return out


def _require_bool_value(owner_name: str, field_label: str, value: Any) -> None:
    """Raise ``TypeError`` unless ``value`` is a real ``bool`` (#4668)."""

    if not isinstance(value, bool):
        raise TypeError(
            f"{owner_name}: `{field_label}` must be a bool, "
            f"got {type(value).__name__} ({value!r})."
        )


def _numeric_annotated_fields(cls) -> set:
    """Return the names of fields annotated ``int``/``float``, including unions.

    ``bits`` is ``Union[int, str, GGUFBits]`` and ``mse`` is a union that ends
    in ``int``/``float``, so match on the annotation members rather than the
    top-level type.
    """

    hints = _resolved_type_hints(cls)
    names = set()
    for field_info in fields(cls):
        hint = hints.get(field_info.name)
        if hint is None:
            continue
        if any(member in (int, float) for member in get_args(hint) or (hint,)):
            names.add(field_info.name)
    return names


def _validate_dynamic_layer_keys(owner, layer_name: str, layer_dict: Mapping) -> None:
    """Reject unknown keys and uncompilable patterns in one ``dynamic`` rule (#4668).

    A misspelled key used to be accepted, have no effect, and be serialized into
    the checkpoint, so the saved mixed-precision layout silently differed from
    the requested one. The allowed set is every field of every known
    quantization config class plus the legacy aliases, so a checkpoint that
    carries a field belonging to another backend still loads.
    """

    allowed = _known_quantize_config_field_names() | _DYNAMIC_LEGACY_KEYS
    unknown = sorted(key for key in layer_dict if key not in allowed)
    if "exclude_attention_sinks" in unknown:
        # The sink rows are a property of the calibration batch, not of one
        # module, so a per-module rule would silently do nothing. Point at the
        # option that does apply it (#4393).
        raise ValueError(
            f"{owner.__class__.__name__}: `dynamic['{layer_name}'].exclude_attention_sinks` is "
            "not a per-module option; use `CalibrationConfig(exclude_attention_sinks=True)`."
        )
    if "moequant" in layer_dict:
        raise ValueError(
            f"{owner.__class__.__name__}: `dynamic['{layer_name}'].moequant` is not a "
            "per-module option; set the run-level `moequant` config."
        )
    if unknown:
        details = []
        for key in unknown:
            matches = difflib.get_close_matches(key, sorted(allowed), n=1)
            details.append(f"`{key}`" + (f" (did you mean `{matches[0]}`?)" if matches else ""))
        raise TypeError(
            f"{owner.__class__.__name__}: unknown `dynamic['{layer_name}']` key(s): "
            + ", ".join(details)
            + "."
        )

    # A bad pattern used to survive construction and fail only when a module was
    # first matched, far from the config that caused it.
    raw = layer_name[2:] if isinstance(layer_name, str) and layer_name.startswith(("-:", "+:")) else layer_name
    if isinstance(raw, str):
        try:
            re.compile(raw)
        except re.error as exc:
            raise ValueError(
                f"{owner.__class__.__name__}: `dynamic` key {layer_name!r} is not a valid "
                f"regular expression: {exc}."
            ) from exc


def _validate_dynamic_boolean_overrides(owner, layer_name: str, layer_dict: Mapping) -> None:
    """Reject non-boolean values for every bool field in one per-module rule.

    The top-level fields are type-checked by ``_validate_bool_fields``, but
    ``dynamic`` values used to be copied verbatim or coerced with ``bool(...)``
    when the module was packed. The string ``"False"`` is truthy, so
    ``{"static_groups": "False"}`` silently turned static groups on. Derive the
    set from the owning config's annotations, exactly like the top-level path,
    and include the legacy synonyms those keys map to (``#4728``). ``None``
    keeps meaning "inherit the global value".
    """

    bool_fields = {name for name, _ in _bool_annotated_fields(type(owner))}
    for key, value in layer_dict.items():
        canonical = QUANT_CONFIG_ARG_SYNONYMS.get(key, key)
        if canonical not in bool_fields or value is None:
            continue
        _require_bool_value(
            owner.__class__.__name__,
            f"dynamic['{layer_name}'].{key}",
            value,
        )


# Keys of one `dynamic` rule that can carry a smoother. Each is normalized
# through the same helper the runtime uses, so an invalid smoother fails at
# construction instead of when quantization first reaches a matching module.
_DYNAMIC_SMOOTHER_KEYS = ("fallback", "preprocessors", "smoother", "smooth")


def _validate_dynamic_smoothers(owner, layer_name: str, layer_dict: Mapping) -> None:
    """Validate the smoothers inside one per-module ``dynamic`` rule (#5005).

    A ``dynamic`` rule is merged into a per-module config only when the module
    is first matched, so ``{"fallback": {"smooth": {"type": "mad", "k": 0}}}``
    used to construct cleanly and then raise from ``normalize_fallback`` in the
    middle of ``quantize()``, after the model had already been mutated, with no
    module name in the message. Run the same normalizers here -- without
    mutating the rule, so serialization and runtime normalization are unchanged
    -- and name the offending pattern.
    """

    for key in _DYNAMIC_SMOOTHER_KEYS:
        if key not in layer_dict:
            continue
        value = layer_dict[key]
        try:
            if key == "fallback":
                _normalize_fallback(value)
            elif key == "preprocessors":
                _normalize_preprocessors(value)
            else:
                _normalize_smoother_config(value)
        except (TypeError, ValueError) as exc:
            raise type(exc)(
                f"{owner.__class__.__name__}: `dynamic['{layer_name}'].{key}` is not a valid "
                f"smoother: {exc}"
            ) from exc

    # A per-module rule is merged when the module is first matched, so a
    # smoother the quantizer never applies would be recorded and ignored just
    # like the top-level field (#5302, #5401).
    method = getattr(owner, "method", None)
    if not isinstance(method, METHOD):
        return
    for key, error in _unapplied_smoothers(
        method, _is_weight_only_lifecycle(owner), _smoother_payload_values(layer_dict)
    ):
        raise error(owner.__class__.__name__, method, f"dynamic['{layer_name}'].{key}")


# Numeric per-module overrides that the owning config's ``__post_init__``
# bounds. A ``dynamic`` rule is merged verbatim, so a ``NaN``/``inf`` or an
# out-of-range value used to quantize silently (a NaN damp was replaced by the
# Hessian floor) and was serialized into ``quantize_config.json``, where a bare
# ``NaN`` is not valid JSON (#5503). The bounds mirror the top-level checks;
# values are validated, not rewritten, so the per-module merge keeps its input
# types.
_DYNAMIC_NUMERIC_BOUNDS: Dict[str, Tuple[float, Optional[float], bool, bool, str]] = {
    "damp_percent": (0.0, 1.0, False, False, "between 0 and 1"),
    "damp_auto_increment": (0.0, None, True, True, "non-negative"),
    "opt_rotation_lr": (0.0, None, False, True, "positive"),
    "opt_weight_lr": (0.0, None, False, True, "positive"),
    "opt_quantizer_lr": (0.0, None, False, True, "positive"),
    "opt_pair_ratio": (0.0, 0.5, False, True, "in the interval (0, 0.5]"),
    "opt_weight_decay": (0.0, None, True, True, "non-negative"),
    "opt_eps": (0.0, None, False, True, "positive"),
    "opt_sgd_momentum": (0.0, None, True, True, "non-negative"),
    "opt_sgd_dampening": (0.0, None, True, True, "non-negative"),
    "opt_channel_scale_clamp_min": (0.0, None, False, True, "positive"),
    "opt_channel_scale_clamp_max": (0.0, None, False, True, "positive"),
    "ridge": (0.0, None, True, True, "non-negative"),
    "pre_alpha": (0.0, 1.0, True, True, "between 0 and 1"),
    # ADMM-Q solver schedule.
    "rho": (0.0, None, False, True, "positive"),
    "rho_update": (1.0, None, False, True, "greater than 1"),
    "early_stop_tol": (0.0, None, True, True, "non-negative"),
    "stagnation_tol": (0.0, None, True, True, "non-negative"),
    "refresh_accept_rel": (0.0, 1.0, True, False, "in the interval [0, 1)"),
    "pairswap_condition_threshold": (0.0, None, False, True, "positive"),
}

# Integer per-module options whose top-level ``__post_init__`` coerces with
# ``int()`` and then applies bounds. A dynamic rule was merged verbatim, so
# ``krot=0`` or ``had_block=True`` reached the processor as-is (#5574).
_DYNAMIC_INTEGER_BOUNDS: Dict[str, Tuple[int, Optional[int], bool, bool, str]] = {
    "krot": (1, None, True, True, "a positive integer"),
    "opt_rotation_epochs": (0, None, True, True, "a non-negative integer"),
    "opt_finetune_epochs": (0, None, True, True, "a non-negative integer"),
    "opt_train_samples": (1, None, True, True, "a positive integer"),
    "opt_validation_samples": (1, None, True, True, "a positive integer"),
    "opt_batch_size": (1, None, True, True, "a positive integer"),
    "n_flip_iters": (0, None, True, True, "a non-negative integer"),
    # ADMM-Q solver schedule and PairSwap budget.
    "max_iter": (1, None, True, True, "a positive integer"),
    "update_iter": (1, None, True, True, "a positive integer"),
    "switch_iter": (0, None, True, True, "a non-negative integer"),
    "stagnation_window": (2, None, True, True, "an integer >= 2"),
    "pairswap_rounds": (0, None, True, True, "a non-negative integer"),
    "pairswap_pairs": (1, None, True, True, "a positive integer"),
    "pairswap_batch": (1, None, True, True, "a positive integer"),
    "pairswap_seed": (0, None, True, True, "a non-negative integer"),
}


#: PairSwap activation policy accepted by ``ADMMQConfig``.
_ADMMQ_PAIRSWAP_MODES = ("always", "auto", "off")


def _coerce_dynamic_integer(owner_name: str, label: str, value: Any, range_text: str) -> int:
    """Coerce one dynamic integer the way the top-level ``int()`` path does."""

    if isinstance(value, bool):
        raise ValueError(f"{owner_name}: `{label}` must be {range_text}, got {value!r}.")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{owner_name}: `{label}` must be {range_text}, got {value!r}.") from None
    if isinstance(value, float) and (not math.isfinite(value) or value != number):
        raise ValueError(f"{owner_name}: `{label}` must be {range_text}, got {value!r}.")
    return number


def _validate_dynamic_numeric_overrides(owner, layer_name: str, layer_dict: Mapping) -> None:
    """Run the top-level numeric checks on one per-module rule (#5503).

    ``__post_init__`` validates the top-level ``group_size``/``damp_percent``/
    ``damp_auto_increment`` and the Paro/MACaQ float options, but the
    ``dynamic`` merge copied its values verbatim. ``damp_percent=nan``
    quantized with every damp-recovery attempt failing and was then rescued by
    the Hessian floor, and ``group_size=nan`` only failed later inside
    ``quantize()``. Validate here so the rule fails at construction, like the
    same value at the top level.
    """

    if not isinstance(layer_dict, Mapping):
        return

    owner_name = owner.__class__.__name__
    numeric_fields = _numeric_annotated_fields(type(owner))
    # Method payloads are normalized into their dataclasses at the top level,
    # where their own ``__post_init__`` checks run. The dynamic merge used to
    # copy the raw dict, so a NaN nested value reached the checkpoint JSON and
    # failed only when the first matching module was quantized (#5574).
    nested_normalizers = {
        "mse": _normalize_mse,
        "gptaq": _normalize_gptaq,
        "foem": _normalize_foem,
        "g2ptq": _normalize_g2ptq,
        "jointq": _normalize_jointq,
        "hessian": _normalize_hessian,
    }
    for key, value in layer_dict.items():
        if value is None:
            continue
        canonical = QUANT_CONFIG_ARG_SYNONYMS.get(key, key)
        label = f"dynamic['{layer_name}'].{key}"
        normalizer = nested_normalizers.get(canonical)
        if normalizer is not None:
            try:
                normalizer(value)
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"{owner_name}: `{label}` is not a valid {canonical}: {exc}") from exc
            continue
        if canonical == "group_size":
            group_size = _validate_group_size(owner_name, value)
            if group_size != -1 and group_size <= 0:
                raise ValueError(_resolve_dynamic_group_size_error())
            continue
        if canonical == "opt_betas":
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"{owner_name}: `{label}` must be a 2-tuple/list of floats.")
            for index, beta in enumerate(value):
                beta = _validate_finite_float(owner_name, f"{label}[{index}]", beta, minimum=0.0)
                if beta >= 1.0:
                    raise ValueError(
                        f"{owner_name}: `{label}[{index}]` must be in the interval [0, 1), got {beta!r}."
                    )
            continue
        if canonical == "had_block":
            number = _coerce_dynamic_integer(
                owner_name, label, value, "a positive power of two at least 32"
            )
            if number < 32 or number & (number - 1):
                raise ValueError(
                    f"{owner_name}: `{label}` must be a positive power of two at least 32, got {value!r}."
                )
            continue
        if canonical == "block":
            number = _coerce_dynamic_integer(owner_name, label, value, "16")
            if number != 16:
                raise ValueError(f"{owner_name}: `{label}` must be 16, got {value!r}.")
            continue
        if canonical == "embed_bits":
            number = _coerce_dynamic_integer(owner_name, label, value, "4 or 8")
            if number not in (4, 8):
                raise ValueError(f"{owner_name}: `{label}` must be 4 or 8, got {value!r}.")
            continue
        if canonical == "pairswap_mode":
            if not isinstance(value, str) or value not in _ADMMQ_PAIRSWAP_MODES:
                raise ValueError(
                    f"{owner_name}: `{label}` must be one of {list(_ADMMQ_PAIRSWAP_MODES)}, got {value!r}."
                )
            continue
        integer_bounds = _DYNAMIC_INTEGER_BOUNDS.get(canonical)
        if integer_bounds is not None:
            minimum, maximum, include_minimum, include_maximum, range_text = integer_bounds
            number = _coerce_dynamic_integer(owner_name, label, value, range_text)
            if minimum is not None and (number < minimum or (not include_minimum and number == minimum)):
                raise ValueError(f"{owner_name}: `{label}` must be {range_text}, got {value!r}.")
            if maximum is not None and (number > maximum or (not include_maximum and number == maximum)):
                raise ValueError(f"{owner_name}: `{label}` must be {range_text}, got {value!r}.")
            continue
        # ``NaN``/``inf`` compares false against every bound below, so a value
        # that reaches one of those checks is already rejected; this covers the
        # numeric options without an explicit per-module range check.
        if isinstance(value, float) and canonical in numeric_fields and not math.isfinite(value):
            raise ValueError(f"{owner_name}: `{label}` must be a finite number, got {value!r}.")
        bounds = _DYNAMIC_NUMERIC_BOUNDS.get(canonical)
        if bounds is None:
            continue
        minimum, maximum, include_minimum, include_maximum, range_text = bounds
        number = _validate_finite_float(owner_name, label, value)
        if minimum is not None and (number < minimum or (not include_minimum and number == minimum)):
            raise ValueError(f"{owner_name}: `{label}` must be {range_text}, got {value!r}.")
        if maximum is not None and (number > maximum or (not include_maximum and number == maximum)):
            raise ValueError(f"{owner_name}: `{label}` must be {range_text}, got {value!r}.")

    # Paro's scale-clamp bounds are a pair: a dynamic min above the global max
    # (or a max below the global min) is rejected by the top-level config.
    clamp_min = layer_dict.get("opt_channel_scale_clamp_min")
    clamp_max = layer_dict.get("opt_channel_scale_clamp_max")
    effective_min = getattr(owner, "opt_channel_scale_clamp_min", None) if clamp_min is None else clamp_min
    effective_max = getattr(owner, "opt_channel_scale_clamp_max", None) if clamp_max is None else clamp_max
    if (
        isinstance(effective_min, (int, float))
        and not isinstance(effective_min, bool)
        and isinstance(effective_max, (int, float))
        and not isinstance(effective_max, bool)
        and effective_min >= effective_max
    ):
        raise ValueError(
            f"{owner_name}: `dynamic['{layer_name}'].opt_channel_scale_clamp_min` must be "
            "smaller than `opt_channel_scale_clamp_max`."
        )


def _default_damp_percent(method: METHOD) -> float:
    # QQQ has no activation-group-aware calibration, so a single massive
    # activation (Llama's BOS token) can dominate the Hessian. The previous
    # QQQ-only default of 0.005 is half of upstream `HandH1998/QQQ`
    # (`percdamp=0.01`) and ten times below GPTQ's 0.05. Measured on
    # Llama-3.2-1B QQQ4, wikitext-2 PPL with BOS kept: 59.5 at 0.005 vs 34.4
    # at 0.05 (= reference GPTQ without AGA). Qwen2.5 is nearly unchanged
    # (20.99 -> 21.30), so this is the cheap correct default; the change is
    # called out in the issue #4074 PR.
    if method == METHOD.ADMMQ:
        # The ADMM split is insensitive to the damping floor once the
        # preconditioned spectrum is factorized, so the paper's tighter 1%
        # default is used instead of GPTQ's 5%.
        return 0.01
    return 0.05


def _default_damp_auto_increment(method: METHOD) -> float:
    if method == METHOD.ADMMQ:
        # ADMM-Q damps the Hessian once with `damp_percent` and never runs
        # GPTQ's incremental damp-recovery grid, so the shared GPTQ default
        # would only be persisted in the checkpoint (#5583).
        return 0.0
    return 0.001 if method == METHOD.QQQ else 0.01


def _damp_auto_increment_requested(value: Any) -> bool:
    """Whether a serialized value asks for GPTQ's damp-recovery grid."""

    if value is None:
        return False
    try:
        return float(value) != 0.0
    except (TypeError, ValueError):
        # Leave malformed values to the numeric validator, which reports them.
        return False


def _peek_weight_only_method(payload: Any) -> Optional[WeightOnlyMethod]:
    if payload is None:
        return None
    if isinstance(payload, WeightOnlyConfig):
        return payload.method
    if isinstance(payload, str):
        try:
            return WeightOnlyMethod(payload.lower())
        except ValueError:
            return None
    if isinstance(payload, dict):
        method = payload.get("method", WeightOnlyMethod.RTN)
        try:
            return WeightOnlyMethod(str(method).lower())
        except ValueError:
            return None
    return None


def _extract_weight_only_smooth(payload: Any) -> Any:
    if payload is None:
        return None
    if isinstance(payload, WeightOnlyConfig):
        return payload.smooth
    if isinstance(payload, dict):
        smooth = payload.get("smooth")
        if smooth is None:
            smooth = payload.get("smooth_method")
        return smooth
    if isinstance(payload, str):
        return None
    raise ValueError("QuantizeConfig: `weight_only` must be a WeightOnlyConfig, dict, string, or None.")


def _extract_weight_only_legacy_gguf_bits(payload: Any) -> Any:
    if payload is None:
        return None
    if isinstance(payload, WeightOnlyConfig):
        return getattr(payload, "gguf_qtype", None)
    if isinstance(payload, dict):
        return payload.get("gguf_qtype")
    if isinstance(payload, str):
        return None
    raise ValueError("QuantizeConfig: `weight_only` must be a WeightOnlyConfig, dict, string, or None.")


def _normalize_rtn_kwargs(payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    legacy_gguf_bits = normalized.pop("gguf_qtype", None)
    weight_only = normalized.pop("weight_only", None)
    weight_only_method = _peek_weight_only_method(weight_only)

    # `weight_only.method="gguf"` is a backward-compatible shorthand for the direct GGUF weight-only lifecycle.
    if weight_only_method == WeightOnlyMethod.GGUF and FORMAT_FIELD_CODE not in normalized:
        normalized[FORMAT_FIELD_CODE] = FORMAT.GGUF

    if "smooth" not in normalized:
        normalized["smooth"] = _extract_weight_only_smooth(weight_only)
    if legacy_gguf_bits is None:
        legacy_gguf_bits = _extract_weight_only_legacy_gguf_bits(weight_only)
    if legacy_gguf_bits is not None and BITS_FIELD_CODE not in normalized:
        normalized[BITS_FIELD_CODE] = legacy_gguf_bits
    return normalized


def _normalize_gguf_kwargs(payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    legacy_gguf_bits = normalized.pop("gguf_qtype", None)
    weight_only = normalized.pop("weight_only", None)

    if "smoother" not in normalized and "smooth" not in normalized:
        normalized["smoother"] = _extract_weight_only_smooth(weight_only)
    if legacy_gguf_bits is None:
        legacy_gguf_bits = _extract_weight_only_legacy_gguf_bits(weight_only)
    if legacy_gguf_bits is not None and BITS_FIELD_CODE not in normalized:
        normalized[BITS_FIELD_CODE] = legacy_gguf_bits
    normalized[BITS_FIELD_CODE], normalized[FORMAT_FIELD_CODE], _ = _normalize_gguf_config(
        normalized.get(BITS_FIELD_CODE, 4),
        normalized.get(FORMAT_FIELD_CODE),
    )
    return normalized


def _normalize_fp8_kwargs(payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    weight_only = normalized.pop("weight_only", None)
    legacy_fmt = normalized.pop("fmt", None)

    if "smoother" not in normalized and "smooth" not in normalized:
        normalized["smoother"] = _extract_weight_only_smooth(weight_only)

    normalized[FORMAT_FIELD_CODE] = _normalize_fp8_fmt(
        normalized.get(FORMAT_FIELD_CODE, legacy_fmt)
    )

    weight_block_size = _normalize_fp8_weight_block_size(normalized.get("weight_block_size"))
    normalized["weight_block_size"] = list(weight_block_size) if weight_block_size is not None else None

    normalized["weight_scale_method"] = _normalize_fp8_weight_scale_method(
        normalized.get("weight_scale_method"),
        weight_block_size=weight_block_size,
    )
    return normalized


def _normalize_bitsandbytes_kwargs(payload: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    weight_only = normalized.pop("weight_only", None)

    if "smoother" not in normalized and "smooth" not in normalized:
        normalized["smoother"] = _extract_weight_only_smooth(weight_only)

    legacy_format = normalized.pop("bnb_quant_type", None)
    legacy_block_size = normalized.pop("bnb_block_size", None)
    legacy_compress_statistics = normalized.pop("bnb_compress_statistics", None)

    bits = _normalize_quant_bits(
        normalized.get(BITS_FIELD_CODE, 4),
        field="bits",
        valid_bit_widths=METHOD_SUPPORTED_BITS[METHOD.BITSANDBYTES],
        method=METHOD.BITSANDBYTES,
    )
    normalized[BITS_FIELD_CODE] = bits
    normalized[FORMAT_FIELD_CODE] = _normalize_bitsandbytes_format(
        normalized.get(FORMAT_FIELD_CODE, legacy_format),
        bits=bits,
    )
    normalized["block_size"] = _normalize_bitsandbytes_block_size(
        normalized.get("block_size", legacy_block_size)
    )
    normalized["compress_statistics"] = bool(
        normalized.get("compress_statistics", legacy_compress_statistics if legacy_compress_statistics is not None else True)
    )
    return normalized


def _resolve_export_quant_method(format_value: FORMAT, fallback_method: Optional[METHOD] = None) -> METHOD:
    if format_value == FORMAT.BITBLAS and fallback_method == METHOD.AWQ:
        return METHOD.AWQ
    if format_value == FORMAT.MARLIN:
        if fallback_method is None:
            raise ValueError("QuantizeConfig: FORMAT.MARLIN requires an explicit quantization method family.")
        return fallback_method

    method = _UNAMBIGUOUS_EXPORT_METHOD_BY_FORMAT.get(format_value)
    if method is None:
        if fallback_method is not None:
            return fallback_method
        raise ValueError(f"QuantizeConfig: Unable to resolve export method for format `{format_value}`.")
    return method


def _serialize_export_quant_method(
    method: METHOD,
    quantize_config: Any = None,
) -> str:
    """Return the HF-facing ``quant_method`` name for an export method.

    ``METHOD.GGUF`` keeps its internal name but is published under
    ``GGUF_EXPORT_QUANT_METHOD``: transformers reserves ``gguf`` for its own
    ``GgufHfQuantizer``, which expects a ``.gguf`` file and otherwise loads the
    checkpoint as randomly initialized weights.

    """

    if method == METHOD.GGUF:
        return GGUF_EXPORT_QUANT_METHOD
    if method == METHOD.SINQ:
        # Transformers 5.23 maps `sinq` to `SinqHfQuantizer`, which expects the
        # official `W_q` / `meta` layout. Publish a non-colliding alias so the
        # native GPT-QModel layout is never mistaken for that format.
        return SINQ_EXPORT_QUANT_METHOD
    return method.value if isinstance(method, METHOD) else str(method)


def _normalize_quantize_config_payload_for_target_cls(target_cls, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce a factory payload to `target_cls`'s declared `_METHOD` and `_FACTORY_*` formats and kwargs.

    Class checks here are inherited (attribute lookup, `issubclass`) so a
    third-party subclass of a concrete config loads like its parent.
    """

    normalized = dict(payload)

    # MACaQ checkpoints store their per-layer transform under
    # `macaq_rotation`; the shared `rotation` key is model-wide (#4225).
    if issubclass(target_cls, MacaqConfig) and MACAQ_ROTATION_FIELD in normalized:
        normalized["rotation"] = normalized.pop(MACAQ_ROTATION_FIELD)

    accepted_formats = target_cls._FACTORY_FORMATS
    format_value = normalized.get(FORMAT_FIELD_CODE)
    if accepted_formats and format_value is not None:
        try:
            format_value = normalized[FORMAT_FIELD_CODE] = _normalize_format(format_value)
        except ValueError:
            format_value = None
        if format_value is not None and format_value not in accepted_formats:
            log.info(f"QuantizeConfig: Auto fix `format` to `{accepted_formats[0]}`")
            normalized[FORMAT_FIELD_CODE] = accepted_formats[0]

    expected_method = METHOD.GPTQ if target_cls._METHOD is None else target_cls._METHOD
    method = normalized.get(METHOD_FIELD_CODE)
    normalized_method = None
    if method is not None:
        try:
            normalized_method = _normalize_quant_method(method)
            normalized[METHOD_FIELD_CODE] = normalized_method
        except ValueError:
            normalized_method = None

    if normalized_method is not None and normalized_method != expected_method:
        if issubclass(target_cls, GGUFConfig) and normalized_method == METHOD.GPTQ:
            pass
        else:
            log.warn(
                f"QuantizeConfig: `{METHOD_FIELD_CODE}`=`{normalized_method}` is incompatible with `{target_cls.__name__}`. "
                f"Auto-fix method to `{expected_method}`."
            )
        normalized[METHOD_FIELD_CODE] = expected_method

    kwargs_normalizer = target_cls._FACTORY_KWARGS_NORMALIZER
    return kwargs_normalizer(normalized) if kwargs_normalizer is not None else normalized


def _filter_quantize_config_payload_for_target_cls(target_cls, payload: Dict[str, Any]) -> Dict[str, Any]:
    target_field_names = {field.name for field in fields(target_cls) if field.init}
    return {key: value for key, value in payload.items() if key in target_field_names}


_QUANTIZE_CONFIG_CONSTRUCTOR_ONLY_KEYS = frozenset({"weight_only"})
# Serialized payloads can carry derived keys that are not dataclass fields.
# Accept them for the factory so `QuantizeConfig(**config.to_dict())` keeps
# working; the field they derive from is authoritative when both are present.
_QUANTIZE_CONFIG_LEGACY_SERIALIZED_KEYS = frozenset({"backend"})

# Paro optimizer settings, written to `meta` in this order (`_META_FIELDS`).
_PARO_OPT_FIELDS = (
    "opt_rotation_epochs", "opt_finetune_epochs", "opt_train_samples", "opt_validation_samples", "opt_batch_size",
    "opt_rotation_lr", "opt_weight_lr", "opt_quantizer_lr", "opt_pair_ratio", "opt_seed", "opt_optimizer",
    "opt_weight_decay", "opt_betas", "opt_eps", "opt_amsgrad", "opt_sgd_momentum", "opt_sgd_dampening",
    "opt_sgd_nesterov", "opt_fused_rotation", "opt_gradient_checkpointing", "opt_stage_cudagraph", "opt_amp",
    "opt_best_state_dtype", "opt_train_on_noisy_inputs", "opt_scope", "opt_stage_impl", "opt_pair_impl",
    "opt_quantizer_impl", "opt_channel_scale_clamp_min", "opt_channel_scale_clamp_max",
)
# ADMM-Q solver schedule and local-search controls. They are calibration
# settings, so they live in `meta` like the other method-specific knobs.
_ADMMQ_SOLVER_FIELDS = (
    "max_iter", "rho", "rho_update", "update_iter", "switch_iter", "early_stop_tol", "adaptive_penalty",
    "stagnation_window", "stagnation_tol", "refresh_on_stagnation", "refresh_accept_rel", "pairswap_mode",
    "pairswap_rounds", "pairswap_pairs", "pairswap_batch", "pairswap_seed", "pairswap_condition_threshold",
)
# OSTQuant transformation schedule, written to `meta` in this order
# (`_META_FIELDS`). The exported tensors are already fused, so these are
# calibration settings that never change inference.
_OST_META_KEYS = (
    "ost_steps", "ost_learning_rate", "ost_scaling_learning_rate", "ost_kl_top", "ost_seed", "ost_womi",
    "ost_neutrality_tol",
)
# Declared `to_dict()` fields that serialize as a fresh JSON list.
_LIST_SERIALIZED_FIELDS = frozenset({"opt_betas", "vector_lens", "num_centroids", "num_res_centroids", "exp_offsets"})
# Quantization-time offload paths, placement policy and worker-lifecycle
# controls describe the machine that produced a checkpoint. They are neither
# needed nor safe to replay elsewhere, so EXL3 and GGUF drop them from `meta`.
_EXECUTION_ONLY_META_KEYS = (
    "offload_to_disk", "offload_to_disk_path", "pack_impl", "gc_mode", "wait_for_submodule_finalizers",
    "auto_forward_data_parallel", "dense_vram_strategy", "dense_vram_strategy_devices", "moe_vram_strategy",
    "moe_vram_strategy_devices", "weight_only",
)


def _write_declared_fields(config, payload: Dict[str, Any], names: Tuple[str, ...]) -> None:
    for name in names:
        value = getattr(config, name)
        payload[name] = list(value) if name in _LIST_SERIALIZED_FIELDS else value


# `to_dict()` stores settings that do not take part in inference inside
# `meta`. They are real config fields, so both reload paths (`from_quant_config`
# and `QuantizeConfig(**config.to_dict())`) must lift them back to the top
# level; otherwise a serialized config silently reloads with class defaults.
_SERIALIZED_META_FIELD_NAMES = (
    "telemetry",
    "fallback",
    "hessian",
    "gptaq",
    "foem",
    "g2ptq",
    "jointq",
    "moequant",
    "weight_only",
    "preprocessors",
    "gc_mode",
    "wait_for_submodule_finalizers",
    "auto_forward_data_parallel",
    "dense_vram_strategy",
    "dense_vram_strategy_devices",
    "moe_vram_strategy",
    "moe_vram_strategy_devices",
    "moe",
    "p2p",
    "offload_to_disk",
    "offload_to_disk_path",
    "pack_impl",
    "mse",
    "mock_quantization",
    "act_group_aware",
    "true_sequential",
    "static_groups",
    "damp_percent",
    "damp_auto_increment",
    *_PARO_OPT_FIELDS,
    "scale_search_chunked_activations",
    *_ADMMQ_SOLVER_FIELDS,
    # OSTQuant transformation schedule. These are calibration settings: the
    # exported tensors are already fused, so they never change inference.
    *_OST_META_KEYS,
)


def _lift_serialized_meta_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Lift `meta`-stored config settings back to the top level.

    An explicit top-level key wins over the `meta` copy, so a caller can
    override one field without rebuilding the whole payload.
    """

    meta_payload = payload.get(META_FIELD)
    if not isinstance(meta_payload, dict) or not meta_payload:
        return payload
    lifted = dict(payload)
    for field_name in _SERIALIZED_META_FIELD_NAMES:
        if field_name not in lifted and field_name in meta_payload:
            lifted[field_name] = meta_payload.get(field_name)
    return lifted


def _validate_quantize_config_factory_kwargs(target_cls, payload: Dict[str, Any]) -> None:
    known_fields = _known_quantize_config_field_names()
    allowed_keys = (
        known_fields
        | _QUANTIZE_CONFIG_CONSTRUCTOR_ONLY_KEYS
        | _QUANTIZE_CONFIG_LEGACY_SERIALIZED_KEYS
    )
    unknown = sorted(key for key in payload if key not in allowed_keys)
    if unknown:
        details = []
        for key in unknown:
            matches = difflib.get_close_matches(key, sorted(allowed_keys), n=1)
            details.append(f"`{key}`" + (f" (did you mean `{matches[0]}`?)" if matches else ""))
        raise TypeError(
            "QuantizeConfig: unexpected quantization config keyword(s): "
            + ", ".join(details)
            + f". `{target_cls.__name__}` accepts fields from the quantization config classes."
        )

    # Include init=False fields: the concrete class owns and normalises them,
    # so passing one back from `to_dict` is not a foreign-method setting.
    target_field_names = {field.name for field in fields(target_cls)}
    ignored = sorted(
        key
        for key in payload
        if key not in target_field_names and key not in _QUANTIZE_CONFIG_CONSTRUCTOR_ONLY_KEYS
    )
    if ignored:
        log.warn(
            f"QuantizeConfig: `{target_cls.__name__}` does not accept {ignored}; "
            "these settings belong to another quantization method and are ignored. "
            "Use the matching concrete config class to set them."
        )


def _prepare_target_quantize_config_kwargs(target_cls, payload: Dict[str, Any]) -> Dict[str, Any]:
    _validate_quantize_config_factory_kwargs(target_cls, payload)
    normalized = _normalize_quantize_config_payload_for_target_cls(target_cls, payload)
    return _filter_quantize_config_payload_for_target_cls(target_cls, normalized)


class QuantizeConfigMeta(type):
    def __instancecheck__(cls, instance):
        if cls is QuantizeConfig:
            return isinstance(instance, BaseQuantizeConfig)
        return super().__instancecheck__(instance)

    def __subclasscheck__(cls, subclass):
        if cls is QuantizeConfig:
            try:
                return issubclass(subclass, BaseQuantizeConfig)
            except TypeError:
                return False
        return super().__subclasscheck__(subclass)

    def __call__(cls, *args, **kwargs):
        kwargs = _normalize_quantize_config_constructor_kwargs(kwargs)
        if cls is QuantizeConfig:
            # A serialized `to_dict()` payload keeps calibration/meta settings
            # inside `meta`; lift them before class resolution so e.g. an RTN
            # payload keeps its `weight_only` marker and is not read as AWQ.
            kwargs = _lift_serialized_meta_fields(kwargs)
            target_cls = _resolve_quantize_config_class(kwargs)
            # Only a serialized `to_dict()` payload can describe a checkpoint
            # written before the #5583/#5302 rejections. A fresh construction
            # must reach `validate_smoother_support`/`validate_applied_options`
            # and fail instead of silently discarding the option (#6171).
            serialized_payload = isinstance(kwargs.get(META_FIELD), Mapping) and bool(
                kwargs.get(META_FIELD)
            )
            if serialized_payload:
                kwargs = _drop_unapplied_smoothers(kwargs, target_cls)
                kwargs = _drop_unapplied_options(kwargs, target_cls)
            target_kwargs = _prepare_target_quantize_config_kwargs(target_cls, kwargs)
            return type.__call__(target_cls, *args, **target_kwargs)
        # A concrete class rebuilt from its own `to_dict()` payload must keep
        # the same meta-held settings as the `QuantizeConfig` factory. Lift
        # only the fields this class declares.
        init_fields = {field.name for field in fields(cls) if field.init}
        kwargs = {
            key: value
            for key, value in _lift_serialized_meta_fields(kwargs).items()
            if key in kwargs or key in init_fields
        }
        return super().__call__(*args, **kwargs)


def _normalize_quantize_config_constructor_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    if not kwargs:
        return kwargs

    normalized = dict(kwargs)
    if FORMAT_FIELD_COMPAT_MARLIN in normalized:
        # Third-party AutoGPTQ checkpoints write `is_marlin_format: false`.
        # Only the legacy `true` value requested the removed runtime layout.
        if _is_truthy_compat_flag(normalized.pop(FORMAT_FIELD_COMPAT_MARLIN)):
            raise ValueError(
                "QuantizeConfig: `is_marlin_format: true` is no longer supported. Use `format=\"marlin\"` only for legacy checkpoint inspection, "
                "or `format=\"gptq\"` for new GPTQ quantization."
            )
    if METHOD_FIELD_CODE not in normalized and QUANT_METHOD_FIELD in normalized:
        normalized[METHOD_FIELD_CODE] = normalized[QUANT_METHOD_FIELD]
    normalized.pop(QUANT_METHOD_FIELD, None)

    if FORMAT_FIELD_CODE not in normalized and FORMAT_FIELD_CHECKPOINT in normalized:
        normalized[FORMAT_FIELD_CODE] = normalized[FORMAT_FIELD_CHECKPOINT]
    normalized.pop(FORMAT_FIELD_CHECKPOINT, None)

    # Serialized payloads also use the legacy `version`/`fmt` names for the
    # checkpoint format and `wbits` for the bit width.
    for legacy_key in ("version", "fmt"):
        if legacy_key in normalized:
            legacy_value = normalized.pop(legacy_key)
            if FORMAT_FIELD_CODE not in normalized:
                normalized[FORMAT_FIELD_CODE] = legacy_value
    if "wbits" in normalized:
        wbits = normalized.pop("wbits")
        if BITS_FIELD_CODE not in normalized:
            normalized[BITS_FIELD_CODE] = wbits

    if "zero_point" in normalized:
        zero_point = normalized.pop("zero_point")
        if not isinstance(zero_point, bool):
            raise TypeError("QuantizeConfig: `zero_point` must be a bool")
        if SYMMETRIC_FIELD_CODE not in normalized:
            normalized[SYMMETRIC_FIELD_CODE] = not zero_point

    if MACAQ_ROTATION_FIELD in normalized:
        # Factory round-trip of a MACaQ `to_dict()` payload (#4225).
        normalized["rotation"] = normalized.pop(MACAQ_ROTATION_FIELD)
    return normalized


def _is_truthy_compat_flag(value: Any) -> bool:
    """Interpret a legacy boolean field, tolerating JSON strings."""

    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def resolve_model_rotation(qcfg: Any) -> Optional[str]:
    """Return the model-wide rotation a config asks for, or `None`.

    Real configs answer through `model_rotation`, which a method can override
    when it reuses `rotation` for its own per-layer transform. Lightweight
    stand-ins that only carry `rotation` keep working.
    """

    if qcfg is None:
        return None
    if hasattr(qcfg, "model_rotation"):
        return qcfg.model_rotation
    return getattr(qcfg, "rotation", None)


#: Formats whose kernels apply the online Hadamard a rotated checkpoint needs.
#: ``rotation`` fuses an orthogonal transform into the weights, and only the
#: GPTQ layouts have a kernel that applies the matching transform to the
#: activations. Every other format accepted the option, quantized the rotated
#: model with kernels that ignore it (FP8 nll 21.05 -> 30.20, AWQ 21.59 ->
#: 30.68), and saved a checkpoint the loader then refuses (issue #4666).
ROTATION_SUPPORTED_FORMATS = frozenset({FORMAT.GPTQ, FORMAT.GPTQ_V2})


def validate_rotation_format(
    qcfg: Any, *, format_code: Optional[FORMAT] = None
) -> None:
    """Reject model-wide rotation on a format whose kernels cannot apply it.

    The load path only accepts a rotated checkpoint whose format is GPTQ or
    GPTQ_V2, and only the GPTQ kernels apply the online Hadamard. Accepting
    ``rotation`` on any other config silently produced a broken in-session
    model plus an unloadable checkpoint (issue #4666).
    """

    rotation = resolve_model_rotation(qcfg)
    if not rotation:
        return
    resolved = (
        format_code
        if format_code is not None
        else resolve_quant_format(
            getattr(qcfg, "format", None), getattr(qcfg, "method", None)
        )
    )
    if resolved in ROTATION_SUPPORTED_FORMATS:
        return
    supported = ", ".join(sorted(f"FORMAT.{fmt.name}" for fmt in ROTATION_SUPPORTED_FORMATS))
    raise ValueError(
        f"{type(qcfg).__name__}: `rotation={rotation!r}` is only supported for the GPTQ "
        f"checkpoint layouts ({supported}); the configured format resolves to "
        f"`{resolved}`, whose kernels ignore the online Hadamard. Quantize without "
        "`rotation`, or use a GPTQ config."
    )


#: Methods whose quantizer runs a calibrated solve. Their weight mathematics
#: has no weight-smoothing step: only the GPTQ/QQQ fallback path smooths, and
#: that path reads `fallback.smooth`. The top-level `smoother` belongs to the
#: weight-only recipes (RTN and the direct GGUF/BitsAndBytes packers), so a
#: calibrated config that carries one persists a setting no tensor ever sees
#: (issue #5302).
_CALIBRATED_METHODS = frozenset(
    {
        METHOD.GPTQ,
        METHOD.ADMMQ,
        METHOD.OSTQUANT,
        METHOD.QQQ,
        METHOD.AWQ,
        METHOD.PARO,
        METHOD.VPTQ,
        METHOD.MACAQ,
        METHOD.EXL3,
    }
)

#: Calibrated methods whose fallback path does read a smoother. The others
#: have no smoothing step anywhere, so pointing at `fallback` would be wrong.
_FALLBACK_SMOOTHER_METHODS = frozenset(
    {METHOD.GPTQ, METHOD.ADMMQ, METHOD.OSTQUANT, METHOD.QQQ}
)

#: Weight-only methods whose packing path never applies a top-level `smooth`.
#: NF12 is a lossless format and refuses one at pack time; the Tenstorrent
#: block-float and FP8 packers have no smoothing step at all. Rejecting here
#: fails at construction instead of after a model load (#5401).
_SMOOTHERLESS_WEIGHT_ONLY_METHODS = frozenset(
    {METHOD.CPTC, METHOD.NF12, METHOD.TT_BLOCKFLOAT, METHOD.FP8, METHOD.SINQ}
)

#: Methods whose weight-only lifecycle reads `smooth` in its own packing path.
#: RTN shares ``METHOD.GPTQ`` with GPTQ, so ``uses_weight_only_lifecycle()`` is
#: the authoritative test and the method set is only a cheap negative filter.
_WEIGHT_ONLY_METHODS = frozenset(
    {
        METHOD.GGUF,
        METHOD.BITSANDBYTES,
        METHOD.NF12,
        METHOD.CPTC,
        METHOD.FP8,
        METHOD.TT_BLOCKFLOAT,
        METHOD.SINQ,
    }
)


def _is_weight_only_lifecycle(qcfg: Any) -> bool:
    """Return whether ``qcfg`` packs through the weight-only lifecycle."""

    checker = getattr(qcfg, "uses_weight_only_lifecycle", None)
    if callable(checker):
        return bool(checker())
    return getattr(qcfg, "method", None) in _WEIGHT_ONLY_METHODS


def _unapplied_smoother_error(owner: Any, method: METHOD, field: str) -> ValueError:
    """Build the rejection for a smoother the calibrated quantizer ignores."""

    if method in _FALLBACK_SMOOTHER_METHODS:
        remedy = (
            "Set it on `fallback=Fallback(smooth=...)` instead: the fallback path is "
            "the only part of this quantizer that applies a smoother."
        )
    else:
        remedy = (
            "Remove it: this quantizer has no weight-smoothing step, so the option "
            "changes no weight. The weight-only RTN/GGUF/BitsAndBytes `smooth=` "
            "recipe is the one that applies a smoother."
        )
    return ValueError(
        f"{owner}: `{field}` is not applied by the {method.value.upper()} quantizer; "
        "the calibrated solve has no weight-smoothing step, so the option would only "
        f"be persisted in the checkpoint. {remedy}"
    )


def _has_smoother(value: Any) -> bool:
    """Return whether a smoother payload names a real smoothing method."""

    if value is None:
        return False
    if isinstance(value, SmootherConfig):
        return value.smooth is not None
    if isinstance(value, SmoothMethod):
        return True
    if isinstance(value, Mapping):
        if value.get("smooth") is not None:
            return True
        return any(key in value for key in ("type", "name"))
    return True


def _weight_only_fallback_smoother_error(owner: Any, method: METHOD, field: str) -> ValueError:
    """Build the rejection for a weight-only `fallback.smooth` (#5401)."""

    return ValueError(
        f"{owner}: `{field}` is not applied by the {method.value.upper()} quantizer; "
        "its weight-only packing path reads only the top-level smoother, so the "
        "option would only be persisted in the checkpoint. "
        "Set it on `smoother=`/`smooth=` instead."
    )


def _smootherless_weight_only_error(owner: Any, method: METHOD, field: str) -> ValueError:
    """Build the rejection for a smoother a lossless weight-only format cannot use."""

    return ValueError(
        f"{owner}: `{field}` is not supported by the {method.value.upper()} quantizer; "
        "this format has no weight-smoothing step, so the option changes no weight "
        "and is refused instead of failing later during packing. Remove it."
    )


#: ``(weight_only, methods, keys, error)``: smoother keys a quantizer records
#: but never applies, in raise order. A weight-only packing path reads only the
#: top-level smoother, so its ``fallback.smooth`` is ignored (#5401) and the
#: lossless/load-only formats ignore every smoother. A calibrated solve has no
#: smoothing step; only the GPTQ/ADMM-Q/QQQ fallback reads ``fallback.smooth``
#: (#5302). Read by construction, ``dynamic`` validation and checkpoint loading.
_UNAPPLIED_SMOOTHER_RULES = (
    (True, frozenset(METHOD), ("fallback.smooth",), _weight_only_fallback_smoother_error),
    (True, _SMOOTHERLESS_WEIGHT_ONLY_METHODS, ("smoother", "smooth"), _smootherless_weight_only_error),
    (False, _CALIBRATED_METHODS, ("smoother", "smooth"), _unapplied_smoother_error),
    (
        False,
        _CALIBRATED_METHODS - _FALLBACK_SMOOTHER_METHODS,
        ("fallback.smooth",),
        _unapplied_smoother_error,
    ),
)


def _unapplied_smoothers(
    method: METHOD, weight_only: bool, values: Mapping[str, Any]
) -> List[Tuple[str, Callable[[Any, METHOD, str], ValueError]]]:
    """Return ``(key, error builder)`` for every smoother in ``values`` the quantizer ignores.

    ``values`` maps ``smoother``, ``smooth`` and ``fallback.smooth`` to the
    configured payloads. Hits are listed in raise order.
    """

    return [
        (key, error)
        for rule_weight_only, methods, keys, error in _UNAPPLIED_SMOOTHER_RULES
        if rule_weight_only == weight_only and method in methods
        for key in keys
        if _has_smoother(values.get(key))
    ]


def _smoother_payload_values(payload: Mapping) -> Dict[str, Any]:
    """Read the ``_unapplied_smoothers`` keys from a payload or ``dynamic`` rule."""

    fallback = payload.get("fallback")
    return {
        "smoother": payload.get("smoother"),
        "smooth": payload.get("smooth"),
        "fallback.smooth": fallback.get("smooth") if isinstance(fallback, Mapping) else None,
    }


def validate_smoother_support(qcfg: Any) -> None:
    """Reject a configured smoother on a calibrated method that ignores it (#5302).

    ``smoother=``/``smooth=`` (and a ``SmootherConfig`` in ``preprocessors``,
    which normalizes into ``smoother``) is a field of ``PreProcessorConfig``,
    so every calibrated config accepted and persisted it. AWQ, Paro, VPTQ,
    MACaQ and EXL3 never read it; GPTQ and QQQ read only ``fallback.smooth``.
    ``GPTQConfig(bits=4, smoother=SmoothMAD(k=1.0))`` therefore quantized
    bit-identically to no smoother while the checkpoint recorded that clipping
    had run.

    Reject the request where it is made, exactly like the protocol compiler
    refuses ``weight.prepare`` for these methods, instead of shipping a no-op.
    Weight-only methods keep their top-level ``smooth`` (RTN, GGUF and
    BitsAndBytes apply it in their own packing path), but a ``fallback.smooth``
    there is rejected too: only the GPTQ/QQQ fallback branch reads it, so a
    weight-only config that records one claims smoothing its weights never got
    (#5401). Lossless/load-only weight-only formats (NF12, Tenstorrent
    block-float, FP8) apply no smoother at all, so their top-level ``smoother``
    is refused at construction rather than at pack time.
    Checkpoint loading is handled by ``_drop_unapplied_smoothers`` so a config
    written before this fix still describes the weights it actually produced.
    """

    method = getattr(qcfg, "method", None)
    if not isinstance(method, METHOD):
        return

    # `_normalize_preprocessor_state` sets `smooth` to `smoother.smooth`, so the
    # two keys are both set or both unset here and `smoother` is reported.
    values = {
        "smoother": getattr(qcfg, "smoother", None),
        "smooth": getattr(qcfg, "smooth", None),
        "fallback.smooth": getattr(getattr(qcfg, "fallback", None), "smooth", None),
    }
    for key, error in _unapplied_smoothers(method, _is_weight_only_lifecycle(qcfg), values):
        raise error(type(qcfg).__name__, method, key)


#: MSE components each method's quantizer actually reads. GPTQ, QQQ and RTN
#: share the ``Quantizer`` shrink grid (``norm`` + ``grid_budget``); AWQ runs
#: its clip grid (``clip_grid_budget``) and never the shrink search. Every other
#: method runs neither, so a non-default ``mse`` only adds a claim to the
#: checkpoint (#5583, the #5302 class).
_MSE_APPLIED_COMPONENTS: Dict[METHOD, frozenset] = {
    METHOD.GPTQ: frozenset({"norm", "grid_budget"}),
    METHOD.ADMMQ: frozenset({"norm", "grid_budget"}),
    METHOD.OSTQUANT: frozenset({"norm", "grid_budget"}),
    METHOD.QQQ: frozenset({"norm", "grid_budget"}),
    METHOD.AWQ: frozenset({"clip_grid_budget"}),
}

#: Every ``MSEConfig`` field, in the order a rejection names them.
_MSE_COMPONENTS = ("norm", "grid_budget", "clip_grid_budget")


def _mse_config(value: Any) -> Optional[MSEConfig]:
    """Return ``value`` as an ``MSEConfig``, or ``None`` when it is unusable."""

    try:
        return _normalize_mse(value)
    except (TypeError, ValueError):
        return None


def _mse_non_default_components(mse: Any) -> Tuple[str, ...]:
    """Return the ``MSEConfig`` fields that differ from their default."""

    if not isinstance(mse, MSEConfig):
        return ()
    components = []
    if mse.norm:
        components.append("norm")
    if mse.grid_budget is not None:
        components.append("grid_budget")
    if mse.clip_grid_budget is not None:
        components.append("clip_grid_budget")
    return tuple(components)


def _unapplied_option_error(owner: str, method: METHOD, field: str, remedy: str) -> ValueError:
    """Build the rejection for a shared option the method's quantizer ignores."""

    return ValueError(
        f"{owner}: `{field}` is not applied by the {method.value.upper()} quantizer; "
        "the option would only be persisted in the checkpoint and would not change "
        f"a weight. {remedy}"
    )


def _unapplied_mse_error(
    owner: str,
    method: METHOD,
    components: Tuple[str, ...],
    *,
    field_prefix: str = "mse",
) -> ValueError:
    """Build the rejection for the ``mse`` fields the quantizer never reads."""

    labels = [f"{field_prefix}.{component}" for component in components]
    extra = ""
    if len(labels) > 1:
        extra = " Also: " + ", ".join(f"`{label}`" for label in labels[1:]) + "."
    if method is METHOD.AWQ:
        remedy = (
            "AWQ's clip grid reads only `mse.clip_grid_budget`; the shrink-grid "
            "`norm`/`grid_budget` fields belong to GPTQ/QQQ/RTN."
        )
    else:
        remedy = (
            "This packer runs no MSE search, so remove `mse`; the shrink grid "
            "belongs to GPTQ/QQQ/RTN."
        )
    return ValueError(
        f"{owner}: `{labels[0]}` is not applied by the {method.value.upper()} quantizer; "
        "the option would only be persisted in the checkpoint and would not change "
        f"a weight.{extra} {remedy}"
    )


def _ignored_mse_components(method: METHOD, mse: Any) -> Tuple[str, ...]:
    """Return the configured ``mse`` fields ``method``'s quantizer never reads."""

    applied = _MSE_APPLIED_COMPONENTS.get(method, frozenset())
    return tuple(
        component
        for component in _mse_non_default_components(mse)
        if component not in applied
    )


#: ``(method, key, requested, remedy)``: shared options ``method``'s quantizer
#: never reads (#5583), in raise order. ``mse`` is checked per component by
#: ``_ignored_mse_components``. Read by construction, ``dynamic`` validation and
#: checkpoint loading.
_UNAPPLIED_OPTION_RULES = (
    (
        METHOD.AWQ,
        "desc_act",
        lambda value: value is True,
        "AWQ does not reorder activation columns; leave `desc_act=False` (the default), or use a GPTQ config.",
    ),
    (
        METHOD.ADMMQ,
        "damp_auto_increment",
        _damp_auto_increment_requested,
        "ADMM-Q damps the Hessian once with `damp_percent` and runs no incremental damp-recovery grid; "
        "leave `damp_auto_increment=0` (the default).",
    ),
    (
        METHOD.QQQ,
        "gptaq",
        lambda value: value is not None,
        "QQQ does not run the GPTAQ calibration; remove `gptaq` or use a GPTQ config.",
    ),
    (
        METHOD.QQQ,
        "act_group_aware",
        lambda value: value is True,
        "QQQ has no activation-group-aware calibration; leave `act_group_aware=False` (the default).",
    ),
)


def _unapplied_options(method: METHOD, get: Callable[[str], Any]) -> List[Tuple[str, str]]:
    """Return ``(key, remedy)`` for every option ``get`` reports that ``method`` ignores."""

    return [
        (key, remedy)
        for rule_method, key, requested, remedy in _UNAPPLIED_OPTION_RULES
        if method is rule_method and requested(get(key))
    ]


def validate_applied_options(qcfg: Any) -> None:
    """Reject shared options the method's quantizer never reads (#5583).

    #5302 made an unapplied ``smoother`` fail at construction. The other shared
    ``PreProcessorConfig``/``GPTQConfig`` fields have the same problem: every
    method config accepts them, the writer persists them in
    ``quantize_config.json``, and the quantizer never looks at them. So
    ``AWQConfig(desc_act=True)``, ``AWQConfig(mse=2.0)``, ``GGUFConfig(mse=2.0)``,
    ``BitsAndBytesConfig(mse=2.0)``, ``QQQConfig(gptaq=...)`` and
    ``QQQConfig(act_group_aware=True)`` all produced a checkpoint byte-identical
    to the default while the metadata claimed the option had run.

    Reject the request where it is made. Checkpoint loading is handled by
    ``_drop_unapplied_options`` so a config written before this fix still loads
    and describes the weights it actually produced.
    """

    method = getattr(qcfg, "method", None)
    if not isinstance(method, METHOD):
        return

    owner = type(qcfg).__name__
    # `_validate_bool_fields` already rejected non-bool `desc_act`/`act_group_aware`.
    rules = _unapplied_options(method, lambda key: getattr(qcfg, key, None))
    # Raise order: the AWQ/ADMM-Q rules, `mse`, then the QQQ rules.
    if rules and method is not METHOD.QQQ:
        raise _unapplied_option_error(owner, method, *rules[0])
    ignored_mse = _ignored_mse_components(method, getattr(qcfg, "mse", None))
    if ignored_mse:
        raise _unapplied_mse_error(owner, method, ignored_mse)
    if rules:
        raise _unapplied_option_error(owner, method, *rules[0])


def _validate_dynamic_applied_options(owner, layer_name: str, layer_dict: Mapping) -> None:
    """Reject per-module options the method's quantizer never reads (#5583).

    A ``dynamic`` rule is merged into the per-module config when the module is
    first matched, so an option that is a no-op at the top level is a no-op
    here too, but it is still serialized into ``quantize_config.json``.
    """

    method = getattr(owner, "method", None)
    if not isinstance(method, METHOD):
        return

    owner_name = owner.__class__.__name__
    label = f"dynamic['{layer_name}']"

    if layer_dict.get("jointq") not in (None, False):
        if method is not METHOD.GPTQ or _is_weight_only_lifecycle(owner):
            raise ValueError(f"{owner_name}: `{label}.jointq` requires method `gptq` with calibration.")

    rules = [(f"{label}.{key}", remedy) for key, remedy in _unapplied_options(method, layer_dict.get)]
    # Raise order: the AWQ rule, `mse`, the ADMM-Q incompatibility list, then
    # the ADMM-Q/QQQ rules.
    if rules and method is METHOD.AWQ:
        raise _unapplied_option_error(owner_name, method, *rules[0])

    if layer_dict.get("mse") is not None:
        ignored_mse = _ignored_mse_components(method, _mse_config(layer_dict.get("mse")))
        if ignored_mse:
            raise _unapplied_mse_error(
                owner_name,
                method,
                ignored_mse,
                field_prefix=f"{label}.mse",
            )

    if method is METHOD.ADMMQ:
        incompatible = [
            key for key in ("activation", "gptaq", "foem")
            if layer_dict.get(key) is not None
        ]
        g2ptq = layer_dict.get("g2ptq")
        if g2ptq is not None and g2ptq is not False:
            incompatible.append("g2ptq")
        incompatible.extend(
            key for key in ("mock_quantization", "static_groups", "act_group_aware")
            if layer_dict.get(key) is True
        )
        for key in ("gsq", "gsq_training"):
            option = layer_dict.get(key)
            enabled = option.get("enabled", False) if isinstance(option, Mapping) else getattr(option, "enabled", False)
            if enabled:
                incompatible.append(key)
        if incompatible:
            options = ", ".join(f"`{label}.{key}`" for key in incompatible)
            raise ValueError(f"{owner_name}: ADMM-Q does not support {options}.")

    if rules:
        raise _unapplied_option_error(owner_name, method, *rules[0])


def _warn_dropped_options(target_cls: type, dropped: list) -> None:
    """Report the options removed from a loaded checkpoint config."""

    if not dropped:
        return
    log.warn(
        "QuantizeConfig: %s does not apply %s; dropping them from the loaded "
        "checkpoint config. The recorded options never changed a weight, so the "
        "stored tensors are unchanged (issue #5583).",
        target_cls.__name__,
        ", ".join(sorted(set(dropped))),
    )


def _drop_option_key(payload: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Remove ``key`` from a payload and from its ``meta`` copy."""

    cleaned = {name: value for name, value in payload.items() if name != key}
    meta_payload = cleaned.get(META_FIELD)
    if isinstance(meta_payload, Mapping) and key in meta_payload:
        cleaned[META_FIELD] = {
            name: value for name, value in meta_payload.items() if name != key
        }
    return cleaned


_MSE_COMPONENT_DEFAULTS = {
    "norm": 0.0,
    "grid_budget": None,
    "clip_grid_budget": None,
}


def _prune_mse_option(value: Any, ignored: Tuple[str, ...]) -> Any:
    """Remove the ``ignored`` components from one ``mse`` option value.

    ``None`` means the option no longer carries a setting and must be dropped.
    An ``MSEConfig`` is rebuilt with only the ignored fields reset, a mapping
    loses only the ignored keys (so its remaining fields still merge onto the
    base config, as in ``dynamic``), and a bare number is the legacy ``norm``
    form.
    """

    if isinstance(value, MSEConfig):
        pruned = replace(
            value, **{name: _MSE_COMPONENT_DEFAULTS[name] for name in ignored}
        )
        return pruned if _mse_non_default_components(pruned) else None
    if isinstance(value, Mapping):
        pruned = {name: item for name, item in value.items() if name not in ignored}
        return pruned or None
    if "norm" in ignored:
        return None
    return value


def _set_option_value(payload: Dict[str, Any], key: str, value: Any) -> Dict[str, Any]:
    """Replace ``key`` in a payload and in its ``meta`` copy."""

    cleaned = dict(payload)
    cleaned[key] = value
    meta_payload = cleaned.get(META_FIELD)
    if isinstance(meta_payload, Mapping) and key in meta_payload:
        cleaned[META_FIELD] = {
            **meta_payload,
            key: asdict(value) if isinstance(value, MSEConfig) else value,
        }
    return cleaned


def _drop_unapplied_options(payload: Dict[str, Any], target_cls: type) -> Dict[str, Any]:
    """Honor the weights of a checkpoint written before the #5583 rejection.

    These options were never applied by the quantizer, so a checkpoint that
    records one still contains the default weights. Dropping the claim on load
    keeps that checkpoint usable and makes its config describe what actually
    produced the tensors, instead of failing a load that used to work.
    """

    method = payload.get(METHOD_FIELD_CODE, payload.get(QUANT_METHOD_FIELD, METHOD.GPTQ))
    try:
        method = _normalize_quant_method(method)
    except (TypeError, ValueError):
        return payload

    dropped = []
    for key, _ in _unapplied_options(method, payload.get):
        payload = _drop_option_key(payload, key)
        dropped.append(key)

    if "mse" in payload:
        ignored_mse = _ignored_mse_components(method, _mse_config(payload.get("mse")))
        if ignored_mse:
            pruned_mse = _prune_mse_option(payload.get("mse"), ignored_mse)
            if pruned_mse is None:
                payload = _drop_option_key(payload, "mse")
            else:
                payload = _set_option_value(payload, "mse", pruned_mse)
            dropped.extend(f"mse.{component}" for component in ignored_mse)

    dynamic = payload.get("dynamic")
    if isinstance(dynamic, Mapping):
        cleaned = {}
        changed = False
        for pattern, override in dynamic.items():
            if isinstance(override, Mapping):
                blocked = [key for key, _ in _unapplied_options(method, override.get)]
                if override.get("mse") is not None:
                    ignored_mse = _ignored_mse_components(
                        method, _mse_config(override.get("mse"))
                    )
                    if ignored_mse:
                        pruned_mse = _prune_mse_option(override.get("mse"), ignored_mse)
                        if pruned_mse is None:
                            blocked.append("mse")
                        else:
                            override = {**override, "mse": pruned_mse}
                            changed = True
                        dropped.extend(
                            f"dynamic[{pattern}].mse.{component}"
                            for component in ignored_mse
                        )
                if blocked:
                    override = {
                        key: value for key, value in override.items() if key not in blocked
                    }
                    changed = True
                    dropped.extend(f"dynamic[{pattern}].{key}" for key in blocked)
            cleaned[pattern] = override
        if changed:
            payload = dict(payload)
            payload["dynamic"] = cleaned

    _warn_dropped_options(target_cls, dropped)
    return payload


def _warn_dropped_smoothers(target_cls: type, dropped: list) -> None:
    """Report the smoothers removed from a loaded checkpoint config."""

    if not dropped:
        return
    log.warn(
        "QuantizeConfig: %s does not apply a smoother; dropping %s from the loaded "
        "checkpoint config. The recorded option never changed a weight, so the "
        "stored tensors are unchanged (issue #5302).",
        target_cls.__name__,
        ", ".join(sorted(set(dropped))),
    )


def _drop_unapplied_smoothers(payload: Dict[str, Any], target_cls: type) -> Dict[str, Any]:
    """Honor the weights of a checkpoint written before the #5302 rejection.

    The smoother was never applied by these quantizers, so a checkpoint that
    records one still contains plain (unsmoothed) weights. Dropping the claim
    on load keeps that checkpoint usable and makes its config describe what
    actually produced the tensors, instead of failing a load that used to work.
    """

    method = payload.get(METHOD_FIELD_CODE, payload.get(QUANT_METHOD_FIELD, METHOD.GPTQ))
    try:
        method = _normalize_quant_method(method)
    except (TypeError, ValueError):
        return payload
    # A `weight_only`/GGUF/FP8/BnB/NF12 payload is a weight-only recipe, whose
    # packing path reads only the top-level `smooth` (#5401). The classes are
    # defined below; the names resolve when a checkpoint is loaded.
    weight_only = _peek_weight_only_method(payload.get("weight_only")) is not None or issubclass(
        target_cls, (RTNConfig, GGUFConfig, BitsAndBytesConfig, FP8Config, NF12Config, TTBlockfloatConfig)
    )

    dropped = []
    for key, _ in _unapplied_smoothers(method, weight_only, _smoother_payload_values(payload)):
        if key == "fallback.smooth":
            payload = {
                **payload,
                "fallback": {name: value for name, value in payload["fallback"].items() if name != "smooth"},
            }
        else:
            payload = {name: value for name, value in payload.items() if name != key}
        dropped.append(key)

    if not weight_only and method in _CALIBRATED_METHODS:
        payload = _drop_preprocessor_smoothers(payload, dropped)

    dynamic = payload.get("dynamic")
    if isinstance(dynamic, Mapping):
        cleaned = {}
        changed = False
        for pattern, override in dynamic.items():
            if isinstance(override, Mapping):
                # A `dynamic` rule loses the whole `fallback`, not only its `smooth`.
                blocked = {
                    key.partition(".")[0]
                    for key, _ in _unapplied_smoothers(
                        method, weight_only, _smoother_payload_values(override)
                    )
                }
                if blocked:
                    override = {
                        key: value for key, value in override.items() if key not in blocked
                    }
                    changed = True
                    dropped.extend(f"dynamic[{pattern}].{key}" for key in sorted(blocked))
            cleaned[pattern] = override
        if changed:
            payload = dict(payload)
            payload["dynamic"] = cleaned

    _warn_dropped_smoothers(target_cls, dropped)
    return payload


def _drop_preprocessor_smoothers(payload: Dict[str, Any], dropped: list) -> Dict[str, Any]:
    """Remove smoother entries from ``preprocessors`` and ``meta.preprocessors``."""

    preprocessors = payload.get("preprocessors")
    if isinstance(preprocessors, list):
        kept = []
        for entry in preprocessors:
            code = None
            smooth = None
            if isinstance(entry, SmootherConfig):
                code, smooth = PreProcessorCode.SMOOTHER.value, entry.smooth
            elif isinstance(entry, SmoothMethod):
                code, smooth = PreProcessorCode.SMOOTHER.value, entry
            elif isinstance(entry, Mapping):
                code = str(entry.get("code", "")).strip().lower()
                smooth = entry.get("smooth")
                if code == "" and _has_smoother(entry):
                    code, smooth = PreProcessorCode.SMOOTHER.value, entry
            elif isinstance(entry, str):
                normalized = entry.strip().lower()
                if normalized not in {
                    PreProcessorCode.AUTO_MODULE_DECODER.value,
                    PreProcessorCode.TENSOR_PARALLEL_PADDER.value,
                }:
                    code, smooth = PreProcessorCode.SMOOTHER.value, entry
            if code == PreProcessorCode.SMOOTHER.value and _has_smoother(smooth):
                dropped.append("preprocessors[smoother]")
                continue
            kept.append(entry)
        if len(kept) != len(preprocessors):
            payload = dict(payload)
            payload["preprocessors"] = kept

    meta_payload = payload.get(META_FIELD)
    if isinstance(meta_payload, Mapping):
        meta_preprocessors = meta_payload.get("preprocessors")
        if isinstance(meta_preprocessors, list):
            kept = [
                entry
                for entry in meta_preprocessors
                if not (
                    isinstance(entry, Mapping)
                    and str(entry.get("code", "")).strip().lower()
                    == PreProcessorCode.SMOOTHER.value
                    and _has_smoother(entry.get("smooth"))
                )
            ]
            if len(kept) != len(meta_preprocessors):
                payload = dict(payload)
                updated_meta = dict(meta_payload)
                if kept:
                    updated_meta["preprocessors"] = kept
                else:
                    updated_meta.pop("preprocessors", None)
                payload[META_FIELD] = updated_meta
                dropped.append("meta.preprocessors[smoother]")

    return payload


# `meta` switches for retired ds4rt features. Nothing reads them anymore, but
# silently ignoring one would change a run without telling the caller. Warn
# once per key and name its replacement (`None`: the feature was removed). A
# dotted key names a nested entry. `to_dict()` drops them, so re-saving a
# config cleans it.
_RETIRED_META_KEYS = {
    # `ds4rt_error_ledger` itself stays: its `family_join` and
    # `run.projection_checkpoint` entries still drive EXL3 route recovery and
    # projection checkpoints. The seed inventory only fed the removed ledger.
    "ds4rt_error_ledger.run.projection_checkpoint_seed": None,
    "ds4rt_error_ledger.run.remote_workers": None,
    "ds4rt_inline_mixed": None,
    "ds4rt_inline_mixed_by_namespace": None,
}
_WARNED_RETIRED_META_KEYS: set[str] = set()


def _retired_meta_keys(meta: Dict[str, Any]) -> List[str]:
    """Return the retired keys present in ``meta``."""

    present = []
    for key in _RETIRED_META_KEYS:
        node = meta
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                break
            node = node[part]
        else:
            present.append(key)
    return present


def _without_meta_key(meta: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Copy ``meta`` without one (possibly dotted) key; inputs stay untouched."""

    head, _, rest = key.partition(".")
    if not rest:
        return {name: value for name, value in meta.items() if name != head}
    return {**meta, head: _without_meta_key(meta[head], rest)}


def _normalize_meta(meta: Optional[Dict]) -> Dict:
    """Validate ``meta`` and warn once for every retired switch it sets."""

    if meta is None:
        return {}
    if not isinstance(meta, dict):
        raise ValueError("QuantizeConfig: `meta` must be a dictionary")
    for key in meta:
        if not isinstance(key, str):
            raise ValueError("QuantizeConfig: `meta` keys must be strings")
    for key in _retired_meta_keys(meta):
        if key in _WARNED_RETIRED_META_KEYS:
            continue
        _WARNED_RETIRED_META_KEYS.add(key)
        replacement = _RETIRED_META_KEYS[key]
        if replacement is None:
            log.warn(f"QuantizeConfig: `meta.{key}` is retired and has no effect; the feature was removed.")
        else:
            log.warn(f"QuantizeConfig: `meta.{key}` is retired and has no effect; use {replacement} instead.")
    return meta


@dataclass
class BaseQuantizeConfig(metaclass=QuantizeConfigMeta):
    # Per-method declarations, read by `allowed_quant_methods()`,
    # `supported_export_formats()`, `default_desc_act()`,
    # `uses_weight_only_lifecycle()` and `is_load_only()`. `_METHOD` is the
    # only `method` a concrete class accepts (`None`: any). `_EXPORT_FORMATS`
    # `None` reads `QUANT_METHOD_FORMAT_MAPPING[method]`.
    _METHOD: ClassVar[Optional[METHOD]] = None
    _EXPORT_FORMATS: ClassVar[Optional[Tuple[FORMAT, ...]]] = None
    _DEFAULT_DESC_ACT: ClassVar[bool] = True
    _WEIGHT_ONLY_LIFECYCLE: ClassVar[bool] = False
    _LOAD_ONLY: ClassVar[bool] = False

    # Factory coercion (`QuantizeConfig(...)`, `from_quant_config`): a foreign
    # payload `method` becomes `_METHOD` (GPTQ when `None`); a parsed `format`
    # outside a non-empty `_FACTORY_FORMATS` becomes its first entry; then the
    # class's `_FACTORY_KWARGS_NORMALIZER` runs.
    _FACTORY_FORMATS: ClassVar[Tuple[FORMAT, ...]] = ()
    _FACTORY_KWARGS_NORMALIZER: ClassVar[Optional[Callable[[Dict[str, Any]], Dict[str, Any]]]] = None

    # `to_dict()` appends these attributes, in order, to `meta`
    # (`_META_FIELDS`, after `_update_meta_payload`) and to the top level
    # (`_OUTPUT_FIELDS`, before `_update_output_payload`; `None` values are
    # dropped). `_STRIP_META_KEYS` are removed from the saved `meta`.
    _META_FIELDS: ClassVar[Tuple[str, ...]] = ()
    _OUTPUT_FIELDS: ClassVar[Tuple[str, ...]] = ()
    _STRIP_META_KEYS: ClassVar[Tuple[str, ...]] = ()

    bits: Union[int, str, GGUFBits] = field(default=4, metadata={"choices": [2, 3, 4, 5, 6, 7, 8]})

    # allow dynamic bitsize per layer, if None or some layer not set, use bits
    dynamic: Optional[Dict[str, Dict[str, Union[int, str, bool, GGUFBits]]]] = field(default=None)

    # 128 offers a good balance between inference speed, VRAM usage, and quality.
    group_size: int = field(default=128)

    desc_act: Optional[bool] = field(default=None)

    # symmetric quantization toggle (True=symmetric, False=asymmetric).
    sym: bool = field(default=True)

    true_sequential: bool = field(default=True)

    lm_head: bool = field(default=False)

    method: METHOD = field(default=METHOD.GPTQ)

    # Serialized/exported checkpoint layout. This is the authoritative post-quantization format.
    format: FORMAT = field(default=FORMAT.GPTQ)

    # Compress eligible source matrices for calibration forwards. The original
    # dense dtype is restored from the lossless NF12 representation immediately
    # before the quantizer consumes each matrix.
    auto_dtype_cast: AutoDtypeCast = field(default=AutoDtypeCast.AUTO_NF12)

    # Input quantization for selected GPTQ Linear modules. Saved weights remain
    # ordinary INT32-packed GPTQ tensors; this only selects the activation path.
    activation: Optional[Union[str, Dict[str, Any]]] = field(default=None)

    # properties that do not directly contribute to quantization or inference should be placed in meta
    meta: Optional[Dict] = field(default=None)

    # normalized to DEVICE after passing to load()
    device: Optional[Union[str, torch.device]] = field(default=None)

    telemetry: Union[TelemetryConfig, Dict[str, Any]] = field(default_factory=TelemetryConfig)

    # MSE shrink-grid search config: the `norm` exponent plus calibration-time
    # workspace budgets for the vectorized MSE and AWQ clip grids. A bare
    # number is the legacy exponent form (`mse=2.4` == `MSEConfig(norm=2.4)`).
    mse: Union[MSEConfig, Dict[str, Any], int, float] = field(
        default_factory=MSEConfig,
        metadata={"help": "MSE shrink-grid search config (norm exponent, grid/clip workspace budgets)"},
    )

    # gptq was originally designed to pack quantized weights inside INT32 dtypes
    # allowing using different dtypes used for packing quantized weights
    # affects [`qweights`, `qzeros`]
    pack_dtype: Optional[Union[str, torch.dtype]] = field(default=torch.int32)

    # packing implementation hint (`auto` = accelerator pack when available,
    # `original` = legacy CPU pack, `gpu` forces CUDA/ROCm pack, `cpu` forces block CPU pack).
    pack_impl: str = field(default="auto")

    # Enable torch.compile for the Torch kernels' dequantize/matmul paths. This is
    # a runtime-only choice: it is not stored in the checkpoint because a kernel
    # compiled by another host may be unusable on the loading host (for example a
    # dead inductor compile-worker pool). Set it to False, or export
    # `TORCHDYNAMO_DISABLE=1`, to stay on eager execution.
    compile: bool = field(
        default=True,
        metadata={"help": "Allow torch.compile for Torch kernels during inference"},
    )

    adapter: Optional[Union[Dict[str, Any], Lora]] = field(default=None)

    # controls cpu memory saving by offloading layers/modules to disk in the slow quantization process
    offload_to_disk: bool = field(
        default=True,
        metadata={"help": "Offload completed module memory to disk during quantization loop"},
    )
    offload_to_disk_path: str = field(
        default=None,
        metadata={"help": "Offload disk path. Only applicable if Offload to disk is enabled"},
    )
    _offload_temp_dir: Optional[_SharedTemporaryDirectory] = field(default=None, init=False, repr=False, compare=False)

    # Keep the per-processor log file that a quantization run writes to `logs/`.
    # Only a successful run is affected: a run that dies keeps its log either way,
    # since that is when the file is worth reading.
    keep_processor_logs: bool = field(
        default=True,
        metadata={"help": "Keep logs/<processor>_log_*.log after a successful quantization run"},
    )

    rotation: Optional[str] = field(default=None, metadata={"choices": ["hadamard", "random"]})

    # if calibration is insufficient, fallback to a simple quantization strategy
    fallback: Optional[Fallback] = field(default_factory=Fallback)

    # Callback function to filter devices for compute-intensive stages (quantization and forwarding)
    compute_device_filter: Optional[callable] = field(
        default=None,
        metadata={"help": "Callback function to filter devices for compute-intensive stages. Function signature: fn(devices: List) -> List. "
                  "Example to exclude device 0: compute_device_filter=lambda devices: [d for d in devices if d.index != 0]"}
    )

    # Device for storing calibration data during input capture
    calibration_data_device: Optional[Union[str, torch.device]] = field(
        default=None,
        metadata={"help": "Device for storing calibration data. 'balanced' = round-robin across GPUs, or specify device like 'cuda:1'."}
    )

    auto_forward_data_parallel: bool = field(
        default=True,
        metadata={"help": "When multi-gpu is detected, we may data clone modules to each gpu for data parallelism "
        "to speed up quantization forwarding. This causes extra time spent (especially for MoE layers) and vram pressure, "
        "leading in some cases to slower forwarding or vram OOM"}
    )

    # Peer-to-peer policy for multi-GPU quantization and inference. Replaces the
    # former GPTQMODEL_P2P* environment variables: `mode` ("auto"/"on"/"off"),
    # `probe`, `probe_mib`, `min_gbps`, `min_ratio`, `use_torch_replicate`.
    # `None` uses the P2PConfig defaults.
    p2p: Optional[Union[P2PConfig, Dict[str, Any]]] = field(
        default=None,
        metadata={"help": "Peer-to-peer policy for multi-GPU quantization/inference. "
                  "Pass P2PConfig(mode='auto'|'on'|'off', probe=..., min_gbps=..., min_ratio=..., "
                  "use_torch_replicate=...) or an equivalent dict. None uses the defaults."},
    )

    # Kernel, numerical-path and thread-count selection. This is a runtime-only
    # choice: it is not serialized into the checkpoint, because the kernels and
    # the host that will load the checkpoint are not the ones that quantized it.
    # ``None`` uses the KernelConfig defaults. Replaces the former
    # GPTQMODEL_* / GPTQ_TORCH_* behaviour switches.
    kernel: Optional[Union[KernelConfig, Dict[str, Any]]] = field(
        default=None,
        metadata={"help": "Kernel, numerical-path and thread-count selection. "
                  "Pass KernelConfig(...) or an equivalent dict. None uses the defaults."},
    )

    runtime: Optional[RuntimeConfig] = field(
        default=None,
        metadata={"help": "Shared quantizer, worker and host settings. Runtime-only; not serialized."},
    )

    # User-facing dense-pool strategy. The dense pool owns the serial path:
    # qkv, z, out_proj, norms, router, shared expert, and dense MLP modules.
    dense_vram_strategy: VramStrategy = field(
        default=VramStrategy.EXCLUSIVE,
        metadata={"help": "Dense pool placement strategy. The dense pool owns qkv, z, out_proj, norms, router, shared expert, and dense MLP modules."},
    )
    # Optional dense-pool device list, relative to CUDA_VISIBLE_DEVICES. In
    # BALANCED mode, model-tree calculation groups stay together, so qkv is not split.
    dense_vram_strategy_devices: Optional[List[Union[str, torch.device]]] = field(
        default=None,
        metadata={"help": "Explicit device pool for dense modules. In dense BALANCED mode, modules are assigned by calculation groups, so qkv stays co-located."},
    )
    # User-facing expert-pool strategy. Expert families are placed as whole
    # units so gate/up/down for one expert stay on the same device.
    moe_vram_strategy: VramStrategy = field(
        default=VramStrategy.EXCLUSIVE,
        metadata={"help": "MoE expert-pool placement strategy. Expert families stay co-located and can be balanced across this pool."},
    )
    # Optional expert-pool device list, relative to CUDA_VISIBLE_DEVICES.
    moe_vram_strategy_devices: Optional[List[Union[str, torch.device]]] = field(
        default=None,
        metadata={"help": "Explicit device pool for MoE expert modules. Each expert family (gate/up/down) stays on one device."},
    )

    gc_mode: GcMode = field(
        default=GcMode.INTERVAL,
        metadata={"help": "Garbage collection mode: 'interval' for regular GC or 'on_stage_end' for GC after stage end (after forward pass, quantize, layer finilization)."}
    )

    wait_for_submodule_finalizers: bool = field(
        default=False,
        metadata={"help": "Wait for all layer finalization tasks (packing, offloading to disk, etc) to complete before proceeding to next layer. May reduce vram pressure for some env."}
    )

    moe: Optional[MoEConfig] = field(
        default=None,
        metadata={"help": "Mixture-of-Experts (MoE) configuration for routing strategy and expert batching. "
                  "Requires import: from gptqmodel.quantization.config import MoEConfig, ExpertsRoutingBypass, ExpertsRoutingOverride. "
                  "Example with bypass routing (forward all data to each expert): "
                  "moe=MoEConfig(routing=ExpertsRoutingBypass()) - processes all experts in one batch (default). "
                  "moe=MoEConfig(routing=ExpertsRoutingBypass(batch_size=4)) - processes 4 modules at a time to reduce VRAM pressure. "
                  "Example with routing override (limit experts per token): "
                  "moe=MoEConfig(routing=ExpertsRoutingOverride(num_experts_per_tok=2)). "
                  "Example to forward to all experts: "
                  "moe=MoEConfig(routing=ExpertsRoutingOverride(num_experts_per_tok='all'))"}
    )

    @property
    def quant_method(self) -> METHOD:
        return self.method

    @quant_method.setter
    def quant_method(self, value: Union[str, METHOD]) -> None:
        self.method = value

    @property
    def checkpoint_format(self):
        return self.format

    @checkpoint_format.setter
    def checkpoint_format(self, value) -> None:
        self.format = value

    @property
    def model_rotation(self) -> Optional[str]:
        """Model-wide rotation fused into the weights before quantization.

        Generic pipeline code (model rotation, online Hadamard at load, fused
        norms) must read this instead of `rotation`: a method may reuse the
        `rotation` field for its own per-layer transform.
        """
        return self.rotation

    @property
    def runtime_bits(self):
        return self.bits

    @property
    def activation_mode(self) -> Optional[str]:
        return self.activation["mode"] if self.activation else None

    @property
    def activation_recipe(self) -> Optional[str]:
        if not self.activation or self.activation["mode"] != "w4a_nvfp4":
            return None
        return self.activation.get("recipe", "least_squares")

    @property
    def activation_attention_mode(self) -> Optional[str]:
        if not self.activation:
            return None
        attention = self.activation.get("attention")
        return attention["mode"] if attention else None

    @property
    def activation_attention_recipe(self) -> Optional[str]:
        if not self.activation:
            return None
        attention = self.activation.get("attention")
        if not attention or attention["mode"] != "w4a_nvfp4":
            return None
        return attention.get("recipe")

    @property
    def activation_mlp_fp8_layers(self) -> Optional[Tuple[int, ...]]:
        if not self.activation:
            return None
        mlp = self.activation.get("mlp")
        if not mlp:
            return None
        return tuple(mlp["layers"])

    @property
    def activation_global_scales(self) -> Optional[Dict[str, float]]:
        return self.activation.get("global_scales") if self.activation else None

    def __setattr__(self, name, value):
        # Wrap assignment as well as construction so later ``config.dynamic =``
        # edits receive the same mutation tracking as the initial value.
        if name == "dynamic" and value is not None and isinstance(value, dict) and not isinstance(value, _TrackedDict):
            value = _track_dynamic_value(value, None)
        super().__setattr__(name, value)

    def _resolve_checkpoint_format(self) -> FORMAT:
        self.format = _normalize_format(self.format)
        return self.format

    def supported_bit_widths(self) -> Tuple[int | float, ...]:
        """Return the integer bit widths this quantization method can realize."""

        return METHOD_SUPPORTED_BITS.get(self.method, tuple(range(1, 9)))

    def _normalize_bits_field(
        self,
        bits_value,
        checkpoint_format: FORMAT,
        *,
        field: str = "bits",
    ):
        return _normalize_quant_bits(
            bits_value,
            format_value=checkpoint_format,
            field=field,
            valid_bit_widths=self.supported_bit_widths(),
            method=self.method,
        )

    def _normalize_dynamic_layer_config(
        self,
        layer_name: str,
        layer_dict: Dict[str, Any],
        *,
        valid_bit_widths: List[int],
        checkpoint_format: FORMAT,
    ) -> None:
        _validate_dynamic_boolean_overrides(self, layer_name, layer_dict)
        _validate_dynamic_numeric_overrides(self, layer_name, layer_dict)
        for key, value in layer_dict.items():
            if key == "bits":
                normalized_bits = self._normalize_bits_field(
                    value,
                    checkpoint_format=checkpoint_format,
                    field=f"dynamic['{layer_name}'].bits",
                )
                layer_dict[key] = normalized_bits
                if quant_bits_width(normalized_bits) not in valid_bit_widths:
                    raise ValueError(
                        f"QuantizeConfig: Layer `{layer_name}` only support quantization of `{valid_bit_widths}` bits."
                    )

    def allowed_quant_methods(self) -> Tuple[METHOD, ...]:
        return tuple(METHOD) if self._METHOD is None else (self._METHOD,)

    def is_load_only(self) -> bool:
        """Whether this config may only load checkpoints, never quantize or export."""
        return self._LOAD_ONLY

    def supported_export_formats(self) -> Tuple[FORMAT, ...]:
        if self._EXPORT_FORMATS is not None:
            return self._EXPORT_FORMATS
        valid_formats = QUANT_METHOD_FORMAT_MAPPING.get(self.method, None)
        if valid_formats is None:
            raise ValueError(f"QuantizeConfig: Unsupported `method`: {self.method}")
        return tuple(valid_formats)

    def export_quant_method(self) -> METHOD:
        return _resolve_export_quant_method(resolve_quant_format(self.format, self.method), fallback_method=self.method)

    def default_desc_act(self) -> bool:
        return self._DEFAULT_DESC_ACT

    def _ensure_offload_temp_dir(self) -> None:
        if self.offload_to_disk and not self.offload_to_disk_path:
            self._offload_temp_dir = _create_temp_offload_dir()
            self.offload_to_disk_path = self._offload_temp_dir.name
            log.info(f"QuantizeConfig: offload_to_disk_path auto set to temporary dir `{self.offload_to_disk_path}`")

    def _normalize_serialization_fields(self) -> None:
        """Normalize fields that ``to_dict`` serializes with enum/dataclass assumptions.

        Concrete configs that override ``__post_init__`` without delegating to
        this base implementation must call this helper explicitly. The
        ``test_every_concrete_config_normalizes_serialized_fields`` regression
        covers that contract.
        """

        try:
            self.auto_dtype_cast = AutoDtypeCast(self.auto_dtype_cast)
        except ValueError as exc:
            raise ValueError(
                "auto_dtype_cast must be 'auto_nf12' or 'off'"
            ) from exc

        if isinstance(self.telemetry, dict):
            self.telemetry = TelemetryConfig(**self.telemetry)
        elif not isinstance(self.telemetry, TelemetryConfig):
            raise ValueError("telemetry must be a TelemetryConfig or dictionary")

        self.mse = _normalize_mse(self.mse)
        # `sym: null` is written by some third-party configs; it means "use the
        # default" rather than an unknown tri-state. Normalize before the bool
        # field validation runs.
        if self.sym is None:
            self.sym = True

    def _validate_bool_fields(self) -> None:
        """Reject non-bool values for every bool-annotated field (#4668).

        The set is derived from the dataclass annotations instead of a
        hand-maintained list: the previous list covered 8 of the 9 base bool
        fields and none of the per-backend ones, so ``bool("False")`` quietly
        became ``True`` for ``static_groups``, ``mock_quantization``,
        ``compress_statistics``, ``act_group_aware`` and the MACaQ/Paro flags,
        changing which algorithm actually ran.

        ``Optional[bool]`` fields keep ``None`` as the documented "use the
        default" value.
        """

        for field_name, optional in _bool_annotated_fields(type(self)):
            value = getattr(self, field_name, None)
            if value is None and optional:
                continue
            _require_bool_value(self.__class__.__name__, field_name, value)

    def __post_init__(self):
        self._normalize_serialization_fields()
        self._validate_bool_fields()
        self.method = _normalize_quant_method(self.method)
        format_family = self._resolve_checkpoint_format()
        self.pack_dtype = _normalize_pack_dtype(self.pack_dtype)
        self.bits = self._normalize_bits_field(self.bits, checkpoint_format=format_family)

        allowed_methods = self.allowed_quant_methods()
        if allowed_methods and self.method not in allowed_methods:
            raise ValueError(
                f"{self.__class__.__name__}: `method` must be one of {[v.value for v in allowed_methods]}."
            )

        # TODO FIXME awq compat which didn't have checkpoint_format before merging to gptqmodel
        if self.quant_method == METHOD.AWQ and self.format not in AWQ_EXPORT_FORMATS:
            log.info(f"QuantizeConfig: Auto fix `format` to `{FORMAT.GEMM}`")
            self.format = FORMAT.GEMM
            format_family = self._resolve_checkpoint_format()

        valid_formats = self.supported_export_formats()
        if format_family not in valid_formats:
            raise ValueError(
                f"{self.__class__.__name__}: unsupported export `format` `{format_family}`."
            )

        self.fallback = _normalize_fallback(self.fallback)

        valid_bit_widths = self.supported_bit_widths()
        if quant_bits_width(self.bits) not in valid_bit_widths:
            raise ValueError(
                _unsupported_bits_error(
                    quant_bits_width(self.bits),
                    valid_bit_widths,
                    method=self.method,
                )
            )

        # `None` means "inherit the run-level value", not an override, so
        # drop it before validation. A rule such as `{"krot": None}` used
        # to reach `int(None)` in the per-module clone (#5659).
        #
        # Validate the key names first: dropping the value must not hide a
        # typo, so `{"not_a_real_option": None}` still fails (#5689).
        # An explicit `None` disables GSQ or JointQ for the matched module.
        if self.dynamic is not None:
            for layer, layer_dict in self.dynamic.items():
                if isinstance(layer_dict, Mapping):
                    _validate_dynamic_layer_keys(self, layer, layer_dict)
            self.dynamic = {
                layer: (
                    {
                        key: value
                        for key, value in layer_dict.items()
                        if value is not None or QUANT_CONFIG_ARG_SYNONYMS.get(key, key) in ("gsq", "jointq")
                    }
                    if isinstance(layer_dict, dict)
                    else layer_dict
                )
                for layer, layer_dict in self.dynamic.items()
            }

        # 5/6/7-bit GPTQ only exists in the planar (split-plane) layout, which is
        # a distinct checkpoint format from the continuous gptq/gptq_v2 layouts.
        # Per-layer dynamic bit overrides count too: one 5/6/7-bit layer makes
        # the checkpoint planar.
        planar_only_bits = quant_bits_width(self.bits) in (5, 6, 7)
        if not planar_only_bits and self.dynamic is not None:
            planar_only_bits = any(
                isinstance(layer_dict, dict) and quant_bits_width(layer_dict.get("bits", self.bits)) in (5, 6, 7)
                for layer, layer_dict in self.dynamic.items()
                if not layer.startswith('-')
            )
        if (
            self.method in (METHOD.GPTQ, METHOD.ADMMQ, METHOD.OSTQUANT)
            and format_family in (FORMAT.GPTQ, FORMAT.GPTQ_V2)
            and planar_only_bits
        ):
            log.info(
                f"QuantizeConfig: 5/6/7-bit layers use the planar layout; auto fix `format` to `{FORMAT.GPTQ_P}`."
            )
            self.format = FORMAT.GPTQ_P
            format_family = self._resolve_checkpoint_format()

        if self.dynamic is not None:
            self.dynamic = {
                **{k: v for k, v in self.dynamic.items() if k.startswith('-')},
                **{k: v for k, v in self.dynamic.items() if not k.startswith('-')},
            }

            for layer, layer_dict in self.dynamic.items():
                _validate_dynamic_layer_keys(self, layer, layer_dict)
                _validate_dynamic_smoothers(self, layer, layer_dict)
                _validate_dynamic_applied_options(self, layer, layer_dict)
                self._normalize_dynamic_layer_config(
                    layer,
                    layer_dict,
                    valid_bit_widths=valid_bit_widths,
                    checkpoint_format=format_family,
                )

        self.group_size = _validate_group_size(self.__class__.__name__, self.group_size)
        if self.group_size != -1 and self.group_size <= 0:
            raise ValueError(_resolve_dynamic_group_size_error())

        if self.desc_act is None:
            self.desc_act = self.default_desc_act()
        elif not isinstance(self.desc_act, bool):
            raise TypeError(
                f"{self.__class__.__name__}: `desc_act` must be a bool or None, "
                f"got {type(self.desc_act).__name__} ({self.desc_act!r})."
            )

        if self.activation is not None:
            activation = ActivationConfig.from_value(self.activation)
            if (self.method != METHOD.GPTQ or format_family not in (FORMAT.GPTQ, FORMAT.GPTQ_V2)
                    or self.bits != 4 or self.group_size != 128 or not self.sym
                    or self.desc_act or self.pack_dtype != torch.int32 or self.lm_head):
                raise ValueError(
                    "QuantizeConfig: W4A activation stream requires GPTQ INT4, symmetric group_size=128, "
                    "desc_act=False, INT32 packing, GPTQ/GPTQ_V2 format, and lm_head=False."
                )
            for layer, override in (self.dynamic or {}).items():
                if override is False:
                    continue
                if isinstance(override, dict) and any(key in override for key in ("bits", "sym", "group_size", "desc_act")):
                    raise ValueError(f"QuantizeConfig: W4A activation stream does not support weight-layout override `{layer}`.")
            self.activation = activation.to_dict()

        self.meta = _normalize_meta(self.meta)

        self.adapter = normalize_adapter(self.adapter)

        # A rotated model is only loadable and only correct on the GPTQ
        # layouts; reject the option before any run starts (issue #4666).
        validate_rotation_format(self)

        # A smoother is persisted by every config but applied by few. Refuse the
        # request where the quantizer would silently ignore it (issue #5302).
        validate_smoother_support(self)
        validate_applied_options(self)

        # Rotation fuses orthogonal transforms into the weights and requires
        # materialized tensors; meta-device/shell loading cannot be used.
        if self.model_rotation and self.offload_to_disk:
            log.warn(f"{self.__class__.__name__}: `rotation` is incompatible with `offload_to_disk`; disabling disk offload.")
            self.offload_to_disk = False

        self._ensure_offload_temp_dir()

        self.dense_vram_strategy = _normalize_dense_vram_strategy(self.dense_vram_strategy)
        self.dense_vram_strategy_devices = _normalize_strategy_devices(
            self.dense_vram_strategy_devices,
            field_name="dense_vram_strategy_devices",
        )
        self.moe_vram_strategy = _normalize_moe_vram_strategy(self.moe_vram_strategy)
        self.moe_vram_strategy_devices = _normalize_strategy_devices(
            self.moe_vram_strategy_devices,
            field_name="moe_vram_strategy_devices",
        )
        self.gc_mode = _normalize_gc_mode(self.gc_mode)
        self.moe = _normalize_moe_config(self.moe)
        self.p2p = _normalize_p2p_config(self.p2p)
        self.kernel = _normalize_kernel_config(self.kernel)
        self._normalize_runtime_config()

        # Normalize calibration_data_device to canonical form if it's a specific device (not "balanced")
        if self.calibration_data_device is not None:
            if isinstance(self.calibration_data_device, str):
                if self.calibration_data_device.lower() == "balanced":
                    self.calibration_data_device = "balanced"
                else:
                    # Import here to avoid circular import
                    from ..utils.looper_helpers import _canonical_device
                    self.calibration_data_device = _canonical_device(torch.device(self.calibration_data_device))
            elif isinstance(self.calibration_data_device, torch.device):
                # Also normalize when passed as torch.device object
                from ..utils.looper_helpers import _canonical_device
                self.calibration_data_device = _canonical_device(self.calibration_data_device)

    def extension_set(self, key: str, value: Any):
        if self.adapter is None:
            self.adapter = {}
        self.adapter[key.lower()] = value

    def extension_get(self, key: str) -> Any:
        return self.adapter.get(key.lower()) if self.adapter else None

    def meta_set(self, key: str, value: Any):
        self.meta[key] = value

    def meta_get(self, key: str) -> Any:
        return self.meta.get(key)

    def dynamic_get(
        self,
        layer_name: str,
        key: str = None,
        default: Union[int, bool, float] = None,
        sub_key: str = None,
    ) -> Union[Dict, int, bool, float]:
        return dynamic_get(self.dynamic, layer_name, key, default, sub_key)

    def has_dynamic_exclusions(self) -> bool:
        """Return True when a `-:` rule leaves at least one module unquantized."""

        return any(
            isinstance(pattern, str) and pattern.startswith("-:")
            for pattern in (self.dynamic or ())
        )

    def external_module_inclusions(self) -> Optional[Tuple[str, ...]]:
        """Return Optimum's `modules_in_block_to_quantize` inclusion list.

        `None` means the checkpoint did not declare one and every module in the
        model tree is eligible.  A non-empty tuple restricts quantization to
        modules whose block-relative name ends with one of the entries.
        """

        inclusions = getattr(self, "_external_module_inclusions", None)
        return tuple(inclusions) if inclusions else None

    def resolve_module_config(self, module_name: str) -> ResolvedModuleConfig:
        """Snapshot the resolved dynamic rule for one quantizable module."""
        return resolve_module_config_snapshot(self, module_name)

    def meta_set_versionable(self, key: str, value: List[str]):
        self.meta_set(key, value)

    def meta_get_versionable(self, key: str) -> List[Tuple[str, str]]:
        values = self.meta_get(key)
        if values is None:
            return []
        if not isinstance(values, list):
            values = [values]
        result = []
        for val in values:
            if not isinstance(val, str):
                continue
            parts = val.split(":")
            if len(parts) >= 2:
                result.append((parts[0].lower(), parts[1].lower()))
        return result

    def legacy_int3_qzeros_producer(self) -> Optional[str]:
        """Return the GPT-QModel version that wrote pre-7.0 INT3 v1 qzeros.

        ``meta.quantizer`` records ``producer:version`` tags. Only a
        ``gptqmodel`` tag below
        :data:`FIRST_VERSION_WITH_CANONICAL_INT3_QZEROS` identifies a
        checkpoint whose INT3 qzeros were saved with the swapped per-word
        constants (#6375). Third-party checkpoints (AutoGPTQ, llm-compressor,
        absent meta) and GPT-QModel >= 7.0 checkpoints return ``None`` and
        keep the canonical v1 layout.

        Optimum appends the version of the library doing the loading to the
        producer list, so several ``gptqmodel`` tags can be present. The
        oldest one wins: a checkpoint written by 6.0.3 is still legacy even
        when a 7.x loader records its own tag.
        """

        legacy_version = None
        legacy_parsed = None
        canonical = version.parse(FIRST_VERSION_WITH_CANONICAL_INT3_QZEROS)
        for producer, producer_version in self.meta_get_versionable(META_FIELD_QUANTIZER):
            if producer != META_QUANTIZER_GPTQMODEL:
                continue
            try:
                parsed = version.parse(producer_version)
            except version.InvalidVersion:
                continue
            if parsed < canonical and (legacy_parsed is None or parsed < legacy_parsed):
                legacy_version = producer_version
                legacy_parsed = parsed
        return legacy_version

    def is_quantized_by_gptaq(self) -> bool:
        result = self.meta_get_versionable(META_FIELD_QUANTIZER)
        if len(result) > 0:
            for producer, _version in result:
                if producer == META_QUANTIZER_GPTQMODEL:
                    return version.parse(_version) >= version.parse(MIN_VERSION_WITH_V2)
        return False

    def is_quantized_by_foem(self) -> bool:
        result = self.meta_get_versionable(META_FIELD_QUANTIZER)
        if len(result) > 0:
            for producer, _version in result:
                if producer == META_QUANTIZER_GPTQMODEL:
                    return version.parse(_version) >= version.parse(MIN_VERSION_WITH_V2)
        return False

    def is_quantized_by_moequant(self) -> bool:
        """Whether this config carries MoEQuant calibration provenance."""

        return getattr(self, "moequant", None) is not None

    def extract_adapter_rank_patterns(
        self,
        module_ranks: Optional[Mapping[str, int]] = None,
    ) -> Dict[str, int]:
        """Return one exact `rank_pattern` entry per trained module rank.

        `dynamic` resolves first-match per module, while PEFT applies every
        `rank_pattern` key independently with `(.*\\.)?(pattern)$`. Copying a
        `dynamic` rule verbatim therefore does not reproduce the rank a module
        was trained with: an earlier rule without an adapter override can
        shadow it, and a prefix rule such as `model\\.layers\\.1\\.` matches no
        module name at all.

        The trained rank is the authoritative value, so the caller passes the
        ranks it actually produced (`Lora.rank` of each EoRA result). Each one
        is verified against `dynamic_get`, the lookup the quantizer used, and
        emitted as one escaped exact pattern. Exact keys cannot shadow or
        prefix-match each other, so declaration order no longer changes the
        result. A module trained at the adapter base rank needs no entry.
        """

        if not self.dynamic or not self.adapter:
            return {}

        base_rank = getattr(self.adapter, "rank", None)
        if isinstance(base_rank, bool) or not isinstance(base_rank, int) or base_rank <= 0:
            raise ValueError(
                f"QuantizeConfig: adapter base rank must be a positive integer to "
                f"export rank patterns, actual = `{base_rank}`."
            )
        has_adapter_rank_rule = any(
            isinstance(overrides, Mapping)
            and isinstance(overrides.get("adapter"), Mapping)
            and isinstance(overrides["adapter"].get("rank"), int)
            for overrides in self.dynamic.values()
        )
        if not has_adapter_rank_rule:
            return {}

        if not module_ranks:
            raise ValueError(
                "QuantizeConfig: `dynamic` declares adapter ranks, but "
                "`extract_adapter_rank_patterns` needs the ranks that were "
                "actually trained; pass `module_ranks`."
            )

        adapter_rank_patterns: Dict[str, int] = {}
        for name, rank in module_ranks.items():
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "QuantizeConfig: adapter rank pattern module name must be a "
                    f"non-empty string, actual = `{name}`."
                )
            if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
                raise ValueError(
                    f"QuantizeConfig: trained adapter rank for `{name}` must be a "
                    f"positive integer, actual = `{rank}`."
                )
            resolved = self.dynamic_get(
                name, key="adapter", sub_key="rank", default=base_rank,
            )
            if resolved is False:
                raise ValueError(
                    f"QuantizeConfig: `{name}` has an EoRA adapter but `dynamic` "
                    "excludes it from quantization; the exported rank_pattern "
                    "cannot describe it."
                )
            if resolved != rank:
                raise ValueError(
                    f"QuantizeConfig: trained adapter rank for `{name}` is `{rank}` "
                    f"but `dynamic` now resolves `{resolved}`; refusing to export a "
                    "rank_pattern that PEFT would apply differently."
                )
            if rank != base_rank:
                adapter_rank_patterns[_exact_rank_pattern(name)] = rank

        return adapter_rank_patterns

    def save_pretrained(self, save_dir: str, **kwargs):
        with open(join(save_dir, QUANT_CONFIG_FILENAME), "w", encoding="utf-8") as f:
            payload = self.to_dict()
            json_str = json.dumps(payload, indent=2)
            log.info(f"Saved Quantize Config: \n{json_str}")
            f.write(json_str)

    @classmethod
    def from_quant_config(cls, quantize_cfg, format: str = None):
        valid_formats = set(FORMAT)
        format_auto_inferred = False
        checkpoint_format_hint = quantize_cfg.get(FORMAT_FIELD_CHECKPOINT) if isinstance(quantize_cfg, dict) else None
        serialized_format = quantize_cfg.get(FORMAT_FIELD_CODE) if isinstance(quantize_cfg, dict) else None
        if format:
            if _looks_like_fp8_fmt(format):
                format = _normalize_fp8_fmt(format)
            elif _looks_like_bitsandbytes_format(format):
                format = _normalize_bitsandbytes_format(format)
            else:
                format = _normalize_format(format)
                if format not in valid_formats:
                    raise ValueError(f"QuantizeConfig: Unknown quantization checkpoint format: {format}.")
            if checkpoint_format_hint is not None or serialized_format is not None:
                raise ValueError("QuantizeConfig: Conflicting quantization format passed in manually and also exists in model config.")
        elif checkpoint_format_hint is None and serialized_format is None:
            format_auto_inferred = True

        field_names = _known_quantize_config_field_names()
        # `quant_method` is a deprecated alias for the canonical `method`
        # field. When both are present the canonical value wins: an RTN
        # checkpoint exported as AWQ writes `method: gptq` with
        # `quant_method: awq`, and the alias must not switch the quantizer.
        canonical_method_present = any(
            isinstance(key, str) and key.lower() == METHOD_FIELD_CODE
            for key in quantize_cfg
        )
        # `zero_point` is AutoAWQ's negated spelling of `sym`. GPT-QModel
        # checkpoints also write the canonical `sym` (symmetric AWQ still
        # stores midpoint zero points), so an explicit `sym` is authoritative
        # regardless of key order. `config.json` is serialized with
        # `sort_keys=True`, which puts `sym` before `zero_point` (#6168).
        explicit_sym = any(
            isinstance(key, str) and key.lower() == SYMMETRIC_FIELD_CODE
            for key in quantize_cfg
        )

        normalized = {
            METHOD_FIELD_CODE: METHOD.GPTQ,
            FORMAT_FIELD_CODE: format if format else FORMAT.GPTQ,
        }
        format_field_present = format is not None
        legacy_checkpoint_format = None
        external_exclusions: List[str] = []
        external_inclusions: Optional[List[str]] = None

        for key, val in quantize_cfg.items():
            key = key.lower()
            source_key = key

            if key == FORMAT_FIELD_COMPAT_MARLIN:
                # Accept the `false` value that AutoGPTQ and hugging-quants
                # checkpoints persist; only the removed `true` layout is an
                # error.
                if _is_truthy_compat_flag(val):
                    raise ValueError(
                        "QuantizeConfig: `is_marlin_format: true` is no longer supported. Replace it with an explicit `format` field."
                    )
                continue

            if key == FORMAT_FIELD_CHECKPOINT:
                if _looks_like_fp8_fmt(val):
                    legacy_checkpoint_format = _normalize_fp8_fmt(val)
                elif _looks_like_bitsandbytes_format(val):
                    legacy_checkpoint_format = _normalize_bitsandbytes_format(val)
                else:
                    try:
                        legacy_checkpoint_format = _normalize_gguf_public_format(val)
                    except ValueError:
                        legacy_checkpoint_format = None
                    if legacy_checkpoint_format is None:
                        legacy_checkpoint_format = _normalize_format(val)
                if legacy_checkpoint_format is not None:
                    checkpoint_format_hint = legacy_checkpoint_format
                continue

            if key == MACAQ_ROTATION_FIELD:
                # MACaQ's per-layer transform lives under its own key so the
                # shared model-wide `rotation` stays null (#4225).
                normalized[MACAQ_ROTATION_FIELD] = val
                continue

            if key in _EXTERNAL_EXCLUSION_KEYS:
                external_exclusions.extend(_external_string_list(val))
                if key == "ignore":
                    # Not a config field; the derived `-:` rules carry it.
                    continue
            if key == _EXTERNAL_INCLUSION_KEY:
                external_inclusions = _external_string_list(val)
                continue

            if key in QUANT_CONFIG_ARG_SYNONYMS and QUANT_CONFIG_ARG_SYNONYMS[key] in field_names:
                key = QUANT_CONFIG_ARG_SYNONYMS[key]
            elif key in QUANT_CONFIG_ARG_SYNONYMS_NEGATED and QUANT_CONFIG_ARG_SYNONYMS_NEGATED[key] in field_names:
                key = QUANT_CONFIG_ARG_SYNONYMS_NEGATED[key]
                if key == SYMMETRIC_FIELD_CODE and explicit_sym:
                    continue
                val = not bool(val)

            if key == METHOD_FIELD_CODE:
                if source_key == QUANT_METHOD_FIELD and canonical_method_present:
                    continue
                if isinstance(val, str) and val.lower() == FORMAT.MARLIN:
                    normalized[FORMAT_FIELD_CODE] = FORMAT.MARLIN
                elif isinstance(val, str) and val.lower() == FORMAT.BITBLAS:
                    normalized[FORMAT_FIELD_CODE] = FORMAT.BITBLAS
                else:
                    normalized[METHOD_FIELD_CODE] = _normalize_quant_method(val)
            elif key == FORMAT_FIELD_CODE:
                format_field_present = True
                serialized_format_hint = None
                try:
                    serialized_format_hint = resolve_quant_format(
                        val,
                        normalized.get(METHOD_FIELD_CODE),
                    )
                except ValueError:
                    serialized_format_hint = None

                format_hint = format or legacy_checkpoint_format or checkpoint_format_hint
                if format_hint is not None:
                    try:
                        format_hint = resolve_quant_format(
                            format_hint,
                            normalized.get(METHOD_FIELD_CODE),
                        )
                    except ValueError:
                        format_hint = None
                if serialized_format_hint in {FORMAT.GGUF, FORMAT.FP8, FORMAT.BITSANDBYTES} or format_hint in {
                    FORMAT.GGUF,
                    FORMAT.FP8,
                    FORMAT.BITSANDBYTES,
                }:
                    normalized[key] = val
                else:
                    normalized[key] = _normalize_format(val)
            elif key in field_names:
                normalized[key] = val
            else:
                log.info(f"QuantizeConfig: Ignoring unknown parameter in the quantization configuration: {key}.")

        if not format_field_present and legacy_checkpoint_format is not None:
            normalized[FORMAT_FIELD_CODE] = legacy_checkpoint_format

        if quantize_cfg.get(AWQ_PACKING_BACKEND_FIELD) == "llm-awq":
            normalized[METHOD_FIELD_CODE] = METHOD.AWQ
            normalized[FORMAT_FIELD_CODE] = FORMAT.LLM_AWQ
            normalized[PACK_DTYPE_FIELD] = torch.int16
            log.info("Detected llm-awq quantization format; FORMAT automatically set to FORMAT.LLM_AWQ.")

        # AutoAWQ's GEMV_FAST layout is always int16-packed and every
        # GEMV_FAST kernel declares that width. The HF bridge defaults it the
        # same way; without this the checkpoint fails kernel selection before
        # any weight is read (#6181).
        if (
            normalized.get(PACK_DTYPE_FIELD) is None
            and normalized.get(METHOD_FIELD_CODE) == METHOD.AWQ
            and resolve_quant_format(
                normalized.get(FORMAT_FIELD_CODE),
                normalized.get(METHOD_FIELD_CODE),
            ) == FORMAT.GEMV_FAST
        ):
            normalized[PACK_DTYPE_FIELD] = torch.int16
            log.info(
                "Detected AutoAWQ GEMV_FAST quantization format; "
                "PACK_DTYPE automatically set to torch.int16."
            )

        meta_payload = normalized.get(META_FIELD)
        normalized = _lift_serialized_meta_fields(normalized)

        # GPTQModel 5.4.x wrote `meta.gptaq` as a boolean and kept the
        # coefficient/device in sibling keys that have no config field of their
        # own. Fold that legacy shape into the object form so the checkpoint
        # keeps its measured settings instead of silently falling back to the
        # defaults. A top-level boolean is accepted for the same reason.
        legacy_meta = meta_payload if isinstance(meta_payload, dict) else {}
        if isinstance(normalized.get("gptaq"), bool):
            normalized["gptaq"] = _normalize_gptaq(
                normalized["gptaq"],
                legacy_alpha=legacy_meta.get(META_FIELD_GPTAQ_ALPHA),
                legacy_device=legacy_meta.get(META_FIELD_GPTAQ_MEMORY_DEVICE),
            )
        if isinstance(normalized.get("foem"), bool):
            normalized["foem"] = _normalize_foem(normalized["foem"])
        if isinstance(normalized.get("g2ptq"), bool):
            normalized["g2ptq"] = _normalize_g2ptq(normalized["g2ptq"])
        if isinstance(normalized.get("jointq"), bool):
            normalized["jointq"] = _normalize_jointq(normalized["jointq"])

        # `format` defaults to GPTQ above for legacy payloads. Weight-only
        # methods have their own defaults, and forcing FORMAT.GPTQ would make
        # e.g. a `method="gguf"` payload fail format validation instead of
        # being normalized to its natural subtype.
        effective_method = normalized.get(METHOD_FIELD_CODE)
        weight_only_method = _peek_weight_only_method(normalized.get("weight_only"))
        if weight_only_method == WeightOnlyMethod.GGUF:
            effective_method = METHOD.GGUF
        elif weight_only_method == WeightOnlyMethod.FP8:
            effective_method = METHOD.FP8
        elif weight_only_method == WeightOnlyMethod.BITSANDBYTES:
            effective_method = METHOD.BITSANDBYTES
        if format_auto_inferred and effective_method in {
            METHOD.GGUF,
            METHOD.FP8,
            METHOD.BITSANDBYTES,
        }:
            normalized[FORMAT_FIELD_CODE] = None

        target_cls = cls if cls not in {BaseQuantizeConfig, QuantizeConfig} else _resolve_quantize_config_class(normalized)
        normalized = _drop_unapplied_smoothers(normalized, target_cls)
        normalized = _drop_unapplied_options(normalized, target_cls)
        normalized = _normalize_quantize_config_payload_for_target_cls(target_cls, normalized)

        if format_auto_inferred:
            log.info(
                f"QuantizeConfig: `{FORMAT_FIELD_CODE}` is missing from the quantization configuration and is automatically inferred to {normalized[FORMAT_FIELD_CODE]}"
            )

        resolved_format_family = resolve_quant_format(
            normalized[FORMAT_FIELD_CODE],
            normalized.get(METHOD_FIELD_CODE),
        )
        if resolved_format_family in {FORMAT.BITBLAS, FORMAT.BITSANDBYTES}:
            normalized["desc_act"] = False

        if "sym" not in normalized and not issubclass(target_cls, (GGUFConfig, FP8Config, BitsAndBytesConfig, EXL3Config)):
            log.warn(
                "QuantizeConfig: config does not contain `sym` (symmetric quantization). This may result in silent errors. Defaulting to `sym=True`."
            )
        config = target_cls(**_filter_quantize_config_payload_for_target_cls(target_cls, normalized))
        _apply_external_checkpoint_module_filters(
            config,
            external_exclusions,
            external_inclusions,
        )
        return config

    @classmethod
    def from_pretrained(cls, save_dir: str, **kwargs):
        format = kwargs.pop("format", None)
        subfolder = kwargs.pop("subfolder", None)
        # The quantize config may live in a repo subfolder while the caller
        # passes the repository root, so resolve it the same way the config,
        # the weights, and the adapter manifest are resolved.
        checkpoint_dir = resolve_checkpoint_subfolder(save_dir, subfolder)

        transformers_config = False
        resolved_config_file = None
        resolved_config_filename = None
        for quantize_config_filename in QUANT_CONFIG_FILENAME_COMPAT:
            candidate = join(checkpoint_dir, quantize_config_filename)
            if os.path.exists(candidate):
                resolved_config_file = candidate
                resolved_config_filename = quantize_config_filename
                if quantize_config_filename == "config.json":
                    transformers_config = True
                break

        if resolved_config_file is None:
            raise ValueError(
                f"QuantizeConfig: No quantize_config.json, quant_config.json or config.json file was found in {checkpoint_dir}."
            )

        with open(resolved_config_file, "r", encoding="utf-8") as f:
            args_from_json = json.load(f)
            if transformers_config:
                args_from_json = args_from_json["quantization_config"]
            config = cls.from_quant_config(args_from_json, format)
            # The sidecar wins the lookup above, but older writers can leave a
            # `-:` exclusion only in `config.json`; never drop either decision.
            _reconcile_checkpoint_dynamic_exclusions(
                config,
                checkpoint_dir,
                resolved_config_filename,
            )
            if config.adapter is not None and config.adapter.path not in (None, ""):
                config.adapter._gptqmodel_checkpoint_source = (
                    os.path.abspath(checkpoint_dir), config.adapter.path,
                )
            return config

    def _update_meta_payload(self, meta_payload: Dict[str, Any]) -> None:
        return None

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        return None

    def to_dict(self):
        smooth = _serialize_smooth_method(self.fallback.smooth if self.fallback is not None else None)

        meta_payload = dict(self.meta) if self.meta else {}
        for key in _retired_meta_keys(meta_payload):
            meta_payload = _without_meta_key(meta_payload, key)
        if self.moe:
            meta_payload["moe"] = self.moe.to_dict()

        if self.fallback is None:
            meta_payload["fallback"] = None
        else:
            meta_payload["fallback"] = {
                "strategy": (
                    self.fallback.strategy.value
                    if isinstance(self.fallback.strategy, FallbackStrategy)
                    else self.fallback.strategy
                ),
                "threshold": self.fallback.threshold,
                "smooth": smooth,
            }

        meta_payload["offload_to_disk"] = self.offload_to_disk
        meta_payload["telemetry"] = asdict(self.telemetry)
        meta_payload["p2p"] = self.p2p.to_dict() if self.p2p is not None else None
        # ``offload_to_disk_path`` is a local scratch directory chosen for this
        # process (often an auto-created ``/tmp/gptqmodel_*``). Publishing it in
        # a checkpoint makes the artifact machine-specific and leaks the
        # quantizer's temporary path; a loader must choose its own directory.
        meta_payload["pack_impl"] = self.pack_impl
        meta_payload["gc_mode"] = self.gc_mode.value if isinstance(self.gc_mode, GcMode) else self.gc_mode
        meta_payload["wait_for_submodule_finalizers"] = self.wait_for_submodule_finalizers
        meta_payload["auto_forward_data_parallel"] = self.auto_forward_data_parallel
        # Calibration ordering is a real config field. Without it a serialized
        # payload reloads with the class default (`True`), silently changing
        # quantization order; the writer records the same key in `meta`.
        meta_payload[META_FIELD_TRUE_SEQUENTIAL] = self.true_sequential
        meta_payload["dense_vram_strategy"] = (
            self.dense_vram_strategy.value
            if isinstance(self.dense_vram_strategy, VramStrategy)
            else self.dense_vram_strategy
        )
        meta_payload["dense_vram_strategy_devices"] = self.dense_vram_strategy_devices
        meta_payload["moe_vram_strategy"] = (
            self.moe_vram_strategy.value
            if isinstance(self.moe_vram_strategy, VramStrategy)
            else self.moe_vram_strategy
        )
        meta_payload["moe_vram_strategy_devices"] = self.moe_vram_strategy_devices
        self._update_meta_payload(meta_payload)
        _write_declared_fields(self, meta_payload, self._META_FIELDS)

        out = {
            "bits": serialize_quant_bits(self.bits),
            "dynamic": self.dynamic,
            "group_size": self.group_size,
            "desc_act": self.desc_act,
            "lm_head": self.lm_head,
            "activation": self.activation,
            "auto_dtype_cast": self.auto_dtype_cast.value,
            METHOD_FIELD_CODE: self.method,
            QUANT_METHOD_FIELD: _serialize_export_quant_method(
                self.export_quant_method(),
                quantize_config=self,
            ),
            FORMAT_FIELD_CODE: self.format,
            FORMAT_FIELD_CHECKPOINT: self.format,
            PACK_DTYPE_FIELD: str(self.pack_dtype).split(".")[-1],
            # The shared key is model-wide rotation only. Methods that reuse
            # `rotation` for their own per-layer transform override
            # `model_rotation` (MacaqConfig) and serialise it separately.
            "rotation": resolve_model_rotation(self),
            META_FIELD: meta_payload,
        }
        _write_declared_fields(self, out, self._OUTPUT_FIELDS)
        self._update_output_payload(out)

        dynamic = out["dynamic"]
        if dynamic:
            dynamic = copy.deepcopy(dynamic)
            for layer_name, overrides in dynamic.items():
                if not isinstance(overrides, Mapping):
                    continue
                # Refuse to write a checkpoint the loader would reject (#4668,
                # #5206): a dynamic key that no config owns used to be saved
                # silently and only failed on the next `GPTQModel.load()`.
                _validate_dynamic_layer_keys(self, layer_name, overrides)
                overrides.pop("adapter", None)
                # No-op keys written by older tools must not propagate.
                overrides.pop("scale_search", None)
                for key, value in overrides.items():
                    if key == "bits":
                        overrides[key] = serialize_quant_bits(value)
                    else:
                        overrides[key] = _serialize_dynamic_override_value(value)
            out["dynamic"] = dynamic

        out = {k: v for k, v in out.items() if v is not None and (v not in [None, {}])}
        dict_scale_dtype_to_str(out)
        meta_payload = out.get(META_FIELD)
        if self._STRIP_META_KEYS and isinstance(meta_payload, dict):
            for key in self._STRIP_META_KEYS:
                meta_payload.pop(key, None)
            if not meta_payload:
                out.pop(META_FIELD, None)
        return out

    def calculate_bits_per_weight(self):
        bit_width = quant_bits_width(self.bits)
        if self.group_size != -1:
            per_group_bits = self.group_size * bit_width
            per_group_bits += 16
            per_group_bits += bit_width
            per_group_bits += 4
            bpw = per_group_bits / self.group_size
            bpw += 0.1
        else:
            bpw = bit_width
        log.info(f"Estimated Quantization BPW (bits per weight): {bpw} bpw, based on [bits: {self.bits}, group_size: {self.group_size}]")

    def moe_routing_override(self, num_experts: int) -> Union[int, None]:
        if self.moe is None:
            return None
        return self.moe.routing_override(num_experts)

    def moe_routing_bypass(self) -> bool:
        if self.moe is None:
            return False
        return self.moe.routing_bypass()

    def uses_weight_only_lifecycle(self) -> bool:
        return self._WEIGHT_ONLY_LIFECYCLE

    def requires_calibration_dataset(self) -> bool:
        return not self.uses_weight_only_lifecycle()

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {"compile": self.compile, "kernel": resolve_kernel_config(self)}

    def _normalize_runtime_config(self) -> None:
        if self.runtime is not None:
            if not isinstance(self.runtime, RuntimeConfig):
                raise TypeError("runtime must be a RuntimeConfig or None")
            if self.kernel is not None:
                raise ValueError("runtime= and legacy kernel= cannot be supplied together")


@dataclass
class PreProcessorConfig(BaseQuantizeConfig):
    preprocessors: Optional[List[Union[BasePreProcessorConfig, Dict[str, Any], str]]] = field(default_factory=list)
    smoother: Optional[Union[SmootherConfig, SmoothMethod, Dict[str, Any], str]] = field(default=None)
    # Backward-compatible alias. New code should use `smoother`.
    smooth: Optional[Union[SmoothMethod, Dict[str, Any], str]] = field(default=None, repr=False)

    def _normalize_preprocessor_state(self) -> None:
        self.preprocessors = _normalize_preprocessors(self.preprocessors)

        smoother_payload = self.smoother if self.smoother is not None else self.smooth
        self.smoother = _normalize_smoother_config(smoother_payload)

        if self.smoother is None:
            for preprocessor in self.preprocessors:
                if isinstance(preprocessor, SmootherConfig):
                    self.smoother = preprocessor
                    break

        non_smoother_preprocessors = [
            preprocessor for preprocessor in self.preprocessors if not isinstance(preprocessor, SmootherConfig)
        ]
        if self.smoother is not None:
            non_smoother_preprocessors.append(self.smoother)
        self.preprocessors = non_smoother_preprocessors
        _validate_unique_preprocessors(self.preprocessors)
        self.smooth = self.resolve_smooth_method()

    def __post_init__(self):
        self._normalize_preprocessor_state()
        super().__post_init__()

    def resolve_smooth_method(self) -> Optional[SmoothMethod]:
        if self.smoother is None:
            return None
        return self.smoother.smooth

    def _update_meta_payload(self, meta_payload: Dict[str, Any]) -> None:
        if self.preprocessors:
            meta_payload["preprocessors"] = [preprocessor.to_dict() for preprocessor in self.preprocessors]


@dataclass
class QuantizeConfig(BaseQuantizeConfig, metaclass=QuantizeConfigMeta):
    """Backward-compatible quantization config factory.

    Direct construction dispatches to a concrete method-specific config class.
    """


@dataclass
class GSQConfig:
    """Optional Gumbel-Softmax refinement of an existing scalar GPTQ grid."""

    enabled: bool = False
    steps: int = 100
    candidates: int = 33
    seed: int = 7
    learning_rate: float = 0.1
    temperature_start: float = 1.0
    temperature_end: float = 0.1
    max_candidate_bytes: int = 64 * 1024**2
    learn_scales: bool = False
    modules: Optional[Tuple[str, ...]] = None

    def __post_init__(self):
        if not isinstance(self.enabled, bool) or not isinstance(self.learn_scales, bool):
            raise TypeError("GSQConfig: enabled and learn_scales must be boolean")
        for name, minimum in (("steps", 1), ("candidates", 2), ("seed", 0), ("max_candidate_bytes", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"GSQConfig: {name} must be an integer >= {minimum}")
        for name in ("learning_rate", "temperature_start", "temperature_end"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"GSQConfig: {name} must be finite and positive")
        if self.modules is not None:
            if not isinstance(self.modules, (tuple, list)) or not self.modules:
                raise ValueError("GSQConfig: modules must be a nonempty sequence of regular expressions")
            for pattern in self.modules:
                if not isinstance(pattern, str) or not pattern:
                    raise ValueError("GSQConfig: module patterns must be nonempty strings")
                pcre.compile(pattern)
            self.modules = tuple(self.modules)


def normalize_gsq_config(value) -> Optional[GSQConfig]:
    if value is None:
        return None
    if isinstance(value, dict):
        return GSQConfig(**value)
    if not isinstance(value, GSQConfig):
        raise TypeError("gsq must be a GSQConfig, dictionary or None")
    value.__post_init__()
    return value


@dataclass
class GPTQConfig(PreProcessorConfig):
    damp_percent: Optional[float] = field(default=None)
    damp_auto_increment: Optional[float] = field(default=None)
    act_group_aware: Optional[bool] = field(default=None)
    static_groups: bool = field(default=False)
    gptaq: Optional[GPTAQConfig] = field(default=None)
    foem: Optional[FOEMConfig] = field(default=None)
    g2ptq: Optional[G2PTQConfig] = field(default=None)
    jointq: Optional[JointQConfig] = field(default=None)
    moequant: Optional[MoEQuantConfig] = field(default=None)
    gsq: Optional[GSQConfig] = field(default=None)
    gsq_training: Optional[GSQTrainingConfig] = field(default=None)
    mock_quantization: bool = field(
        default=False,
        metadata={"help": "Skip heavy computations for fast model loading validation"},
    )
    hessian: Optional[HessianConfig] = field(default_factory=HessianConfig)

    _METHOD = METHOD.GPTQ
    _EXPORT_FORMATS = GPTQ_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False

    def __post_init__(self):
        desc_act_user_value = self.desc_act
        act_group_aware_user_value = self.act_group_aware
        super().__post_init__()

        if self.damp_percent is None:
            self.damp_percent = _default_damp_percent(self.method)
        if self.damp_auto_increment is None:
            self.damp_auto_increment = _default_damp_auto_increment(self.method)
        if not (0 < self.damp_percent < 1):
            raise ValueError("QuantizeConfig: `damp_percent` must between 0 and 1.")
        self.damp_auto_increment = _validate_finite_float(
            "QuantizeConfig",
            "damp_auto_increment",
            self.damp_auto_increment,
            minimum=0.0,
        )

        self.hessian = _normalize_hessian(self.hessian)
        self.gptaq = _normalize_gptaq(self.gptaq)
        self.foem = _normalize_foem(self.foem)
        self.g2ptq = _normalize_g2ptq(self.g2ptq)
        self.jointq = _normalize_jointq(self.jointq)
        self.moequant = _normalize_moequant(self.moequant)
        self.gsq = normalize_gsq_config(self.gsq)
        if isinstance(self.gsq_training, dict):
            self.gsq_training = GSQTrainingConfig(**self.gsq_training)
        elif self.gsq_training is not None and not isinstance(self.gsq_training, GSQTrainingConfig):
            raise TypeError("GPTQConfig: gsq_training must be GSQTrainingConfig, a dictionary or None")
        self.validate_gsq()
        self.validate_jointq()
        self._validate_moequant()

        if act_group_aware_user_value is None:
            self.act_group_aware = self.method == METHOD.GPTQ
        elif not isinstance(act_group_aware_user_value, bool):
            self.act_group_aware = bool(act_group_aware_user_value)

        self.validate_g2ptq()

        self._resolve_activation_ordering(desc_act_user_value, act_group_aware_user_value)
        if self.act_group_aware and self.desc_act:
            raise ValueError("QuantizeConfig:: `act_group_aware` == `True` requires `desc_act` == `False`.")

    def validate_g2ptq(self) -> None:
        if self.g2ptq is not None and self.jointq is not None:
            raise ValueError(
                "QuantizeConfig: `g2ptq` and `jointq` are independent GPTQ refinements "
                "and cannot be combined."
            )
        if self.g2ptq is not None and (self.gptaq is not None or self.foem is not None):
            raise ValueError(
                "QuantizeConfig: `g2ptq` computes its own first-order compensation and "
                "cannot be combined with `gptaq` or `foem`."
            )

    def validate_jointq(self) -> None:
        """Reject configurations the JointQ refinement cannot honor.

        JointQ keeps the GPTQ checkpoint layout, so it only needs the
        symmetric fixed-zero-point grid and the integer codes GPTQ already
        produces. Everything else is either unsupported by the paper's
        formulation (asymmetric zero points, static groups) or owned by
        another refinement (GPTAQ, FOEM, GSQ).
        """

        if self.jointq is None:
            return
        if self.method != METHOD.GPTQ:
            raise ValueError("GPTQConfig: `jointq` requires method `gptq`.")
        if self.gptaq is not None or self.foem is not None:
            raise ValueError("GPTQConfig: `jointq` cannot be combined with `gptaq` or `foem`.")
        if self.g2ptq is not None:
            raise ValueError("GPTQConfig: `jointq` cannot be combined with `g2ptq`.")
        if self.gsq is not None and self.gsq.enabled:
            raise ValueError("GPTQConfig: `jointq` currently supports plain GPTQ only")
        if self.gsq_training is not None and self.gsq_training.enabled:
            raise ValueError("GPTQConfig: `jointq` cannot be combined with staged GSQ training.")
        if self.mock_quantization:
            raise ValueError("GPTQConfig: `jointq` is incompatible with mock quantization")
        if not self.sym:
            raise ValueError("GPTQConfig: `jointq` supports symmetric quantization only (`sym=True`).")
        if self.static_groups:
            raise ValueError("GPTQConfig: `jointq` does not support `static_groups=True`.")
        if isinstance(self.bits, bool) or not isinstance(self.bits, int) or not 2 <= self.bits <= 8:
            raise ValueError("GPTQConfig: `jointq` supports integer bit widths from 2 to 8.")
    def _validate_moequant(self) -> None:
        """Reject MoEQuant combinations whose calibration semantics conflict."""

        if self.moequant is None:
            return
        if self.method != METHOD.GPTQ:
            raise ValueError(
                f"{self.__class__.__name__}: `moequant` is only supported for GPTQ and AWQ; "
                f"method `{self.method.value}` cannot use it."
            )
        if self.gptaq is not None or self.foem is not None:
            raise ValueError("GPTQConfig: `moequant` cannot be combined with `gptaq` or `foem`.")
        if self.g2ptq is not None:
            raise ValueError("GPTQConfig: `moequant` cannot be combined with `g2ptq`.")
        if (self.gsq is not None and self.gsq.enabled) or (
            self.gsq_training is not None and self.gsq_training.enabled
        ):
            raise ValueError("GPTQConfig: `moequant` cannot be combined with GSQ.")
        if self.mock_quantization:
            raise ValueError("GPTQConfig: `moequant` cannot be combined with `mock_quantization`.")
        if self.activation is not None:
            raise ValueError(
                "GPTQConfig: `moequant` is not supported with the W4A activation stream."
            )
        if self.moe is not None and self.moe.routing_bypass() and self.moequant.agq:
            raise ValueError(
                "GPTQConfig: `moequant.agq` requires native MoE routing; "
                "disable `agq` or remove `ExpertsRoutingBypass`."
            )

    def validate_gsq(self) -> None:
        if self.method == METHOD.QQQ:
            if self.gsq_training is not None and self.gsq_training.enabled:
                raise ValueError("QQQConfig: staged GSQ is unsupported for QQQ packing")
            if self.gsq is not None and self.gsq.enabled:
                if self.format != FORMAT.QQQ or self.gsq.learn_scales:
                    raise ValueError("QQQConfig: GSQ requires QQQ export with fixed scales")
            return
        if self.gsq_training is not None and self.gsq_training.enabled:
            if self.gsq_training.initializer not in ("gptq", "rtn"):
                raise ValueError("GPTQConfig: staged GSQ requires a GPTQ or RTN initializer")
            if self.gsq is not None and self.gsq.enabled:
                raise ValueError("GPTQConfig: choose staged gsq_training or per-linear gsq")
            if (
                self.mock_quantization
                or self.gptaq is not None
                or self.foem is not None
                or self.g2ptq is not None
                or self.jointq is not None
            ):
                raise ValueError("GPTQConfig: staged GSQ requires plain GPTQ")
            if self.format not in (FORMAT.GPTQ, FORMAT.GPTQ_V2):
                raise ValueError("GPTQConfig: staged GSQ requires a GPTQ checkpoint format")
        if self.gsq is not None and self.gsq.enabled:
            if self.mock_quantization:
                raise ValueError("GPTQConfig: GSQ is incompatible with mock quantization")
            if (
                self.gptaq is not None
                or self.foem is not None
                or self.g2ptq is not None
                or self.jointq is not None
            ):
                raise ValueError("GPTQConfig: GSQ currently supports plain GPTQ only")
            if self.format not in (FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P):
                raise ValueError("GPTQConfig: GSQ requires a GPTQ scalar checkpoint format")

    def _resolve_activation_ordering(
        self,
        desc_act_user_value: Optional[bool],
        act_group_aware_user_value: Optional[bool],
    ) -> None:
        desc_act_enabled_by_user = bool(desc_act_user_value) if desc_act_user_value is not None else False
        act_group_aware_enabled_by_user = (
            bool(act_group_aware_user_value) if act_group_aware_user_value is not None else False
        )

        if desc_act_enabled_by_user and act_group_aware_user_value is not None and act_group_aware_enabled_by_user:
            raise ValueError(
                "QuantizeConfig:: `act_group_aware` == `True` requires `desc_act` == `False` when both are explicitly set."
            )

        if desc_act_enabled_by_user and act_group_aware_user_value is None and self.act_group_aware:
            log.warn(
                "QuantizeConfig: `desc_act=True` automatically disables `act_group_aware`, which is the "
                "per-group scale protection that keeps massive-activation (attention-sink) rows from "
                "dominating the Hessian. On Llama-3 models this makes sink damage much worse: the sink "
                "channels are ordered first and their quantization error saturates the columns correlated "
                "with them (issue #4742). A row-norm cap on the Hessian is applied by default for this "
                "case (`HessianConfig.sink_row_cap_median_multiple`); consider "
                "`CalibrationConfig(exclude_attention_sinks=True)` as well, and validate the checkpoint "
                "before shipping it. Set `act_group_aware=False` explicitly to silence this warning."
            )
            self.act_group_aware = False

        # act ordering is expressed as a permutation of the input channels within a
        # quantization group, so it has nothing to act on when a single group spans
        # the whole input (group_size <= 0). Older builds rejected this combination
        # at quantization time, which made group_size=-1 unusable with the default
        # config even though the flag is a no-op there.
        if self.act_group_aware and int(self.group_size or -1) <= 0:
            log.warn(
                f"QuantizeConfig: `act_group_aware` has no effect with `group_size={self.group_size}`; "
                "disabling it. Set `act_group_aware=False` explicitly to silence this warning."
            )
            self.act_group_aware = False

    def _update_meta_payload(self, meta_payload: Dict[str, Any]) -> None:
        # PreProcessorConfig writes the smoothing preprocessors here. Skipping
        # this call dropped `smoother` from every GPTQ-family checkpoint, and
        # QQQ/VPTQ inherit this hook.
        super()._update_meta_payload(meta_payload)

        # GPTAQ and FOEM are independent switches: a run can enable both, and
        # the old `elif` chain wrote FOEM only when GPTAQ was also set while
        # never writing `gptaq` itself.
        if self.gptaq is not None:
            device = self.gptaq.device
            meta_payload["gptaq"] = {
                "alpha": self.gptaq.alpha,
                "device": device if isinstance(device, str) else str(device),
            }
        else:
            meta_payload["gptaq"] = None
        if self.foem is not None:
            device = self.foem.device
            meta_payload["foem"] = {
                "alpha": self.foem.alpha,
                "beta": self.foem.beta,
                "device": device if isinstance(device, str) else str(device),
            }
        if self.g2ptq is not None:
            meta_payload["g2ptq"] = {
                "alpha_mse": self.g2ptq.alpha_mse,
                "alpha_kl": self.g2ptq.alpha_kl,
                "num_groups": self.g2ptq.num_groups,
                "kl_last_block": self.g2ptq.kl_last_block,
                "seed": self.g2ptq.seed,
            }
        if self.jointq is not None:
            meta_payload["jointq"] = self.jointq.meta_payload()
        meta_payload["moequant"] = (
            self.moequant.to_dict() if self.moequant is not None else None
        )

        meta_payload["mse"] = self.mse.norm
        meta_payload["mock_quantization"] = self.mock_quantization
        meta_payload["act_group_aware"] = self.act_group_aware
        # Calibration controls do not take part in inference, so they live in
        # `meta` (the writer already records them there). `to_dict()` must
        # write the same values or a factory reload silently restores the
        # defaults.
        meta_payload["damp_percent"] = self.damp_percent
        meta_payload["damp_auto_increment"] = self.damp_auto_increment
        meta_payload["static_groups"] = self.static_groups
        meta_payload["hessian"] = {
            "chunk_size": self.hessian.chunk_size,
            "chunk_bytes": self.hessian.chunk_bytes,
            "staging_dtype": str(self.hessian.staging_dtype).split(".")[-1],
            "dedup_shared_inputs": self.hessian.dedup_shared_inputs,
            # The row-norm cap changes the accumulated Hessian, so a reload
            # must not silently restore the default (issue #4742).
            "sink_row_cap_median_multiple": self.hessian.sink_row_cap_median_multiple,
        }

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        out["sym"] = self.sym
        out["gsq"] = asdict(self.gsq) if self.gsq is not None else None
        out["gsq_training"] = self.gsq_training.to_dict() if self.gsq_training is not None else None


def _admmq_default_mse(bits: Union[int, str, GGUFBits]) -> MSEConfig:
    """Return ADMM-Q's bit-adaptive MSE shrink-grid default.

    The 4-bit default was tuned with the search off. The paper enables the
    search, and the 3-bit low-bit measurement improves with it, so it is the
    default at 3 bits and off at 4-8 bits. An explicit ``mse`` value always
    wins.
    """

    return MSEConfig(norm=2.0 if quant_bits_width(bits) == 3 else 0.0)


@dataclass
class ADMMQConfig(GPTQConfig):
    """Configuration for the ADMM-Q weight-only quantizer.

    ADMM-Q ("ADMM-Q: An Improved Hessian-based Weight Quantizer for
    Post-Training Quantization of Large Language Models", COLM 2026,
    arXiv:2605.11222) optimizes the same Hessian-weighted reconstruction
    objective as GPTQ, but replaces the greedy column sweep with an ADMM split
    between the continuous Hessian update and the discrete grid projection.
    The exported tensors are ordinary GPTQ-packed tensors: the checkpoint
    publishes ``quant_method: gptq`` and records ``method: admmq`` for
    provenance.

    The supported weight width is 3-8 bits. Pure weight-only 2-bit is
    rejected: it is below the usable quality range, and the paper's 2-bit
    results use SpinQuant W2A4KV4 (rotation plus activation/KV quantization),
    which this weight-only solver does not implement.

    The solver schedule and the PairSwap local-search budget are calibration
    settings, so they are persisted under ``meta`` and do not change the
    inference contract.
    """

    method: METHOD = field(default=METHOD.ADMMQ)
    format: FORMAT = field(default=FORMAT.GPTQ)
    # The paper applies GPTQ's MSE clipping grid on top of the solver. The
    # measured 4-bit WikiText-2 rows are better with the search off, while the
    # paper and the low-bit measurement favor it. ``None`` therefore selects
    # the bit-adaptive default: on for 3 bits, off for 4-8 bits. Any explicit
    # value, including 0, overrides it.
    mse: Optional[Union[MSEConfig, Dict[str, Any], int, float]] = field(
        default=None,
        metadata={
            "help": "MSE shrink-grid search; None enables it for 3 bit and disables it for 4-8 bit; 0 disables it"
        },
    )

    # ADMM schedule: rho grows by `rho_update` every `update_iter` iterations,
    # and early exit is allowed after `switch_iter` iterations.
    max_iter: int = field(default=300)
    rho: float = field(default=0.1)
    rho_update: float = field(default=1.1)
    update_iter: int = field(default=3)
    switch_iter: int = field(default=30)
    early_stop_tol: float = field(default=1e-6)
    # Ill-conditioned layers take the paper's smaller initial penalty and
    # slower growth instead of the configured schedule.
    adaptive_penalty: bool = field(default=True)

    # One guarded grid refresh when reconstruction progress flattens.
    stagnation_window: int = field(default=4)
    stagnation_tol: float = field(default=1e-3)
    refresh_on_stagnation: bool = field(default=True)
    refresh_accept_rel: float = field(default=0.0)

    # PairSwap local search over adjacent grid cells.
    pairswap_mode: str = field(default="always")
    pairswap_rounds: int = field(default=5)
    pairswap_pairs: int = field(default=64)
    pairswap_batch: int = field(default=64)
    pairswap_seed: int = field(default=0)
    pairswap_condition_threshold: float = field(default=5e4)

    _METHOD = METHOD.ADMMQ
    _META_FIELDS = _ADMMQ_SOLVER_FIELDS

    def export_quant_method(self) -> METHOD:
        # Every exported tensor uses the GPTQ packing contract, including
        # `FORMAT.MARLIN`, whose generic resolver would otherwise fall back to
        # this config's internal method.
        return METHOD.GPTQ

    def __post_init__(self):
        if self.mse is None:
            self.mse = _admmq_default_mse(self.bits)
        if self.activation is not None:
            raise ValueError(
                "ADMMQConfig: `activation` stream quantization is not supported by ADMM-Q."
            )
        super().__post_init__()

        if self.mock_quantization:
            raise ValueError("ADMMQConfig: `mock_quantization` is incompatible with ADMM-Q.")
        if self.gptaq is not None:
            raise ValueError("ADMMQConfig: `gptaq` is incompatible with ADMM-Q.")
        if self.foem is not None:
            raise ValueError("ADMMQConfig: `foem` is incompatible with ADMM-Q.")
        if self.g2ptq is not None:
            raise ValueError("ADMMQConfig: `g2ptq` is incompatible with ADMM-Q. Use `GPTQConfig` to enable it.")
        if self.gsq is not None and self.gsq.enabled:
            raise ValueError("ADMMQConfig: per-linear GSQ is incompatible with ADMM-Q.")
        if self.gsq_training is not None and self.gsq_training.enabled:
            raise ValueError("ADMMQConfig: staged GSQ is incompatible with ADMM-Q.")
        if self.static_groups:
            raise ValueError("ADMMQConfig: `static_groups` is not supported by ADMM-Q.")
        if self.act_group_aware:
            raise ValueError("ADMMQConfig: `act_group_aware` is not supported by ADMM-Q.")

        self._validate_solver_options()

    def _validate_solver_options(self) -> None:
        owner = "ADMMQConfig"
        for name, minimum in (
            ("max_iter", 1),
            ("update_iter", 1),
            ("switch_iter", 0),
            ("stagnation_window", 2),
            ("pairswap_rounds", 0),
            ("pairswap_pairs", 1),
            ("pairswap_batch", 1),
            ("pairswap_seed", 0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{owner}: `{name}` must be an integer >= {minimum}, got {value!r}.")

        for name, minimum, exclusive_minimum in (
            ("rho", 0.0, True),
            ("rho_update", 1.0, True),
            ("early_stop_tol", 0.0, False),
            ("stagnation_tol", 0.0, False),
            ("pairswap_condition_threshold", 0.0, True),
        ):
            value = _validate_finite_float(owner, name, getattr(self, name), minimum=minimum)
            if exclusive_minimum and value <= minimum:
                raise ValueError(f"{owner}: `{name}` must be greater than {minimum}, got {value!r}.")

        refresh_rel = _validate_finite_float(
            owner, "refresh_accept_rel", self.refresh_accept_rel, minimum=0.0
        )
        if refresh_rel >= 1.0:
            raise ValueError(
                f"{owner}: `refresh_accept_rel` must be in the interval [0, 1), got {refresh_rel!r}."
            )
        if not isinstance(self.pairswap_mode, str) or self.pairswap_mode not in _ADMMQ_PAIRSWAP_MODES:
            raise ValueError(
                f"{owner}: `pairswap_mode` must be one of {list(_ADMMQ_PAIRSWAP_MODES)}, "
                f"got {self.pairswap_mode!r}."
            )

    def _update_meta_payload(self, meta_payload: Dict[str, Any]) -> None:
        super()._update_meta_payload(meta_payload)
        meta_payload["mse"] = {
            "norm": self.mse.norm,
            "grid_budget": self.mse.grid_budget,
            "clip_grid_budget": self.mse.clip_grid_budget,
        }


@dataclass
class OstQuantConfig(GPTQConfig):
    """Configuration for the OSTQuant weight-only pre-quantization stage.

    OSTQuant ("OstQuant: Refining Large Language Model Quantization with
    Orthogonal and Scaling Transformations for Better Distribution Fitting",
    ICLR 2025, arXiv:2501.13987) learns equivalent orthogonal and diagonal
    scaling transformations, fuses them into the model weights, and then runs
    the ordinary weight quantizer. This class owns only the calibration-time
    transformation stage; the exported tensors are standard GPTQ-packed
    tensors, so the checkpoint publishes ``quant_method: gptq`` and records
    ``method: ostquant`` plus ``meta.ost`` for provenance.

    Scope: W4A16 weight-only quantization for the plain Llama/Qwen2 decoder
    layout (see ``supports_ost`` on the definitions). The paper's W4A4/KV4
    pipeline needs activation and KV-cache kernels that this repository does
    not have for this method, so activation quantization, model-wide
    ``rotation``, per-module ``dynamic`` rules, preprocessors and multi-device
    placement are rejected instead of silently changing the result. The
    reference W4A16 setting uses per-channel weights (``group_size=-1``);
    grouped weights are supported but show smaller gains.
    """

    method: METHOD = field(default=METHOD.OSTQUANT)
    format: FORMAT = field(default=FORMAT.GPTQ)

    # Transformation optimization schedule. The reference W4A16 recipe uses a
    # larger global batch and 100-150 steps with cosine decay; the learning
    # rates below are the values used by the reference implementation. This
    # stage reuses the calibration batch size instead of introducing a second
    # batch-size knob.
    ost_steps: int = field(
        default=150,
        metadata={"help": "Optimization steps for the orthogonal/scaling transformations; 0 fuses the initialization"},
    )
    ost_learning_rate: float = field(
        default=0.01689753172873217,
        metadata={"help": "Initial learning rate for the orthogonal transformation parameters"},
    )
    ost_scaling_learning_rate: float = field(
        default=0.0017898822675917248,
        metadata={"help": "Initial learning rate for the diagonal scaling parameters"},
    )
    ost_kl_top: int = field(
        default=1000,
        metadata={"help": "Number of teacher classes in the KL-Top distillation loss"},
    )
    ost_seed: int = field(default=42, metadata={"help": "Seed for WOMI initialization and batch order"})
    ost_womi: bool = field(
        default=True,
        metadata={"help": "Initialize orthogonal transforms with Weight Outlier Minimization Initialization"},
    )
    ost_neutrality_tol: float = field(
        default=5e-2,
        metadata={"help": "Relative logit tolerance for the post-fusion equivalence check"},
    )

    _METHOD = METHOD.OSTQUANT
    _EXPORT_FORMATS = GPTQ_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False
    _META_FIELDS = _OST_META_KEYS

    def export_quant_method(self) -> METHOD:
        # The transformation stage is fused before the GPTQ solve, so every
        # exported tensor uses the GPTQ packing contract.
        return METHOD.GPTQ

    def __post_init__(self):
        # Disk offload keeps decoder layers on disk and stages them one at a
        # time. The transformation stage needs the whole model resident, so
        # follow the model-wide rotation precedent and disable it instead of
        # rejecting the default (`offload_to_disk` defaults to True).
        if self.offload_to_disk:
            log.warn(
                "OstQuantConfig: `offload_to_disk` is incompatible with OSTQuant; "
                "disabling disk offload."
            )
            self.offload_to_disk = False
        super().__post_init__()
        self._validate_ost_options()
        if self.group_size != -1:
            log.warn(
                "OstQuantConfig: the paper's W4A16 setting uses per-channel weights "
                "(`group_size=-1`); grouped weight quantization can show smaller gains."
            )

        owner = "OstQuantConfig"
        if self.activation is not None:
            raise ValueError(
                f"{owner}: `activation` is not supported; OSTQuant is a weight-only "
                "(W4A16) transformation stage in this implementation."
            )
        if self.rotation is not None:
            raise ValueError(
                f"{owner}: `rotation` cannot be combined with OSTQuant; the method "
                "fuses its own orthogonal transforms."
            )
        if not self.sym:
            raise ValueError(
                f"{owner}: OSTQuant requires symmetric weight quantization (`sym=True`)."
            )
        # The first OSTQuant writer emitted a dynamic lm_head rule. A loader
        # needs that layout to decode its packed head. ostquant_ready rejects
        # all overrides before a fresh transformation run.
        if self.dynamic and not (self.lm_head and set(self.dynamic) == {"lm_head"}):
            raise ValueError(
                f"{owner}: per-module `dynamic` rules are not supported; the "
                "transformation optimization assumes one weight grid for every "
                "decoder projection."
            )
        if self.preprocessors:
            raise ValueError(
                f"{owner}: `preprocessors` are not supported; the OSTQuant stage "
                "must run on the source weights before the GPTQ processor."
            )
        if self.smoother is not None:
            raise ValueError(
                f"{owner}: `smoother` is not supported; the OSTQuant stage owns the "
                "weight transformation."
            )
        if float(getattr(self.mse, "norm", 0.0) or 0.0) > 0.0:
            raise ValueError(
                f"{owner}: the `mse` shrink-grid search is not supported; OSTQuant "
                "trains against the plain GPTQ grid. Set `mse=0`."
            )
        if self.p2p is not None:
            raise ValueError(
                f"{owner}: `p2p` is not supported; OSTQuant runs on a single device."
            )
        for name, value in (
            ("gptaq", self.gptaq),
            ("foem", self.foem),
            ("g2ptq", self.g2ptq),
            ("jointq", self.jointq),
            ("moequant", self.moequant),
        ):
            if value is not None:
                raise ValueError(
                    f"{owner}: `{name}` is not supported; OSTQuant must run with "
                    "plain GPTQ calibration."
                )
        if self.gsq is not None and self.gsq.enabled:
            raise ValueError(f"{owner}: per-linear GSQ is not supported.")
        if self.gsq_training is not None and self.gsq_training.enabled:
            raise ValueError(f"{owner}: staged GSQ is not supported.")
        if self.mock_quantization:
            raise ValueError(f"{owner}: `mock_quantization` is not supported.")
        if self.static_groups:
            raise ValueError(f"{owner}: `static_groups` is not supported.")
        if self.act_group_aware:
            raise ValueError(f"{owner}: `act_group_aware` is not supported.")

    def _validate_ost_options(self) -> None:
        owner = "OstQuantConfig"
        if isinstance(self.ost_steps, bool) or not isinstance(self.ost_steps, int) or self.ost_steps < 0:
            raise ValueError(f"{owner}: `ost_steps` must be an integer >= 0, got {self.ost_steps!r}.")
        if isinstance(self.ost_kl_top, bool) or not isinstance(self.ost_kl_top, int) or self.ost_kl_top < 1:
            raise ValueError(f"{owner}: `ost_kl_top` must be an integer >= 1, got {self.ost_kl_top!r}.")
        if isinstance(self.ost_seed, bool) or not isinstance(self.ost_seed, int) or self.ost_seed < 0:
            raise ValueError(f"{owner}: `ost_seed` must be an integer >= 0, got {self.ost_seed!r}.")
        for name in ("ost_learning_rate", "ost_scaling_learning_rate"):
            value = _validate_finite_float(owner, name, getattr(self, name), minimum=0.0)
            if value <= 0.0:
                raise ValueError(f"{owner}: `{name}` must be greater than 0, got {value!r}.")
        tolerance = _validate_finite_float(owner, "ost_neutrality_tol", self.ost_neutrality_tol, minimum=0.0)
        if tolerance <= 0.0:
            raise ValueError(
                f"{owner}: `ost_neutrality_tol` must be greater than 0, got {tolerance!r}."
            )
        if not isinstance(self.ost_womi, bool):
            raise ValueError(f"{owner}: `ost_womi` must be a bool, got {self.ost_womi!r}.")

    def _update_meta_payload(self, meta_payload: Dict[str, Any]) -> None:
        super()._update_meta_payload(meta_payload)
        # Grouped copy with a schema version. The flat keys are written by
        # `_META_FIELDS` immediately after this hook.
        payload = {name: getattr(self, name) for name in _OST_META_KEYS}
        payload["version"] = 1
        meta_payload["ost"] = payload


@dataclass
class AWQConfig(PreProcessorConfig):
    method: METHOD = field(default=METHOD.AWQ)
    format: FORMAT = field(default=FORMAT.GEMM)
    moequant: Optional[MoEQuantConfig] = field(default=None)
    gsq: Optional[GSQConfig] = field(default=None)
    gsq_training: Optional[GSQTrainingConfig] = field(default=None)
    # HF Transformers and vLLM AutoAWQ only skip modules listed here. GPT-QModel
    # expresses the same exclusions as `-:` rules in `dynamic`, so the writer
    # mirrors them into this key for a checkpoint those loaders can consume.
    modules_to_not_convert: Optional[List[str]] = field(default=None)
    scale_search_chunked_activations: bool = field(
        default=True,
        metadata={
            "help": "Stream and chunk AWQ scale-search activations to reduce peak memory during reference and reconstruction forwards."
        },
    )

    _METHOD = METHOD.AWQ
    _EXPORT_FORMATS = AWQ_EXPORT_FORMATS
    # AWQ runtimes do not use GPTQ-style activation reordering unless the
    # checkpoint explicitly asks for it.
    _DEFAULT_DESC_ACT = False

    def __post_init__(self):
        self.method = _normalize_quant_method(self.method)
        self.format = _normalize_format(self.format)
        if self.format not in self.supported_export_formats():
            log.info(f"QuantizeConfig: Auto fix `format` to `{FORMAT.GEMM}`")
            self.format = FORMAT.GEMM
        super().__post_init__()
        # `modules_to_not_convert` is the AutoAWQ/HF compatibility spelling of
        # an exclusion. Fold it into `-:` dynamic rules here as well, using the
        # same translation the checkpoint parser applies, so quantize time and
        # load time resolve the module identically. Without this the module is
        # quantized (and qweight/scales saved) but reload builds a dense layer
        # that silently keeps its random-init weights (#4195).
        _apply_external_checkpoint_module_filters(
            self,
            _external_string_list(self.modules_to_not_convert),
            None,
        )
        self.gsq = normalize_gsq_config(self.gsq)
        if self.gsq is not None and self.gsq.enabled:
            if self.format not in (FORMAT.GEMM, FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ):
                raise ValueError("AWQConfig: GSQ requires GEMM or GEMV packing")
            if self.bits != 4:
                raise ValueError("AWQConfig: GSQ AWQ adapters require 4 bits")
            if self.format != FORMAT.GEMM and self.group_size not in (-1, 32, 64, 128):
                raise ValueError("AWQConfig: GSQ GEMV requires group size -1, 32, 64, or 128")
        if isinstance(self.gsq_training, dict):
            self.gsq_training = GSQTrainingConfig(**({"initializer": "awq"} | self.gsq_training))
        elif self.gsq_training is not None and not isinstance(self.gsq_training, GSQTrainingConfig):
            raise TypeError("AWQConfig: gsq_training must be GSQTrainingConfig, a dictionary or None")
        if self.gsq_training is not None and self.gsq_training.enabled:
            if self.gsq_training.initializer != "awq":
                raise ValueError("AWQConfig: staged GSQ requires an AWQ initializer")
            if self.bits != 4 or self.format != FORMAT.GEMM:
                raise ValueError("AWQConfig: staged GSQ requires W4 GEMM export")
            if self.gsq is not None and self.gsq.enabled:
                raise ValueError("AWQConfig: choose staged gsq_training or per-linear gsq")
        self.moequant = _normalize_moequant(self.moequant)
        if self.moequant is not None:
            if self.moequant.agq:
                raise ValueError(
                    "AWQConfig: `moequant.agq` is not implemented for AWQ; "
                    "set `agq=False` and use `ebss`."
                )
            if (self.gsq is not None and self.gsq.enabled) or (
                self.gsq_training is not None and self.gsq_training.enabled
            ):
                raise ValueError("AWQConfig: `moequant` cannot be combined with GSQ.")
        self._awq_declared_dynamic = self._derived_declared_exclusions()
        self._awq_post_init_done = True

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if (
            name == "modules_to_not_convert"
            and getattr(self, "_awq_post_init_done", False)
            and not getattr(self, "_awq_syncing", False)
        ):
            self._resync_declared_exclusions()

    def _derived_declared_exclusions(self) -> Tuple[str, ...]:
        derived: List[str] = []
        for value in _external_string_list(self.modules_to_not_convert):
            pattern = _external_exclusion_dynamic_pattern(value)
            if pattern is not None and pattern not in derived:
                derived.append(pattern)
        return tuple(derived)

    def _resync_declared_exclusions(self) -> None:
        """Refold a post-construction `modules_to_not_convert` assignment (#4309)."""

        object.__setattr__(self, "_awq_syncing", True)
        try:
            dynamic = dict(self.dynamic or {})
            for pattern in tuple(getattr(self, "_awq_declared_dynamic", ()) or ()):
                dynamic.pop(f"-:{pattern}", None)
            derived: List[str] = []
            exported: List[str] = []
            for value in _external_string_list(self.modules_to_not_convert):
                pattern = _external_exclusion_dynamic_pattern(value)
                if pattern is None:
                    continue
                dynamic[f"-:{pattern}"] = {}
                if pattern not in derived:
                    derived.append(pattern)
                spelling = _external_export_pattern(value)
                if spelling and spelling not in exported:
                    exported.append(spelling)
            self._awq_declared_dynamic = tuple(derived)
            self._external_exclusion_patterns = tuple(exported)
            self.modules_to_not_convert = exported or None
            self.dynamic = dynamic or None
        finally:
            object.__setattr__(self, "_awq_syncing", False)

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        # Every AWQ layout writes a zeros tensor (`qzeros`, or `scaled_zeros`
        # for GEMV_FAST/LLM_AWQ); symmetric AWQ stores the midpoint (8 at
        # 4 bits) in it. Advertise the stored zero points so AutoAWQ-compatible
        # loaders (vLLM) select a zero-point kernel such as AWQ Marlin instead
        # of the FP16-only legacy AWQ path (#6168).
        out["zero_point"] = True
        # `zero_point: true` alone reloads as `sym=False`; keep the explicit
        # symmetry so GPT-QModel round-trips a symmetric checkpoint.
        out["sym"] = self.sym
        out["version"] = self.format
        excluded = self.excluded_module_patterns()
        if excluded:
            out["modules_to_not_convert"] = excluded
        out["gsq"] = asdict(self.gsq) if self.gsq is not None else None
        out["gsq_training"] = self.gsq_training.to_dict() if self.gsq_training is not None else None

    def excluded_module_patterns(self) -> List[str]:
        """Return every module HF/vLLM must leave unquantized.

        `-:` dynamic rules are the authoritative exclusion declaration; the
        declared `modules_to_not_convert` list is a compatibility surface for
        checkpoints produced by other tools, so it is preserved as well.
        """

        resolved = getattr(self, "_awq_resolved_exclusions", None)
        if resolved is not None:
            return list(resolved)

        # Producer-declared exclusions are mirrored into `dynamic` as regex
        # rules for the loader.  Emit the original spelling, not the derived
        # regex, so a round-trip does not rewrite `down_proj` into a pattern.
        #
        # `-:` rules are authoritative: publish a declared entry only while its
        # derived rule is still present in `dynamic`.  If `dynamic` was
        # reassigned without it, the module is quantized and claiming it as
        # excluded would corrupt the reload (#4309).
        dynamic = self.dynamic or {}
        negative = {
            pattern[2:]
            for pattern in dynamic
            if isinstance(pattern, str) and pattern.startswith("-:")
        }
        external = tuple(getattr(self, "_external_exclusion_patterns", ()) or ())
        derived: Dict[str, str] = {}
        for pattern in external:
            dynamic_pattern = _external_exclusion_dynamic_pattern(pattern)
            if dynamic_pattern is not None:
                derived.setdefault(dynamic_pattern, pattern)
        runtime = tuple(sorted(getattr(self, "_runtime_dynamic_exclusions", ()) or ()))
        unresolved = [
            pattern
            for pattern in negative
            if pattern not in derived and _unescape_module_pattern(pattern) is None
        ]
        unresolved.extend(
            pattern[2:]
            for pattern in runtime
            if pattern.startswith("-:")
            and pattern[2:] not in negative
            and _unescape_module_pattern(pattern[2:]) is None
        )
        if unresolved:
            # A regex is not a substring, so vLLM/SGLang would never skip the
            # module and the presence of the key disables vLLM's dense-layer
            # autodetection. Without the saved model to translate it, omit the
            # whole mirror and leave `dynamic` authoritative for GPT-QModel.
            return []
        patterns = [
            pattern
            for pattern in _dynamic_exclusion_patterns(
                dynamic,
                runtime,
            )
            if pattern not in derived
        ]
        for pattern, original in derived.items():
            if pattern in negative and original not in patterns:
                patterns.append(original)
        return patterns

    def resolve_excluded_modules(self, model: torch.nn.Module) -> List[str]:
        """Resolve `-:` exclusions to the concrete modules that stayed dense.

        vLLM and SGLang compare `modules_to_not_convert` entries as plain
        substrings, so regex rules must be translated before a checkpoint is
        published. The saved model is the authority: every quantizable module
        whose `dynamic` rule resolves to an exclusion stayed dense and belongs
        in the mirror. The result is cached for the following `to_dict()` calls.
        """

        # Imported lazily: `models._const` imports the utils package, which must
        # not be pulled in while `quantization.config` is initializing.
        from ..models._const import SUPPORTS_MODULE_TYPES

        resolved: List[str] = []
        for name, module in model.named_modules():
            if not name or not isinstance(module, tuple(SUPPORTS_MODULE_TYPES)):
                continue
            if self.resolve_module_config(name).excluded:
                resolved.append(name)
        self._awq_resolved_exclusions = tuple(resolved)
        return resolved

    def _update_meta_payload(self, meta_payload: Dict[str, Any]) -> None:
        super()._update_meta_payload(meta_payload)
        meta_payload["scale_search_chunked_activations"] = self.scale_search_chunked_activations
        meta_payload["moequant"] = (
            self.moequant.to_dict() if self.moequant is not None else None
        )


# Per-module `dynamic` keys Paro's grouped scopes (`compute_block`, `layer`)
# cannot apply: those stages run one optimizer, one epoch loop and one dataset
# over the whole group, so a per-module value would be accepted and ignored
# (#5573).
PARO_GROUPED_SCOPE_SHARED_DYNAMIC_KEYS = frozenset({
    "opt_amp",
    "opt_amsgrad",
    "opt_batch_size",
    "opt_best_state_dtype",
    "opt_betas",
    "opt_eps",
    "opt_finetune_epochs",
    "opt_gradient_checkpointing",
    "opt_optimizer",
    "opt_quantizer_lr",
    "opt_rotation_epochs",
    "opt_rotation_lr",
    "opt_sgd_dampening",
    "opt_sgd_momentum",
    "opt_sgd_nesterov",
    "opt_stage_cudagraph",
    "opt_stage_impl",
    "opt_train_on_noisy_inputs",
    "opt_train_samples",
    "opt_validation_samples",
    "opt_weight_decay",
    "opt_weight_lr",
})

# Keys Paro applies per module in every optimization scope.
PARO_PER_MODULE_DYNAMIC_KEYS = frozenset({
    "bits",
    "format",
    "group_size",
    "krot",
    "opt_channel_scale_clamp_max",
    "opt_channel_scale_clamp_min",
    "opt_fused_rotation",
    "opt_pair_impl",
    "opt_pair_ratio",
    "opt_quantizer_impl",
    "opt_seed",
    "sym",
})


@dataclass
class ParoConfig(PreProcessorConfig):
    method: METHOD = field(default=METHOD.PARO)
    format: FORMAT = field(default=FORMAT.PARO)
    gsq: Optional[GSQConfig] = field(default=None)
    krot: int = field(default=8)
    opt_rotation_epochs: int = field(default=10)
    opt_finetune_epochs: int = field(default=10)
    opt_train_samples: int = field(default=2048)
    opt_validation_samples: int = field(default=64)
    # Replay the sampled calibration rows in larger optimizer steps: the stage
    # loop is launch-bound, so the step count (not the row count) drives wall
    # time. Every row is still visited once per epoch, see `_chunk_rows`.
    #
    # A larger step also means fewer optimizer steps per epoch. The stage LRs
    # scale with this value from the 64-row reference, which recovers most of
    # that, but not all of it: on Llama-3.2-1B-Instruct 128 rows still cost
    # +0.44% wikitext-2 PPL at the best coefficient and +2.2% unscaled
    # (#5306). The default therefore stays at the accuracy-tuned 64 rows; raise
    # it for speed when the calibration budget can absorb the drift.
    opt_batch_size: int = field(default=64)
    opt_rotation_lr: float = field(default=0.05)
    opt_weight_lr: float = field(default=1e-5)
    opt_quantizer_lr: float = field(default=1e-6)
    opt_pair_ratio: float = field(default=0.5)
    opt_seed: int = field(default=0)
    opt_optimizer: str = field(default="adamw")
    opt_weight_decay: float = field(default=0.01)
    opt_betas: Tuple[float, float] = field(default=(0.9, 0.95))
    opt_eps: float = field(default=1e-10)
    opt_amsgrad: bool = field(default=False)
    opt_sgd_momentum: float = field(default=0.0)
    opt_sgd_dampening: float = field(default=0.0)
    opt_sgd_nesterov: bool = field(default=False)
    opt_fused_rotation: bool = field(default=True)
    opt_gradient_checkpointing: Optional[bool] = field(default=None)
    opt_stage_cudagraph: bool = field(default=True)
    # `None` = auto: run the optimization stages without AMP on ROCm (measured
    # faster and at-least-as-accurate on MI355X/gfx950) and keep the historical
    # CUDA AMP default elsewhere.
    opt_amp: Optional[bool] = field(default=None)
    opt_best_state_dtype: Union[str, torch.dtype] = field(default="fp32")
    opt_train_on_noisy_inputs: bool = field(default=False)
    opt_scope: str = field(default="module")
    opt_stage_impl: str = field(default="fast")
    opt_pair_impl: str = field(default="fast")
    opt_quantizer_impl: str = field(default="reference")
    opt_channel_scale_clamp_min: float = field(default=PARO_OPT_SCALE_CLAMP_MIN_DEFAULT)
    opt_channel_scale_clamp_max: float = field(default=PARO_OPT_SCALE_CLAMP_MAX_DEFAULT)

    _METHOD = METHOD.PARO
    _EXPORT_FORMATS = PARO_EXPORT_FORMATS
    _FACTORY_FORMATS = PARO_EXPORT_FORMATS
    _META_FIELDS = _PARO_OPT_FIELDS

    @staticmethod
    def default_opt_gradient_checkpointing_for_scope(opt_scope: str) -> bool:
        """Enable activation checkpointing by default only for whole-layer optimization."""
        return str(opt_scope).strip().lower() == "layer"

    def __post_init__(self):
        self.method = _normalize_quant_method(self.method)
        self.format = _normalize_format(self.format)
        if self.format != FORMAT.PARO:
            log.info(f"QuantizeConfig: Auto fix `format` to `{FORMAT.PARO}`")
            self.format = FORMAT.PARO
        super().__post_init__()
        self.gsq = normalize_gsq_config(self.gsq)
        if self.gsq is not None and self.gsq.enabled:
            if self.bits != 4 or self.opt_scope != "module" or self.opt_train_on_noisy_inputs:
                raise ValueError("ParoConfig: GSQ requires 4-bit module optimization with clean calibration inputs")
        self.krot = int(self.krot)
        if self.krot <= 0:
            raise ValueError("ParoConfig: `krot` must be a positive integer.")
        self.opt_rotation_epochs = int(self.opt_rotation_epochs)
        self.opt_finetune_epochs = int(self.opt_finetune_epochs)
        self.opt_train_samples = int(self.opt_train_samples)
        self.opt_validation_samples = int(self.opt_validation_samples)
        self.opt_batch_size = int(self.opt_batch_size)
        # `NaN`/`inf` compare false against every bound below, so they used to
        # reach the optimizer and silently produce a +13.8% PPL checkpoint
        # (#5437). Validate the normalized float instead.
        self.opt_rotation_lr = _validate_finite_float(
            "ParoConfig", "opt_rotation_lr", self.opt_rotation_lr, minimum=0.0
        )
        self.opt_weight_lr = _validate_finite_float(
            "ParoConfig", "opt_weight_lr", self.opt_weight_lr, minimum=0.0
        )
        self.opt_quantizer_lr = _validate_finite_float(
            "ParoConfig", "opt_quantizer_lr", self.opt_quantizer_lr, minimum=0.0
        )
        self.opt_pair_ratio = _validate_finite_float(
            "ParoConfig", "opt_pair_ratio", self.opt_pair_ratio, minimum=0.0
        )
        self.opt_seed = int(self.opt_seed)
        self.opt_optimizer = str(self.opt_optimizer).strip().lower()
        self.opt_weight_decay = _validate_finite_float(
            "ParoConfig", "opt_weight_decay", self.opt_weight_decay, minimum=0.0
        )
        if not isinstance(self.opt_betas, (list, tuple)) or len(self.opt_betas) != 2:
            raise ValueError("ParoConfig: `opt_betas` must be a 2-tuple/list of floats.")
        self.opt_betas = (
            _validate_finite_float("ParoConfig", "opt_betas[0]", self.opt_betas[0], minimum=0.0),
            _validate_finite_float("ParoConfig", "opt_betas[1]", self.opt_betas[1], minimum=0.0),
        )
        self.opt_eps = _validate_finite_float(
            "ParoConfig", "opt_eps", self.opt_eps, minimum=0.0
        )
        self.opt_amsgrad = bool(self.opt_amsgrad)
        self.opt_sgd_momentum = _validate_finite_float(
            "ParoConfig", "opt_sgd_momentum", self.opt_sgd_momentum, minimum=0.0
        )
        self.opt_sgd_dampening = _validate_finite_float(
            "ParoConfig", "opt_sgd_dampening", self.opt_sgd_dampening, minimum=0.0
        )
        self.opt_sgd_nesterov = bool(self.opt_sgd_nesterov)
        self.opt_fused_rotation = bool(self.opt_fused_rotation)
        self.opt_scope = str(self.opt_scope).strip().lower()
        checkpointing = self.opt_gradient_checkpointing
        if isinstance(checkpointing, str):
            normalized_checkpointing = checkpointing.strip().lower()
            if normalized_checkpointing in {"1", "true", "yes", "on", "y", "t"}:
                checkpointing = True
            elif normalized_checkpointing in {"0", "false", "no", "off", "n", "f"}:
                checkpointing = False
            else:
                raise ValueError(
                    "ParoConfig: `opt_gradient_checkpointing` string values must be one of "
                    "{'1','0','true','false','yes','no','on','off','y','n','t','f'}."
                )
        if checkpointing is None:
            checkpointing = self.default_opt_gradient_checkpointing_for_scope(self.opt_scope)
        self.opt_gradient_checkpointing = bool(checkpointing)
        self.opt_stage_cudagraph = bool(self.opt_stage_cudagraph)
        if self.opt_amp is not None:
            self.opt_amp = bool(self.opt_amp)
        self.opt_best_state_dtype = _normalize_paro_best_state_dtype(self.opt_best_state_dtype)
        self.opt_train_on_noisy_inputs = bool(self.opt_train_on_noisy_inputs)
        self.opt_stage_impl = str(self.opt_stage_impl).strip().lower()
        self.opt_pair_impl = str(self.opt_pair_impl).strip().lower()
        self.opt_quantizer_impl = str(self.opt_quantizer_impl).strip().lower()
        self.opt_channel_scale_clamp_min = _validate_finite_float(
            "ParoConfig",
            "opt_channel_scale_clamp_min",
            self.opt_channel_scale_clamp_min,
            minimum=0.0,
        )
        self.opt_channel_scale_clamp_max = _validate_finite_float(
            "ParoConfig",
            "opt_channel_scale_clamp_max",
            self.opt_channel_scale_clamp_max,
            minimum=0.0,
        )
        if self.opt_rotation_epochs < 0 or self.opt_finetune_epochs < 0:
            raise ValueError("ParoConfig: optimization epochs must be non-negative.")
        if self.opt_train_samples <= 0 or self.opt_validation_samples <= 0:
            raise ValueError("ParoConfig: optimization sample counts must be positive.")
        if self.opt_batch_size <= 0:
            raise ValueError("ParoConfig: `opt_batch_size` must be positive.")
        if self.opt_rotation_lr <= 0 or self.opt_weight_lr <= 0 or self.opt_quantizer_lr <= 0:
            raise ValueError("ParoConfig: optimization learning rates must be positive.")
        if not (0.0 < self.opt_pair_ratio <= 0.5):
            raise ValueError("ParoConfig: `opt_pair_ratio` must be in the interval (0, 0.5].")
        if self.opt_optimizer not in {"adamw", "adam", "sgd"}:
            raise ValueError("ParoConfig: `opt_optimizer` must be one of {'adamw', 'adam', 'sgd'}.")
        if self.opt_weight_decay < 0:
            raise ValueError("ParoConfig: `opt_weight_decay` must be non-negative.")
        if self.opt_eps <= 0:
            raise ValueError("ParoConfig: `opt_eps` must be positive.")
        if not all(0.0 <= beta < 1.0 for beta in self.opt_betas):
            raise ValueError("ParoConfig: `opt_betas` values must be in the interval [0, 1).")
        if self.opt_sgd_momentum < 0:
            raise ValueError("ParoConfig: `opt_sgd_momentum` must be non-negative.")
        if self.opt_sgd_dampening < 0:
            raise ValueError("ParoConfig: `opt_sgd_dampening` must be non-negative.")
        if self.opt_sgd_nesterov and self.opt_sgd_momentum <= 0:
            raise ValueError("ParoConfig: `opt_sgd_nesterov=True` requires `opt_sgd_momentum > 0`.")
        if self.opt_sgd_nesterov and self.opt_sgd_dampening != 0:
            raise ValueError("ParoConfig: `opt_sgd_nesterov=True` requires `opt_sgd_dampening == 0`.")
        if self.opt_scope not in {"module", "compute_block", "layer"}:
            raise ValueError("ParoConfig: `opt_scope` must be one of {'module', 'compute_block', 'layer'}.")
        if self.opt_stage_impl not in {"fast", "reference"}:
            raise ValueError("ParoConfig: `opt_stage_impl` must be one of {'fast', 'reference'}.")
        if self.opt_pair_impl not in {"fast", "reference"}:
            raise ValueError("ParoConfig: `opt_pair_impl` must be one of {'fast', 'reference'}.")
        if self.opt_quantizer_impl not in {"fast", "reference"}:
            raise ValueError("ParoConfig: `opt_quantizer_impl` must be one of {'fast', 'reference'}.")
        if self.opt_channel_scale_clamp_min <= 0 or self.opt_channel_scale_clamp_max <= 0:
            raise ValueError("ParoConfig: scale clamp bounds must be positive.")
        if self.opt_channel_scale_clamp_min >= self.opt_channel_scale_clamp_max:
            raise ValueError(
                "ParoConfig: `opt_channel_scale_clamp_min` must be smaller than "
                "`opt_channel_scale_clamp_max`."
            )
        self._validate_dynamic_module_scope()

    def _validate_dynamic_module_scope(self) -> None:
        """Reject per-module Paro keys this run cannot apply (#5573).

        `dynamic` accepts every known quantize field, but the grouped scopes
        run one optimizer over a whole layer/compute block. A per-module
        optimizer-stage value there used to be written to
        `quantize_config.json` and silently replaced by the global setting.
        """

        if not self.dynamic:
            return
        scope_keys = []
        shared_keys = []
        for pattern, rule in self.dynamic.items():
            if not isinstance(rule, Mapping):
                continue
            for key, value in rule.items():
                if value is None:
                    # Explicit `None` inherits the top-level value, so it is
                    # not a per-module setting to reject (#5659).
                    continue
                canonical = QUANT_CONFIG_ARG_SYNONYMS.get(key, key)
                if canonical == "opt_scope":
                    scope_keys.append(f"`dynamic[{pattern!r}].{key}`")
                elif canonical in PARO_GROUPED_SCOPE_SHARED_DYNAMIC_KEYS:
                    shared_keys.append(f"`dynamic[{pattern!r}].{key}`")
        if scope_keys:
            raise ValueError(
                "ParoConfig: " + ", ".join(scope_keys) + " is not a per-module option: "
                "`opt_scope` selects the processor-wide optimization mode. Set it at the top level."
            )
        if shared_keys and self.opt_scope != "module":
            raise ValueError(
                "ParoConfig: " + ", ".join(shared_keys) + " cannot be applied per module with "
                f"`opt_scope='{self.opt_scope}'`, which runs one optimizer over the whole group. "
                "Use `opt_scope='module'` or set the value at the top level. Per-module keys "
                "this scope applies: " + ", ".join(sorted(PARO_PER_MODULE_DYNAMIC_KEYS)) + "."
            )

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {
            "kernel": resolve_kernel_config(self),
            "krot": self.krot,
        }

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        out["zero_point"] = not self.sym
        out["sym"] = self.sym
        out["krot"] = self.krot
        out["gsq"] = asdict(self.gsq) if self.gsq is not None else None


@dataclass
class QQQConfig(GPTQConfig):
    method: METHOD = field(default=METHOD.QQQ)
    format: FORMAT = field(default=FORMAT.QQQ)

    _METHOD = METHOD.QQQ
    _EXPORT_FORMATS = QQQ_EXPORT_FORMATS
    _FACTORY_FORMATS = QQQ_EXPORT_FORMATS
    # QQQ's packed runtime has contiguous 128-column group scales and no
    # g_idx buffer, so GPTQ-style activation reordering cannot be
    # represented in the checkpoint.
    _DEFAULT_DESC_ACT = False

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        super()._update_output_payload(out)
        # vLLM's QQQ config loader reads the weight width from ``wbits``.
        # Keep ``bits`` as well for GPTQModel and other Hugging Face consumers.
        out["wbits"] = serialize_quant_bits(self.bits)

    def __post_init__(self):
        super().__post_init__()

        if self.desc_act:
            if self.group_size == -1:
                # v7.6.0 and earlier defaulted `desc_act` to True and wrote it
                # even for per-channel checkpoints. One group per output row
                # has no activation permutation to store, so the stale flag is
                # a no-op and must not reject a checkpoint those releases
                # wrote (#6179).
                log.info(
                    "QQQConfig: `desc_act=True` has no effect with `group_size=-1`; "
                    "normalizing it to False."
                )
                self.desc_act = False
            else:
                raise ValueError(
                    "QQQConfig: `desc_act=True` is not supported by the QQQ runtime; "
                    "use `desc_act=False`."
                )

        for layer, override in (self.dynamic or {}).items():
            if not isinstance(override, dict) or not bool(override.get("desc_act")):
                continue
            layer_group_size = override.get("group_size", self.group_size)
            if layer_group_size is None:
                layer_group_size = self.group_size
            if int(layer_group_size) == -1:
                log.info(
                    f"QQQConfig: `desc_act=True` has no effect with `group_size=-1`; "
                    f"normalizing layer `{layer}` to `desc_act=False`."
                )
                override["desc_act"] = False
            else:
                raise ValueError(
                    f"QQQConfig: `desc_act=True` is not supported by the QQQ runtime; "
                    f"layer `{layer}` must use `desc_act=False`."
                )


VPTQ_VALID_BITS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)


def _normalize_vptq_vector_lens(value: Union[List[int], Tuple[int, int]]) -> List[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("VPTQConfig: `vector_lens` must be a 2-item list/tuple `[outlier_vector_len, vector_len]`.")

    vector_lens = [int(item) for item in value]
    outlier_vector_len, vector_len = vector_lens
    if vector_len <= 0:
        raise ValueError("VPTQConfig: `vector_lens[1]` must be a positive integer.")
    if outlier_vector_len == 0 or outlier_vector_len < -1:
        raise ValueError("VPTQConfig: `vector_lens[0]` must be `-1` (disabled) or a positive integer.")
    return vector_lens


def _normalize_vptq_centroids(value: Union[List[int], Tuple[int, int]], name: str) -> List[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"VPTQConfig: `{name}` must be a 2-item list/tuple `[outlier, main]`.")

    centroids = [int(item) for item in value]
    for index, item in enumerate(centroids):
        if item == -1:
            continue
        if item < 1 or (item & (item - 1)) != 0:
            raise ValueError(
                f"VPTQConfig: `{name}[{index}]` must be `-1` (disabled) or a power-of-two positive integer, got `{item}`."
            )
    return centroids


@dataclass
class VPTQConfig(GPTQConfig):
    """Configuration for VPTQ (Vector Post-Training Quantization).

    VPTQ splits each weight matrix column (the `out_features` axis) into
    sub-vectors of `vector_lens[1]` elements, quantizes every sub-vector with a
    per-codebook nearest-centroid lookup, optionally refines the result with a
    residual codebook, and finally applies the GPTQ error-propagation rule with
    the module Hessian so quantization error is compensated across columns.

    `bits` is derived from the codebook sizes and vector length; it is a
    nominal bits-per-weight label used for logging and kernel selection, not a
    storage parameter. Configure `vector_lens`, `num_centroids`, and
    `num_res_centroids` instead of setting `bits` directly.
    """

    method: METHOD = field(default=METHOD.VPTQ)
    format: FORMAT = field(default=FORMAT.VPTQ)
    # `bits` is derived; the relaxed choices list keeps the nominal bpw label
    # (e.g. 1.5 -> 2) valid for small vector codebooks.
    bits: int = field(default=2, metadata={"choices": list(VPTQ_VALID_BITS)})
    # [outlier_vector_len, vector_len]; -1 disables the outlier codebook
    vector_lens: Union[List[int], Tuple[int, int]] = field(default_factory=lambda: [-1, 8])
    # [outlier_num_centroids, num_centroids]; -1 disables the codebook
    num_centroids: Union[List[int], Tuple[int, int]] = field(default_factory=lambda: [-1, 4096])
    # [outlier_num_res_centroids, num_res_centroids]; -1 disables the residual codebook
    num_res_centroids: Union[List[int], Tuple[int, int]] = field(default_factory=lambda: [-1, 16])
    # percentage of input channels assigned to the outlier codebook
    npercent: float = field(default=0.0)
    # number of input channels per codebook; -1 lets group_num decide (single codebook)
    group_size: int = field(default=-1)
    # number of codebooks for the non-outlier channels; -1 lets group_size decide
    group_num: int = field(default=-1)
    # weighted k-means sample weighting: "" (uniform) or "hessian"
    kmeans_mode: str = field(default="hessian")
    kmeans_iters: int = field(default=100)
    kmeans_tol: float = field(default=1e-5)
    kmeans_seed: int = field(default=0)
    # per-channel min/max normalization applied before vector quantization
    enable_norm: bool = field(default=False)
    norm_dim: int = field(default=0)
    # reorder input channels by descending Hessian diagonal before quantization
    enable_perm: bool = field(default=False)
    # GPTQ error-propagation block size and damping
    block_size: int = field(default=128)
    percdamp: float = field(default=0.01)

    _METHOD = METHOD.VPTQ
    _EXPORT_FORMATS = VPTQ_EXPORT_FORMATS
    _FACTORY_FORMATS = VPTQ_EXPORT_FORMATS
    _OUTPUT_FIELDS = (
        "sym", "vector_lens", "num_centroids", "num_res_centroids", "npercent", "group_num", "kmeans_mode",
        "kmeans_iters", "kmeans_tol", "kmeans_seed", "enable_norm", "norm_dim", "enable_perm", "block_size",
        "percdamp",
    )

    def _derive_bits(self) -> int:
        import math

        vector_len = int(self.vector_lens[1])
        num_centroids = int(self.num_centroids[1])
        num_res_centroids = int(self.num_res_centroids[1])

        index_bits = math.log2(num_centroids)
        if num_res_centroids > 1:
            index_bits += math.log2(num_res_centroids)
        return max(VPTQ_VALID_BITS[0], min(VPTQ_VALID_BITS[-1], math.ceil(index_bits / vector_len)))

    def _normalize_bits_field(
        self,
        bits_value,
        checkpoint_format: FORMAT,
        *,
        field: str = "bits",
    ):
        del checkpoint_format
        derived = self._derive_bits()
        if bits_value is not None:
            normalized = _normalize_quant_bits(
                bits_value,
                field=field,
                valid_bit_widths=self.supported_bit_widths(),
                method=self.method,
            )
            if quant_bits_width(normalized) != derived:
                log.info(
                    f"VPTQConfig: `bits` is derived from the codebook configuration; "
                    f"ignoring `bits={bits_value}` and using `bits={derived}`."
                )
        return derived

    def _normalize_dynamic_layer_config(
        self,
        layer_name: str,
        layer_dict: Dict[str, Any],
        *,
        valid_bit_widths: List[int],
        checkpoint_format: FORMAT,
    ) -> None:
        del valid_bit_widths, checkpoint_format
        unsupported = sorted(key for key in layer_dict)
        if unsupported:
            raise ValueError(
                f"VPTQConfig: dynamic overrides for layer `{layer_name}` are not supported; "
                f"got `{unsupported}`. Configure `vector_lens`/`num_centroids`/`num_res_centroids` globally."
            )

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {
            "kernel": resolve_kernel_config(self),
            "vector_lens": list(self.vector_lens),
            "num_centroids": list(self.num_centroids),
            "num_res_centroids": list(self.num_res_centroids),
            "npercent": self.npercent,
            "group_num": self.group_num,
            "kmeans_mode": self.kmeans_mode,
            "kmeans_iters": self.kmeans_iters,
            "kmeans_tol": self.kmeans_tol,
            "kmeans_seed": self.kmeans_seed,
            "enable_norm": self.enable_norm,
            "norm_dim": self.norm_dim,
            "enable_perm": self.enable_perm,
            "block_size": self.block_size,
            "percdamp": self.percdamp,
        }

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        # `_OUTPUT_FIELDS` holds every VPTQ key; VPTQ writes none of GPTQ's GSQ keys.
        return None

    def __post_init__(self):
        self.vector_lens = _normalize_vptq_vector_lens(self.vector_lens)
        self.num_centroids = _normalize_vptq_centroids(self.num_centroids, "num_centroids")
        self.num_res_centroids = _normalize_vptq_centroids(self.num_res_centroids, "num_res_centroids")

        if self.num_centroids[1] < 2:
            raise ValueError(
                "VPTQConfig: `num_centroids[1]` must be a power-of-two integer of at least 2, "
                "so the main codebook needs at least one index bit."
            )
        if self.num_res_centroids[1] == 1:
            raise ValueError(
                "VPTQConfig: `num_res_centroids[1]` must be -1 (disabled) or a power-of-two "
                "integer of at least 2; a one-entry residual codebook has no index bits and "
                "cannot be packed."
            )
        # `NaN`/`inf` are false against every bound below, so they used to pass
        # as "no outlier channels" / "one codebook" / "no seed" and the run
        # silently used a different recipe than the caller asked for (#5437).
        self.npercent = _validate_finite_float(
            "VPTQConfig", "npercent", self.npercent, minimum=0.0
        )
        self.group_num = _validate_smooth_int("VPTQConfig", "group_num", self.group_num)
        self.kmeans_iters = _validate_smooth_int("VPTQConfig", "kmeans_iters", self.kmeans_iters)
        self.kmeans_seed = _validate_smooth_int("VPTQConfig", "kmeans_seed", self.kmeans_seed)
        self.block_size = _validate_smooth_int("VPTQConfig", "block_size", self.block_size)
        if self.npercent < 0:
            raise ValueError("VPTQConfig: `npercent` must be greater than or equal to 0.")
        if self.npercent > 0 and self.vector_lens[0] <= 0:
            raise ValueError("VPTQConfig: `npercent` > 0 requires `vector_lens[0]` > 0.")
        if self.npercent > 0 and self.num_centroids[0] < 2:
            raise ValueError("VPTQConfig: `npercent` > 0 requires `num_centroids[0]` of at least 2.")
        if self.num_res_centroids[0] != -1:
            raise ValueError(
                "VPTQConfig: residual codebooks for the outlier group are not supported; "
                "set `num_res_centroids[0]` to -1."
            )
        index_bits = vptq_index_bits(self.num_centroids[1])
        if self.num_res_centroids[1] > 1:
            index_bits += vptq_index_bits(self.num_res_centroids[1])
        if index_bits > 32:
            raise ValueError(
                f"VPTQConfig: `num_centroids[1]`/`num_res_centroids[1]` need {index_bits} index bits; "
                "the packed index stream supports at most 32."
            )
        if self.group_num != -1 and self.group_num < 1:
            raise ValueError("VPTQConfig: `group_num` must be `-1` or a positive integer.")
        if self.group_num != -1 and self.group_size != -1:
            raise ValueError("VPTQConfig: `group_num` and `group_size` cannot both be set.")
        if self.kmeans_mode not in ("", "hessian"):
            raise ValueError(f"VPTQConfig: unsupported `kmeans_mode` `{self.kmeans_mode}`.")
        if self.kmeans_iters < 1:
            raise ValueError("VPTQConfig: `kmeans_iters` must be a positive integer.")
        if not 0 < self.kmeans_tol < 1:
            raise ValueError("VPTQConfig: `kmeans_tol` must be between 0 and 1.")
        if self.norm_dim not in (0, 1):
            raise ValueError("VPTQConfig: `norm_dim` must be `0` or `1`.")
        if self.block_size < 1:
            raise ValueError("VPTQConfig: `block_size` must be a positive integer.")
        if not 0 <= self.percdamp < 1:
            raise ValueError("VPTQConfig: `percdamp` must be between 0 and 1.")
        if self.dynamic:
            for layer, override in self.dynamic.items():
                if override is False:
                    continue
                if not isinstance(override, dict):
                    raise ValueError(
                        f"VPTQConfig: dynamic entry for `{layer}` must be `False` or a dict of overrides."
                    )

        super().__post_init__()


@dataclass
class MacaqConfig(PreProcessorConfig):
    """Configuration for MACaQ MXFP4 (W4A4) quantization.

    MACaQ is Huawei CSL's model-agnostic calibrated quantizer
    (https://github.com/huawei-csl/MACaQ, Apache-2.0; arXiv:2611.10649).
    It quantizes weights to OCP MXFP4 (E2M1 values with one E8M0 scale per
    32-element block) and, at inference, applies the same D1 balance and
    32-wide block-Hadamard transform to activations before a block-scaled
    E2M1 GEMM.

    The defaults follow the reference recipe: 32-wide MXFP4 groups, a 32-wide
    block-Hadamard, the H-weighted exponent screen over offsets ``(1, 0, -1)``,
    and up to 256 greedy flip sweeps with a ``1.0`` ridge.
    """

    bits: int = field(default=4, metadata={"choices": [4]})
    method: METHOD = field(default=METHOD.MACAQ)
    format: FORMAT = field(default=FORMAT.MXFP4_MACAQ)
    # MXFP4 always uses 32 values per E8M0 scale.
    group_size: int = field(default=32)
    block_size: int = field(default=32)
    desc_act: Optional[bool] = field(default=False)
    # Block-Hadamard width. 32 matches the MXFP4 scale group and enables the
    # fused rotate+quantize Triton kernel; larger powers of two are supported.
    had_block: int = field(default=32)
    # Per-layer rotation of weights and activations. `hadamard` (default)
    # applies the `had_block`-wide block Hadamard and stores `BH`. `none`
    # trades accuracy for faster inference: quantization stays in the
    # original frame and no `BH` is stored. With `pre_mode="none"` as well,
    # layers hold only E2M1 nibbles and E8M0 scales, so the checkpoint format
    # is plain `mxfp4` and the W4A16 forward is a plain MXFP4 matmul that
    # also exports to stock MLX. Expect higher quantization error than with
    # the rotation, most of all for W4A4 where it suppresses activation
    # outliers. Layers read this from the quant config, not from tensors.
    # This replaces the inherited model-wide `rotation`, which MACaQ does not
    # use (see `model_rotation`).
    rotation: Optional[str] = field(default="hadamard", metadata={"choices": list(MACAQ_ROTATIONS)})
    # Greedy single-level flip refinement in the fixed Hessian metric.
    do_flip: bool = field(default=True)
    n_flip_iters: int = field(default=256)
    fast_flip: bool = field(default=True)
    # Compile the repeated sweep on supported NVIDIA CUDA or ROCm gfx1201.
    compile_flip: bool = field(default=True)
    ridge: float = field(default=1.0)
    # D1 activation-aware diagonal pre-scale.
    pre_mode: str = field(default="balance")
    pre_alpha: float = field(default=0.75)
    # Hessian-weighted per-(row, block) E8M0 exponent screen.
    exp_screen: bool = field(default=True)
    exp_offsets: Tuple[int, ...] = field(default=(1, 0, -1))
    # Runtime activation precision. `w4a4` uses the native MXFP4 GEMM;
    # `w4a16` keeps bf16 activations and only stores 4-bit weights.
    activation_precision: str = field(default="w4a4")

    _DYNAMIC_FIELDS = frozenset({
        "had_block", "rotation", "do_flip", "n_flip_iters", "fast_flip", "compile_flip", "ridge",
        "pre_mode", "pre_alpha", "exp_screen", "exp_offsets",
        "activation_precision",
    })

    _METHOD = METHOD.MACAQ
    _EXPORT_FORMATS = MACAQ_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False
    # `__post_init__` derives the exact format from `rotation`/`pre_mode`.
    _FACTORY_FORMATS = MACAQ_EXPORT_FORMATS
    _OUTPUT_FIELDS = (
        "sym", "block_size", "had_block", "do_flip", "n_flip_iters", "fast_flip", "compile_flip", "ridge",
        "pre_mode", "pre_alpha", "exp_screen", "exp_offsets", "activation_precision",
    )

    @property
    def model_rotation(self) -> Optional[str]:
        # `rotation` is MACaQ's own per-layer transform, applied by its
        # quantizer and kernels; nothing is rotated model-wide.
        return None

    def calculate_bits_per_weight(self):
        bpw = 4.0 + 8.0 / self.block_size
        log.info(
            f"Estimated Quantization BPW (bits per weight): {bpw:.4f} bpw, "
            f"based on [MXFP4 E2M1: 4 bits, E8M0 scale: 8 bits / {self.block_size}]"
        )

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {
            "kernel": resolve_kernel_config(self),
            "block_size": self.block_size,
            "had_block": self.had_block,
            "activation_precision": self.activation_precision,
            "pre_mode": self.pre_mode,
            "pre_alpha": self.pre_alpha,
            "rotation": self.rotation,
        }

    def checkpoint_format_for_settings(self) -> FORMAT:
        """`mxfp4` when no quantized module stores an activation transform.

        A module with `rotation="none"` and `pre_mode="none"` holds only the
        packed E2M1 nibbles and E8M0 scales, which is plain OCP MXFP4. If the
        base settings or any `dynamic` override keep `BH` or `pre_scale`, the
        checkpoint is `mxfp4_macaq`.
        """

        def plain(rotation, pre_mode) -> bool:
            return (str(rotation).strip().lower() == "none"
                    and str(pre_mode).strip().lower() == "none")

        if not plain(self.rotation, self.pre_mode):
            return FORMAT.MXFP4_MACAQ
        for pattern, override in (self.dynamic or {}).items():
            if isinstance(pattern, str) and pattern.startswith("-:"):
                continue
            override = override or {}
            if not plain(override.get("rotation", self.rotation), override.get("pre_mode", self.pre_mode)):
                return FORMAT.MXFP4_MACAQ
        return FORMAT.MXFP4

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        # MACaQ's `rotation` is its own per-layer transform, not the
        # model-wide one. Keep the shared `rotation` key null so earlier
        # releases (which treat it as model-wide) keep loading new
        # checkpoints (#4225).
        out[MACAQ_ROTATION_FIELD] = self.rotation

    def __post_init__(self):
        # MACaQ forces `sym=True` below, so the shared validator in
        # `super().__post_init__()` would only ever see the forced value. Validate
        # the caller's input first so `sym="False"` (or any other non-bool) is
        # rejected instead of being silently replaced (#4668).
        self._validate_bool_fields()
        if self.dynamic is not None:
            # `dynamic={pattern: False}` is the documented exclusion form. The
            # shared normalizer only understands a `-:` rule with a dict
            # payload, so translate the boolean before it runs.
            translated = {}
            for pattern, override in self.dynamic.items():
                if override is False:
                    if isinstance(pattern, str):
                        raw = pattern[2:] if pattern.startswith(("-:", "+:")) else pattern
                        pattern = f"-:{raw}"
                    override = {}
                translated[pattern] = override
            self.dynamic = translated
        for pattern, override in (self.dynamic or {}).items():
            if not isinstance(override, dict):
                raise ValueError(f"MacaqConfig: dynamic rule `{pattern}` must be False or a dictionary.")
            unknown = set(override) - self._DYNAMIC_FIELDS
            if unknown:
                raise ValueError(
                    f"MacaqConfig: unsupported dynamic keys for `{pattern}`: {sorted(unknown)}."
                )
        self.pre_mode = str(self.pre_mode).strip().lower()
        self.activation_precision = str(self.activation_precision).strip().lower()
        if self.exp_offsets is None:
            self.exp_offsets = ()
        elif isinstance(self.exp_offsets, str):
            self.exp_offsets = tuple(int(part) for part in self.exp_offsets.split(",") if part.strip())
        else:
            self.exp_offsets = tuple(int(part) for part in self.exp_offsets)

        self.block_size = int(self.block_size)
        self.had_block = int(self.had_block)
        # Checkpoints written before `rotation` was configurable store `null`
        # (the inherited default) and were always block-Hadamard rotated.
        self.rotation = "hadamard" if self.rotation is None else str(self.rotation).strip().lower()
        self.n_flip_iters = int(self.n_flip_iters)
        # `ridge` is applied only when `ridge > 0`, so a `NaN` silently turned
        # the flip refinement off while the run reported success (#5437).
        self.ridge = _validate_finite_float(
            "MacaqConfig", "ridge", self.ridge, minimum=0.0
        )
        self.pre_alpha = float(self.pre_alpha)
        self.do_flip = bool(self.do_flip)
        self.fast_flip = bool(self.fast_flip)
        self.compile_flip = bool(self.compile_flip)
        self.exp_screen = bool(self.exp_screen)

        if self.block_size != 32:
            raise ValueError("MacaqConfig: OCP MXFP4 requires `block_size=32`.")
        if self.had_block <= 0 or self.had_block & (self.had_block - 1):
            raise ValueError("MacaqConfig: `had_block` must be a positive power of two.")
        if self.had_block < 32:
            raise ValueError("MacaqConfig: `had_block` must be at least 32.")
        if self.n_flip_iters < 0:
            raise ValueError("MacaqConfig: `n_flip_iters` must be non-negative.")
        if self.ridge < 0:
            raise ValueError("MacaqConfig: `ridge` must be non-negative.")
        if self.rotation not in MACAQ_ROTATIONS:
            raise ValueError("MacaqConfig: `rotation` must be `hadamard` or `none`.")
        if self.pre_mode not in ("none", "balance"):
            raise ValueError("MacaqConfig: `pre_mode` must be `none` or `balance`.")
        if not 0.0 <= self.pre_alpha <= 1.0:
            raise ValueError("MacaqConfig: `pre_alpha` must be between 0 and 1.")
        if not self.exp_offsets:
            raise ValueError("MacaqConfig: `exp_offsets` must contain at least one offset.")
        if self.activation_precision not in ("w4a4", "w4a16"):
            raise ValueError("MacaqConfig: `activation_precision` must be `w4a4` or `w4a16`.")

        if self.lm_head:
            raise ValueError("MacaqConfig: MACaQ does not quantize the LM head.")
        # Both fields are forced to the MXFP4 constants below, so a `NaN`/`inf`
        # or a different value used to be replaced without a word (#5437).
        # Reject anything that is not the MXFP4 setting first.
        self.group_size = _validate_group_size("MacaqConfig", self.group_size)
        # -1 is the shared "unset" sentinel; MXFP4 fixes the real value to the
        # E8M0 block width. Anything else is a caller error.
        if self.group_size not in (-1, self.block_size):
            raise ValueError(
                f"MacaqConfig: OCP MXFP4 requires `group_size={self.block_size}` "
                f"(the E8M0 block width), got {self.group_size}."
            )
        if self.bits != 4:
            raise ValueError(f"MacaqConfig: OCP MXFP4 requires `bits=4`, got {self.bits!r}.")
        self.group_size = self.block_size
        self.bits = 4
        self.desc_act = False
        self.sym = True
        self.format = self.checkpoint_format_for_settings()
        super().__post_init__()


NVFP4_SCALE_SELECTORS: Tuple[str, ...] = ("schur_replay", "max")


@dataclass
class NVFP4Config(PreProcessorConfig):
    """Configuration for NVFP4 weight-only quantization (W4A16).

    NVFP4 stores E2M1 weights with one E4M3 block scale per 16 values and a
    per-tensor FP32 multiplier. The solve is GPTQ's sequential
    error-feedback recursion; the block scale of every 16-column group is
    chosen by Schur Replay (arXiv:2609.36654) or by the max-scaled baseline.

    ``scale_selector="schur_replay"`` scores a proposal-centered window of
    the 126-point E4M3 grid by replaying the group under each candidate and
    keeping the old scale whenever it ties or wins from the same group-entry
    weights.

    Activation-order (`desc_act`) and static groups are rejected: the NVFP4
    block scale is bound to 16 consecutive input columns, and a global
    permutation would break that layout.
    """

    bits: int = field(default=4, metadata={"choices": [4]})
    method: METHOD = field(default=METHOD.NVFP4)
    format: FORMAT = field(default=FORMAT.NVFP4)
    # NVFP4 fixes the block width at 16, so the group size follows it.
    group_size: int = field(default=16)
    block_size: int = field(default=16)
    desc_act: Optional[bool] = field(default=False)
    sym: bool = field(default=True)
    # Schur Replay selector: `schur_replay` (paper) or `max` (baseline).
    scale_selector: str = field(default="schur_replay", metadata={"choices": list(NVFP4_SCALE_SELECTORS)})
    # Half-width of the E4M3 candidate window around the proposal.
    half_window: int = field(default=4)
    # Fixed-code proposal iterations.
    iterations: int = field(default=3)
    # Hessian damping, relative to the mean diagonal.
    damp_percent: float = field(default=0.01)

    _DYNAMIC_FIELDS = frozenset({
        "scale_selector", "half_window", "iterations", "damp_percent",
    })

    _FACTORY_METHOD = METHOD.NVFP4
    _METHOD = METHOD.NVFP4
    _FACTORY_FORMATS = NVFP4_EXPORT_FORMATS

    @property
    def model_rotation(self) -> Optional[str]:
        # NVFP4 stores no activation transform; nothing is rotated model-wide.
        return None

    def allowed_quant_methods(self) -> Tuple[METHOD, ...]:
        return (METHOD.NVFP4,)

    def supported_export_formats(self) -> Tuple[FORMAT, ...]:
        return NVFP4_EXPORT_FORMATS

    def default_desc_act(self) -> bool:
        return False

    def uses_weight_only_lifecycle(self) -> bool:
        return False

    def calculate_bits_per_weight(self):
        bpw = 4.0 + 8.0 / self.block_size
        log.info(
            f"Estimated Quantization BPW (bits per weight): {bpw:.4f} bpw, "
            f"based on [NVFP4 E2M1: 4 bits, E4M3 scale: 8 bits / {self.block_size}]"
        )

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {
            "kernel": resolve_kernel_config(self),
            "block_size": self.block_size,
        }

    def checkpoint_format_for_settings(self) -> FORMAT:
        return FORMAT.NVFP4

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        out["sym"] = self.sym
        out["block_size"] = self.block_size
        out["scale_selector"] = self.scale_selector
        out["half_window"] = self.half_window
        out["iterations"] = self.iterations
        out["damp_percent"] = self.damp_percent

    def __post_init__(self):
        self._validate_bool_fields()
        self.scale_selector = str(self.scale_selector).strip().lower()
        if self.scale_selector not in NVFP4_SCALE_SELECTORS:
            raise ValueError(
                f"NVFP4Config: `scale_selector` must be one of "
                f"{list(NVFP4_SCALE_SELECTORS)}, got {self.scale_selector!r}."
            )
        self.block_size = int(self.block_size)
        self.half_window = int(self.half_window)
        self.iterations = int(self.iterations)
        if self.block_size != 16:
            raise ValueError("NVFP4Config: the format fixes `block_size=16`.")
        if not 0 <= self.half_window <= 32:
            raise ValueError("NVFP4Config: `half_window` must be between 0 and 32.")
        if self.iterations < 1:
            raise ValueError("NVFP4Config: `iterations` must be at least 1.")
        self.damp_percent = _validate_finite_float(
            "NVFP4Config", "damp_percent", self.damp_percent, minimum=0.0
        )
        if self.lm_head:
            raise ValueError("NVFP4Config: NVFP4 does not quantize the LM head.")
        self.group_size = _validate_group_size("NVFP4Config", self.group_size)
        if self.group_size not in (-1, self.block_size):
            raise ValueError(
                f"NVFP4Config: NVFP4 requires `group_size={self.block_size}` "
                f"(the E4M3 block width), got {self.group_size}."
            )
        if self.bits != 4:
            raise ValueError(f"NVFP4Config: NVFP4 requires `bits=4`, got {self.bits!r}.")
        if self.desc_act:
            raise ValueError(
                "NVFP4Config: `desc_act=True` is not supported. The NVFP4 block "
                "scale covers 16 consecutive input columns, so a global "
                "activation-order permutation would break the checkpoint layout."
            )
        self.group_size = self.block_size
        self.bits = 4
        self.desc_act = False
        self.sym = True
        self.format = self.checkpoint_format_for_settings()
        super().__post_init__()


@dataclass
class FP8Config(PreProcessorConfig):
    """Load-only descriptor for a production FP8 checkpoint.

    GPT-QModel no longer quantizes or exports FP8. This config exists only to
    describe an existing checkpoint so the loader can decode and run it. New
    FP8 checkpoints are not produced here: use a production FP8 checkpoint
    (transformers ``FineGrainedFP8`` / DeepSeek / Qwen block scales, or NVIDIA
    ModelOpt per-tensor scales) and quantize to GPTQ/AWQ/RTN if a GPT-QModel
    layout is required.

    The row/tensor inverse-scale layouts that earlier GPT-QModel releases
    invented are still readable for backward compatibility, but they are not a
    supported output.
    """

    bits: int = field(default=8, metadata={"choices": [8]})
    method: METHOD = field(default=METHOD.FP8)
    format: Optional[str] = field(default="float8_e4m3fn")
    group_size: int = field(default=-1)
    desc_act: Optional[bool] = field(default=False)
    weight_scale_method: str = field(default="tensor")
    weight_block_size: Optional[Union[List[int], Tuple[int, int]]] = field(default=None)
    weight_scale_semantics: str = field(default="multiplier")

    _METHOD = METHOD.FP8
    _EXPORT_FORMATS = FP8_FORMATS
    _DEFAULT_DESC_ACT = False
    _WEIGHT_ONLY_LIFECYCLE = True
    _LOAD_ONLY = True
    _FACTORY_KWARGS_NORMALIZER = staticmethod(_normalize_fp8_kwargs)
    _OUTPUT_FIELDS = ("weight_scale_method", "weight_block_size", "weight_scale_semantics")

    def _resolve_checkpoint_format(self) -> FORMAT:
        self.format = _normalize_fp8_fmt(self.format)
        return FORMAT.FP8

    def __post_init__(self):
        self._normalize_preprocessor_state()
        super().__post_init__()

        if self.bits != 8:
            raise ValueError("FP8Config: `bits` must be `8`.")

        if self.method != METHOD.FP8:
            raise ValueError("FP8Config: `method` must be `fp8`.")

        self.group_size = -1
        self.desc_act = False
        self.sym = True

        self.format = _normalize_fp8_fmt(self.format)
        block_size = _normalize_fp8_weight_block_size(self.weight_block_size)
        self.weight_scale_method = _normalize_fp8_weight_scale_method(
            self.weight_scale_method,
            weight_block_size=block_size,
        )
        self.weight_block_size = list(block_size) if block_size is not None else None
        self.weight_scale_semantics = _normalize_fp8_scale_semantics(self.weight_scale_semantics)

        if self.dynamic is not None:
            self.dynamic = {
                **{k: v for k, v in self.dynamic.items() if k.startswith('-')},
                **{k: v for k, v in self.dynamic.items() if not k.startswith('-')},
            }
            for layer, layer_dict in self.dynamic.items():
                _validate_dynamic_layer_keys(self, layer, layer_dict)
                _validate_dynamic_smoothers(self, layer, layer_dict)
                _validate_dynamic_applied_options(self, layer, layer_dict)
                self._normalize_dynamic_layer_config(
                    layer,
                    layer_dict,
                    valid_bit_widths=[8],
                    checkpoint_format=FORMAT.FP8,
                )

    def _normalize_dynamic_layer_config(
        self,
        layer_name: str,
        layer_dict: Dict[str, Any],
        *,
        valid_bit_widths: List[int],
        checkpoint_format: FORMAT,
    ) -> None:
        _validate_dynamic_numeric_overrides(self, layer_name, layer_dict)
        del valid_bit_widths, checkpoint_format
        _validate_dynamic_boolean_overrides(self, layer_name, layer_dict)
        if "bits" in layer_dict:
            layer_dict["bits"] = _normalize_quant_bits(
                layer_dict["bits"],
                format_value=FORMAT.FP8,
                field=f"dynamic['{layer_name}'].bits",
                valid_bit_widths=METHOD_SUPPORTED_BITS[METHOD.FP8],
                method=METHOD.FP8,
            )
        if "group_size" in layer_dict and layer_dict["group_size"] not in (-1, None):
            raise ValueError("FP8Config: `group_size` is not used; keep it at `-1`.")

        explicit_block_size = "weight_block_size" in layer_dict
        block_size = _normalize_fp8_weight_block_size(layer_dict.get("weight_block_size"))
        raw_format = layer_dict.get(FORMAT_FIELD_CODE, layer_dict.get("fmt"))
        if raw_format is not None:
            layer_dict[FORMAT_FIELD_CODE] = _normalize_fp8_fmt(raw_format)
        layer_dict.pop("fmt", None)
        method_override_present = "weight_scale_method" in layer_dict
        if method_override_present or explicit_block_size:
            if explicit_block_size:
                effective_block_size = block_size
            elif str(layer_dict.get("weight_scale_method", "")).strip().lower() == "block":
                # A per-module `block` rule without its own size keeps the
                # global block size.
                effective_block_size = _normalize_fp8_weight_block_size(self.weight_block_size)
            else:
                effective_block_size = None
            layer_dict["weight_scale_method"] = _normalize_fp8_weight_scale_method(
                layer_dict.get("weight_scale_method"),
                weight_block_size=effective_block_size,
            )
            # Materialize the effective pair: a `row` rule must not inherit the
            # global `weight_block_size` in the per-module clone.
            layer_dict["weight_block_size"] = (
                list(effective_block_size) if effective_block_size is not None else None
            )
        if "weight_scale_semantics" in layer_dict:
            layer_dict["weight_scale_semantics"] = _normalize_fp8_scale_semantics(
                layer_dict["weight_scale_semantics"]
            )

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {
            "kernel": resolve_kernel_config(self),
            "format": self.format,
            "weight_scale_method": self.weight_scale_method,
            "weight_block_size": self.weight_block_size,
            "weight_scale_semantics": self.weight_scale_semantics,
        }


@dataclass
class CPTCConfig(PreProcessorConfig):
    """Computed Permutation Trellis Coding with optional two-sided calibration."""

    bits: int = field(default=4, metadata={"choices": list(METHOD_SUPPORTED_BITS[METHOD.CPTC])})
    method: METHOD = field(default=METHOD.CPTC)
    format: FORMAT = field(default=FORMAT.CPTC)
    group_size: int = field(default=-1)
    desc_act: Optional[bool] = field(default=False)
    trellis_depth: int = field(default=16)
    table_q: int = field(default=6)
    block_size: int = field(default=128)
    yaqa: bool = field(default=False)
    yaqa_seed: int = field(default=0)

    _METHOD = METHOD.CPTC
    _DEFAULT_DESC_ACT = False
    _WEIGHT_ONLY_LIFECYCLE = True

    def requires_calibration_dataset(self) -> bool:
        return self.yaqa

    def __post_init__(self):
        super().__post_init__()
        if self.group_size != -1 or self.desc_act or not self.sym:
            raise ValueError("CPTCConfig requires group_size=-1, desc_act=False and sym=True")
        if type(self.yaqa) is not bool or type(self.yaqa_seed) is not int or not 0 <= self.yaqa_seed < 2**32:
            raise ValueError("CPTCConfig requires a boolean yaqa and a 32-bit unsigned yaqa_seed")
        CPTCSpec(self.bits, self.trellis_depth, self.table_q, self.block_size)

    def _normalize_dynamic_layer_config(self, layer_name, layer_dict, **kwargs):
        super()._normalize_dynamic_layer_config(layer_name, layer_dict, **kwargs)
        for key in ("trellis_depth", "table_q", "block_size", "format", "yaqa", "yaqa_seed"):
            if key in layer_dict:
                raise ValueError(f"CPTCConfig: `dynamic['{layer_name}'].{key}` must be set globally")
        if (layer_dict.get("group_size", -1) != -1 or layer_dict.get("desc_act", False)
                or not layer_dict.get("sym", True) or _has_smoother(layer_dict.get("smooth"))
                or _has_smoother(layer_dict.get("smoother"))):
            raise ValueError(f"CPTCConfig: unsupported group size, symmetry, activation order or smoother for `{layer_name}`")
        CPTCSpec(layer_dict.get("bits", self.bits), self.trellis_depth, self.table_q, self.block_size)

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {
            "trellis_depth": self.trellis_depth,
            "table_q": self.table_q,
            "block_size": self.block_size,
            "yaqa": self.yaqa,
            "yaqa_seed": self.yaqa_seed,
            "kernel": resolve_kernel_config(self),
        }

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        out.update(trellis_depth=self.trellis_depth, table_q=self.table_q, block_size=self.block_size)
        if self.yaqa:
            out.update(yaqa=self.yaqa, yaqa_seed=self.yaqa_seed)
        out["sym"] = self.sym


@dataclass
class NF12Config(PreProcessorConfig):
    """Configuration for NF12 (NyoomFloat12, tiled layout).

    NF12 is a lossless 12-bit encoding of BF16 weights from Together AI's
    NyoomFloat12 paper, implemented by AlpinDale at
    https://github.com/dphnAI/nf12. This implementation uses that library's
    tiled bit/memory layout, which is not byte compatible with the paper's
    layout.

    Quantization casts weights to BF16 (the only lossy step) and then encodes
    them exactly. Inference stores only the packed bytes and escape table.
    """

    bits: int = field(default=12, metadata={"choices": [12]})
    method: METHOD = field(default=METHOD.NF12)
    format: FORMAT = field(default=FORMAT.NF12)
    group_size: int = field(default=-1)
    desc_act: Optional[bool] = field(default=False)
    # Force one exponent base for every module (0..120). None searches for the
    # base with the fewest escaped groups, as the format specifies.
    exp_base: Optional[int] = field(default=None)

    _METHOD = METHOD.NF12
    _EXPORT_FORMATS = NF12_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False
    _WEIGHT_ONLY_LIFECYCLE = True
    _FACTORY_FORMATS = NF12_EXPORT_FORMATS

    def _resolve_checkpoint_format(self) -> FORMAT:
        return FORMAT.NF12

    def _normalize_dynamic_layer_config(
        self,
        layer_name: str,
        layer_dict: Dict[str, Any],
        *,
        valid_bit_widths: List[int],
        checkpoint_format: FORMAT,
    ) -> None:
        _validate_dynamic_numeric_overrides(self, layer_name, layer_dict)
        del valid_bit_widths, checkpoint_format
        if not isinstance(layer_dict, dict):
            return
        if "bits" in layer_dict and int(layer_dict["bits"]) != 12:
            raise ValueError(f"NF12Config: layer `{layer_name}` only supports 12-bit weights.")
        if "group_size" in layer_dict and layer_dict["group_size"] not in (-1, None):
            raise ValueError("NF12Config: `group_size` is not used; keep it at `-1`.")
        if "exp_base" in layer_dict:
            raise ValueError(
                "NF12Config: per-layer `exp_base` is not supported; set it globally."
            )

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {"exp_base": self.exp_base, "kernel": resolve_kernel_config(self)}

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        out["exp_base"] = self.exp_base
        # NF12 is lossless, so symmetry is not a user-tunable choice.
        out["sym"] = True

    def __post_init__(self):
        super().__post_init__()
        if self.method != METHOD.NF12:
            raise ValueError("NF12Config: `method` must be `nf12`.")
        self.format = FORMAT.NF12
        self.group_size = -1
        self.desc_act = False
        self.sym = True
        if self.exp_base is not None:
            if not isinstance(self.exp_base, int) or not 0 <= self.exp_base <= 120:
                raise ValueError("NF12Config: `exp_base` must be None or an integer in [0, 120].")


@dataclass
class TTBlockfloatConfig(PreProcessorConfig):
    """Configuration for Tenstorrent native block-float weights.

    The Tenstorrent accelerator stores weights as blocks of 16 values that
    share one exponent, with a fixed number of mantissa bits per value:
    ``bf4_b`` keeps 2 and ``bf8_b`` keeps 6. A checkpoint in this
    format is already in the layout the hardware unpacks, so inference reads
    the stored codes directly instead of unpacking an INT4 GPTQ layout.

    ``bits`` applies to the decoder linears. ``embed_bits`` covers the tied
    input embedding / output head, which uses the wider 8-bit format because a
    vocabulary-sized matrix tolerates far less relative error than a decoder
    projection.

    This is an **inference-only** format. The grid solve that produces it runs
    in ``scripts/tt_quantize_blockfloat.py`` and writes codes directly, so there
    is no looper processor that can pack a dense model into it; the method is
    listed in ``QUANTIZE_BLACK_LIST`` and ``quantize()`` refuses it. What this
    config exists for is describing a checkpoint to the loader.
    """

    bits: int = field(default=4, metadata={"choices": [4, 8]})
    method: METHOD = field(default=METHOD.TT_BLOCKFLOAT)
    format: FORMAT = field(default=FORMAT.TT_BLOCKFLOAT)
    # One shared exponent covers this many consecutive input features. The
    # hardware format fixes the value at 16; a checkpoint that disagrees
    # cannot be fed to a device kernel.
    block: int = field(default=16, metadata={"choices": [16]})
    group_size: int = field(default=16)
    desc_act: Optional[bool] = field(default=False)
    # Width of the tied embedding / output head payload.
    embed_bits: int = field(default=8, metadata={"choices": [4, 8]})

    _METHOD = METHOD.TT_BLOCKFLOAT
    _EXPORT_FORMATS = TT_BLOCKFLOAT_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False
    # Describes the storage family (weights only, no activation quantization),
    # not an admission to run a packing chain: the method is blacklisted from
    # quantization, so no run plan is ever built for it.
    _WEIGHT_ONLY_LIFECYCLE = True
    _FACTORY_FORMATS = TT_BLOCKFLOAT_EXPORT_FORMATS

    def _resolve_checkpoint_format(self) -> FORMAT:
        return FORMAT.TT_BLOCKFLOAT

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {"block": self.block, "kernel": resolve_kernel_config(self)}

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        out["block"] = self.block
        out["embed_bits"] = self.embed_bits
        # A block-float block always carries one shared exponent, so symmetry
        # is a property of the format rather than a user choice.
        out["sym"] = True

    def __post_init__(self):
        super().__post_init__()
        if self.method != METHOD.TT_BLOCKFLOAT:
            raise ValueError("TTBlockfloatConfig: `method` must be `tt-blockfloat`.")
        if int(self.block) != 16:
            raise ValueError(
                f"TTBlockfloatConfig: `block` must be 16, got {self.block}; the "
                "hardware stores one exponent per 16 values."
            )
        if int(self.embed_bits) not in (4, 8):
            raise ValueError(
                f"TTBlockfloatConfig: `embed_bits` must be 4 or 8, got {self.embed_bits}."
            )
        self.format = FORMAT.TT_BLOCKFLOAT
        self.group_size = 16
        self.desc_act = False
        self.sym = True


@dataclass
class BitsAndBytesConfig(PreProcessorConfig):
    bits: int = field(default=4, metadata={"choices": [4, 8]})
    method: METHOD = field(default=METHOD.BITSANDBYTES)
    format: Optional[str] = field(default=None)
    group_size: int = field(default=-1)
    desc_act: Optional[bool] = field(default=False)
    block_size: int = field(default=64)
    compress_statistics: bool = field(default=True)

    _METHOD = METHOD.BITSANDBYTES
    _EXPORT_FORMATS = BITSANDBYTES_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False
    _WEIGHT_ONLY_LIFECYCLE = True
    _FACTORY_KWARGS_NORMALIZER = staticmethod(_normalize_bitsandbytes_kwargs)
    _OUTPUT_FIELDS = ("block_size", "compress_statistics")

    def _resolve_checkpoint_format(self) -> FORMAT:
        bits = _normalize_quant_bits(
            self.bits,
            field="bits",
            valid_bit_widths=METHOD_SUPPORTED_BITS[METHOD.BITSANDBYTES],
            method=METHOD.BITSANDBYTES,
        )
        self.format = _normalize_bitsandbytes_format(self.format, bits=bits)
        return FORMAT.BITSANDBYTES

    def __post_init__(self):
        self._normalize_preprocessor_state()
        super().__post_init__()

        if self.bits not in {4, 8}:
            raise ValueError("BitsAndBytesConfig: `bits` must be `4` or `8`.")
        if self.method != METHOD.BITSANDBYTES:
            raise ValueError("BitsAndBytesConfig: `method` must be `bitsandbytes`.")

        self.group_size = -1
        self.desc_act = False
        self.sym = True

        self.format = _normalize_bitsandbytes_format(self.format, bits=int(self.bits))
        self.block_size = _normalize_bitsandbytes_block_size(self.block_size)
        self.compress_statistics = bool(self.compress_statistics)

        if self.dynamic is not None:
            self.dynamic = {
                **{k: v for k, v in self.dynamic.items() if k.startswith('-')},
                **{k: v for k, v in self.dynamic.items() if not k.startswith('-')},
            }
            for layer, layer_dict in self.dynamic.items():
                _validate_dynamic_layer_keys(self, layer, layer_dict)
                _validate_dynamic_smoothers(self, layer, layer_dict)
                _validate_dynamic_applied_options(self, layer, layer_dict)
                self._normalize_dynamic_layer_config(
                    layer,
                    layer_dict,
                    valid_bit_widths=[4, 8],
                    checkpoint_format=FORMAT.BITSANDBYTES,
                )

    def _normalize_dynamic_layer_config(
        self,
        layer_name: str,
        layer_dict: Dict[str, Any],
        *,
        valid_bit_widths: List[int],
        checkpoint_format: FORMAT,
    ) -> None:
        _validate_dynamic_numeric_overrides(self, layer_name, layer_dict)
        del valid_bit_widths, checkpoint_format
        _validate_dynamic_boolean_overrides(self, layer_name, layer_dict)
        if "bits" in layer_dict:
            layer_dict["bits"] = _normalize_quant_bits(
                layer_dict["bits"],
                format_value=FORMAT.BITSANDBYTES,
                field=f"dynamic['{layer_name}'].bits",
                valid_bit_widths=METHOD_SUPPORTED_BITS[METHOD.BITSANDBYTES],
                method=METHOD.BITSANDBYTES,
            )
        if "group_size" in layer_dict and layer_dict["group_size"] not in (-1, None):
            raise ValueError("BitsAndBytesConfig: `group_size` is not used; keep it at `-1`.")
        if "desc_act" in layer_dict and bool(layer_dict["desc_act"]):
            raise ValueError("BitsAndBytesConfig: `desc_act` is not supported.")
        if "sym" in layer_dict and layer_dict["sym"] is not True:
            raise ValueError("BitsAndBytesConfig: `sym` must stay `True`.")
        dynamic_bits = _normalize_quant_bits(
            layer_dict.get("bits", self.bits),
            format_value=FORMAT.BITSANDBYTES,
            field=f"dynamic['{layer_name}'].bits",
            valid_bit_widths=METHOD_SUPPORTED_BITS[METHOD.BITSANDBYTES],
            method=METHOD.BITSANDBYTES,
        )
        raw_format = layer_dict.get(FORMAT_FIELD_CODE, layer_dict.get("bnb_quant_type"))
        if raw_format is not None:
            layer_dict[FORMAT_FIELD_CODE] = _normalize_bitsandbytes_format(raw_format, bits=dynamic_bits)
        else:
            # A bits-only rule inherits the global subtype, which may not exist
            # at the new width (`nf4` has no 8-bit form). Materialize the
            # effective subtype here so the per-module clone does not inherit
            # an invalid one; an 8-bit module always resolves to `int8`.
            effective_bits = quant_bits_width(dynamic_bits)
            try:
                effective_format = _normalize_bitsandbytes_format(self.format, bits=effective_bits)
            except ValueError:
                effective_format = _normalize_bitsandbytes_format(None, bits=effective_bits)
            if effective_format != self.format:
                layer_dict[FORMAT_FIELD_CODE] = effective_format
        layer_dict.pop("bnb_quant_type", None)
        if "block_size" in layer_dict or "bnb_block_size" in layer_dict:
            layer_dict["block_size"] = _normalize_bitsandbytes_block_size(
                layer_dict.get("block_size", layer_dict.get("bnb_block_size"))
            )
        layer_dict.pop("bnb_block_size", None)
        if "compress_statistics" in layer_dict or "bnb_compress_statistics" in layer_dict:
            # `_validate_dynamic_boolean_overrides` already rejected a string
            # like `"False"`; keep the real bool instead of re-coercing it.
            layer_dict["compress_statistics"] = layer_dict.get(
                "compress_statistics", layer_dict.get("bnb_compress_statistics")
            )
        layer_dict.pop("bnb_compress_statistics", None)

    def quant_linear_init_kwargs(self) -> Dict[str, Any]:
        return {
            "kernel": resolve_kernel_config(self),
            "format": self.format,
            "block_size": self.block_size,
            "compress_statistics": self.compress_statistics,
        }

    @property
    def bnb_quant_type(self) -> str:
        return self.format

    @bnb_quant_type.setter
    def bnb_quant_type(self, value: str) -> None:
        self.format = _normalize_bitsandbytes_format(value, bits=int(self.bits))

    @property
    def bnb_block_size(self) -> int:
        return self.block_size

    @bnb_block_size.setter
    def bnb_block_size(self, value: int) -> None:
        self.block_size = _normalize_bitsandbytes_block_size(value)

    @property
    def bnb_compress_statistics(self) -> bool:
        return self.compress_statistics

    @bnb_compress_statistics.setter
    def bnb_compress_statistics(self, value: bool) -> None:
        self.compress_statistics = bool(value)

@dataclass
class EXL3Config(PreProcessorConfig):
    bits: int | float = field(default=3)
    method: METHOD = field(default=METHOD.EXL3)
    format: FORMAT = field(default=FORMAT.EXL3)
    group_size: int = field(default=-1)
    desc_act: Optional[bool] = field(default=False)
    head_bits: Optional[int | float] = field(default=None)
    # `None` means "not requested". `head_bits` then implies head
    # quantization for an untied head (#6224), while a tied head warns and
    # keeps the embedding (#6347). An explicit `False` opts out and must
    # survive a save/load round-trip of a tied-head run; an explicit `True`
    # keeps the hard tied-head error.
    lm_head: Optional[bool] = field(default=None)
    out_scales: Optional[str] = field(default="auto")
    codebook: str = field(default="mcg")
    tensor_storage: Optional[Dict[str, Any]] = field(default=None)
    calibration: Optional[Dict[str, int]] = field(default=None)
    module_include: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Positive regex allowlist of module names eligible for EXL3 quantization."},
    )

    # Whether `head_bits` implied `lm_head=True` (rather than the caller
    # asking for the head). `None` until `__post_init__` first resolves it so
    # a deepcopy/re-init keeps the original decision (#6347).
    _head_bits_implied_lm_head: Optional[bool] = field(
        default=None, init=False, repr=False, compare=False
    )

    # EXL3 has no per-group size, activation reordering, symmetric toggle or
    # MSE search. The implicit `lm_head` rule injected by ModuleLooper carries
    # the GPTQ defaults; keep only the EXL3 bits/head_bits semantics and drop
    # the rest before validation and serialization (#6216).
    _UNUSED_DYNAMIC_KEYS: ClassVar[Tuple[str, ...]] = ("group_size", "sym", "desc_act", "mse")

    _METHOD = METHOD.EXL3
    _EXPORT_FORMATS = EXL3_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False
    _FACTORY_FORMATS = EXL3_EXPORT_FORMATS
    # `bits` replaces the shared serialized width in place: integer rates keep the
    # JSON integer type used by existing readers, half rates the exact mul1 tile width.
    _OUTPUT_FIELDS = ("bits", "head_bits", "out_scales", "codebook", "tensor_storage", "calibration", "module_include")
    _STRIP_META_KEYS = _EXECUTION_ONLY_META_KEYS

    @classmethod
    def _drop_unused_dynamic_keys(cls, layer_dict: Any) -> None:
        if not isinstance(layer_dict, Mapping):
            return
        for key in cls._UNUSED_DYNAMIC_KEYS:
            layer_dict.pop(key, None)

    def _validate_unused_dynamic_keys(self, layer_name: str, layer_dict: Any) -> None:
        """Validate the numeric EXL3-unused keys before they are dropped (#6362).

        #6216 drops `group_size`/`sym`/`desc_act`/`mse` so the implicit GPTQ
        `lm_head` rule still loads, but dropping a value must not turn a
        non-finite one into a silent accept: `NaN`/`inf` is a caller error
        exactly like it is for `bits`/`head_bits` (#5437).
        """

        if not isinstance(layer_dict, Mapping):
            return
        pending = {key: layer_dict[key] for key in self._UNUSED_DYNAMIC_KEYS if key in layer_dict}
        if pending:
            _validate_dynamic_numeric_overrides(self, layer_name, pending)

    @property
    def runtime_bits(self) -> int | float:
        return self.bits

    def _normalize_bits_field(
        self,
        bits_value,
        checkpoint_format: FORMAT,
        *,
        field: str = "bits",
    ):
        return _normalize_exl3_bits(bits_value, codebook=self.codebook, field=field)

    def _normalize_dynamic_layer_config(
        self,
        layer_name: str,
        layer_dict: Dict[str, Any],
        *,
        valid_bit_widths: List[int],
        checkpoint_format: FORMAT,
    ) -> None:
        self._validate_unused_dynamic_keys(layer_name, layer_dict)
        self._drop_unused_dynamic_keys(layer_dict)
        _validate_dynamic_numeric_overrides(self, layer_name, layer_dict)
        del valid_bit_widths, checkpoint_format
        codebook = str(layer_dict.get("codebook") or self.codebook).strip().lower()
        if layer_dict.get("codebook") is not None:
            layer_dict["codebook"] = codebook
        for key, value in layer_dict.items():
            if key == "bits":
                layer_dict[key] = _normalize_exl3_bits(
                    value, codebook=codebook, field=f"dynamic['{layer_name}'].bits"
                )
            elif key == "head_bits":
                layer_dict[key] = (
                    None
                    if value is None
                    else _normalize_exl3_bits(value, codebook=codebook, field=f"dynamic['{layer_name}'].head_bits")
                )

    def __post_init__(self):
        if self._head_bits_implied_lm_head is None:
            self._head_bits_implied_lm_head = (
                self.lm_head is None and self.head_bits is not None
            )
        if self.lm_head is None:
            self.lm_head = False
        self._normalize_preprocessor_state()
        # EXL3 does not delegate to BaseQuantizeConfig.__post_init__, so it
        # must run the serialization normalisation explicitly. Without it
        # `to_dict()` sees raw strings/dicts for auto_dtype_cast, telemetry,
        # and mse, and loaded checkpoints fail on re-save.
        self._normalize_serialization_fields()
        self._validate_bool_fields()
        self.method = _normalize_quant_method(self.method)
        self.format = _normalize_format(self.format)
        self.pack_dtype = _normalize_pack_dtype(self.pack_dtype)
        self.codebook = str(self.codebook).strip().lower()
        if self.codebook not in (*EXL3_CODEBOOK_MARKERS, "3inst"):
            raise ValueError(
                "EXL3Config: `codebook` must be one of `mcg`, `mul1`, `q4nx`, `r4nx`, or `3inst`."
            )

        self.bits = _normalize_exl3_bits(self.bits, codebook=self.codebook, field="bits")

        if self.method != METHOD.EXL3:
            raise ValueError("EXL3Config: `method` must be `exl3`.")
        if self.format != FORMAT.EXL3:
            raise ValueError("EXL3Config: `format` must be `exl3`.")

        # `group_size` is unused here and is forced to -1 below, but a
        # `NaN`/`inf`/non-integer is still a caller error rather than
        # something to drop silently (#5437).
        self.group_size = _validate_group_size("EXL3Config", self.group_size)
        self.group_size = -1
        self.desc_act = False
        self.sym = True

        self.fallback = _normalize_fallback(self.fallback)

        if self.dynamic is not None:
            self.dynamic = {
                **{k: v for k, v in self.dynamic.items() if k.startswith('-')},
                **{k: v for k, v in self.dynamic.items() if not k.startswith('-')},
            }
            for layer, layer_dict in self.dynamic.items():
                self._validate_unused_dynamic_keys(layer, layer_dict)
                self._drop_unused_dynamic_keys(layer_dict)
                _validate_dynamic_layer_keys(self, layer, layer_dict)
                _validate_dynamic_smoothers(self, layer, layer_dict)
                _validate_dynamic_applied_options(self, layer, layer_dict)
                self._normalize_dynamic_layer_config(
                    layer,
                    layer_dict,
                    valid_bit_widths=[],
                    checkpoint_format=FORMAT.EXL3,
                )

        if self.head_bits is not None:
            # The model definition supplies the output head path. When a rule
            # could change its codebook, check the rate here and the pair when
            # the processor resolves that module.
            head_codebook = self.codebook
            if any(
                not pattern.startswith("-:") and rule.get("codebook") not in (None, self.codebook)
                for pattern, rule in (self.dynamic or {}).items()
            ):
                head_codebook = None
            self.head_bits = _normalize_exl3_bits(self.head_bits, codebook=head_codebook, field="head_bits")
            # `head_bits` is EXL3's request to quantize the output head
            # (matching exllamav3). The looper visits the head only when
            # `lm_head` is true, so leaving the default False would log and
            # persist a head rate that never changed a weight (#6224).
            # The request is only implied: a tied head cannot honor it, and
            # `ModuleLooper`/`BaseQModel.quantize` resolves the implication
            # against the loaded model before any calibration work (#6347).
            if self._head_bits_implied_lm_head:
                self.lm_head = True
            elif not self.lm_head:
                # An explicit `lm_head=False` wins over `head_bits`, but the
                # recorded rate must not look like it was applied (#6347).
                log.info(
                    "EXL3: `head_bits=%s` is recorded but not applied because "
                    "`lm_head=False`.",
                    self.head_bits,
                )

        if self.out_scales is not None:
            normalized_out_scales = str(self.out_scales).strip().lower()
            out_scale_aliases = {
                "always": "always",
                "true": "always",
                "never": "never",
                "false": "never",
                "auto": "auto",
                "none": "auto",
            }
            if normalized_out_scales not in out_scale_aliases:
                raise ValueError("EXL3Config: `out_scales` must be one of `always`, `never`, or `auto`.")
            self.out_scales = out_scale_aliases[normalized_out_scales]

        if self.tensor_storage is not None and not isinstance(self.tensor_storage, dict):
            raise ValueError("EXL3Config: `tensor_storage` must be a dictionary when provided.")
        if self.calibration is not None:
            if not isinstance(self.calibration, dict):
                raise ValueError("EXL3Config: `calibration` must be a dictionary when provided.")
            self.calibration = {
                str(key): int(value)
                for key, value in self.calibration.items()
            }

        if self.module_include is not None:
            if not isinstance(self.module_include, (list, tuple)) or not self.module_include:
                raise ValueError("EXL3Config: `module_include` must be a non-empty list of regex patterns.")
            normalized_patterns = []
            for pattern in self.module_include:
                if not isinstance(pattern, str) or not pattern.strip():
                    raise ValueError("EXL3Config: every `module_include` entry must be a non-empty string.")
                normalized_patterns.append(pattern.strip())
            self.module_include = normalized_patterns
            _get_module_include_patterns(tuple(self.module_include))

        self.meta = _normalize_meta(self.meta)

        self.adapter = normalize_adapter(self.adapter)

        # A rotated model is only loadable and only correct on the GPTQ
        # layouts; reject the option before any run starts (issue #4666).
        validate_rotation_format(self)

        # EXL3 does not delegate to `BaseQuantizeConfig.__post_init__`, so it
        # must refuse an ignored smoother explicitly (issue #5302).
        validate_smoother_support(self)
        validate_applied_options(self)

        # Rotation fuses orthogonal transforms into the weights and requires
        # materialized tensors; meta-device/shell loading cannot be used.
        if self.model_rotation and self.offload_to_disk:
            log.warn(f"{self.__class__.__name__}: `rotation` is incompatible with `offload_to_disk`; disabling disk offload.")
            self.offload_to_disk = False

        self._ensure_offload_temp_dir()

        self.dense_vram_strategy = _normalize_dense_vram_strategy(self.dense_vram_strategy)
        self.dense_vram_strategy_devices = _normalize_strategy_devices(
            self.dense_vram_strategy_devices,
            field_name="dense_vram_strategy_devices",
        )
        self.moe_vram_strategy = _normalize_moe_vram_strategy(self.moe_vram_strategy)
        self.moe_vram_strategy_devices = _normalize_strategy_devices(
            self.moe_vram_strategy_devices,
            field_name="moe_vram_strategy_devices",
        )
        self.gc_mode = _normalize_gc_mode(self.gc_mode)
        self.moe = _normalize_moe_config(self.moe)
        self.p2p = _normalize_p2p_config(self.p2p)
        self.kernel = _normalize_kernel_config(self.kernel)
        self._normalize_runtime_config()

    def to_dict(self):
        """Serialize portable EXL3 checkpoint metadata (see `_EXECUTION_ONLY_META_KEYS`)."""

        # ModuleLooper injects the GPTQ-style implicit `lm_head` rule after
        # construction. Strip the EXL3-unused keys here as well so the saved
        # config can be loaded and re-saved (#6216).
        if self.dynamic is not None:
            for rule in self.dynamic.values():
                self._drop_unused_dynamic_keys(rule)
        return super().to_dict()

    def module_is_included(self, module_name: str) -> bool:
        """Return whether a module passes the positive EXL3 allowlist."""

        if self.module_include is None:
            return True
        return any(
            pattern.match(module_name)
            for pattern in _get_module_include_patterns(tuple(self.module_include))
        )

    def calculate_bits_per_weight(self):
        if not self.lm_head or self.head_bits is None:
            log.info(
                "Estimated Quantization BPW (bits per weight): %s bpw, based on [bits: %s]",
                self.bits,
                self.bits,
            )
            return
        log.info(
            "Estimated Quantization BPW (bits per weight): %s bpw, based on [bits: %s, head_bits: %s]",
            self.bits,
            self.bits,
            self.head_bits,
        )

    def resolve_tied_lm_head(self, tied: bool) -> bool:
        """Resolve the head request against the model's real weight tying.

        ``head_bits`` implies ``lm_head=True``, but a tied output head shares
        its storage with the input embedding and cannot be packed separately.
        When only ``head_bits`` asked for the head, warn with the reason and
        the opt-in, then withdraw the implied request so the run keeps the
        tied head and the saved config records ``lm_head=False``. An explicit
        ``lm_head=True`` remains a hard error (#6347).

        Returns the effective ``lm_head`` value.
        """

        if not self.lm_head or not tied:
            return self.lm_head
        if self.head_bits is not None and self._head_bits_implied_lm_head:
            log.warn(
                "EXL3: `head_bits=%s` cannot be applied because `lm_head` is tied to "
                "the input embeddings (`lm_head.weight` shares its weight with "
                "`embed_tokens.weight`). The tied head will stay with the embedding "
                "and is not quantized. To quantize the head at `head_bits`, untie the "
                "model before `quantize()` (`model.config.tie_word_embeddings = False` "
                "and replace `lm_head.weight` with a copy of the embedding), or load a "
                "checkpoint whose head is untied. Set `head_bits=None` to disable this "
                "warning.",
                self.head_bits,
            )
            self.lm_head = False
            # The implied request is resolved; a later re-init must not turn it
            # back on (for example after the looper has already warned).
            self._head_bits_implied_lm_head = False
            return False
        raise NotImplementedError(
            "quantization of `lm_head` layer with tied weights is not supported. "
            "Untie the model weights before quantization."
        )

@dataclass
class RTNConfig(PreProcessorConfig):
    method: METHOD = field(default=METHOD.GPTQ)
    format: FORMAT = field(default=FORMAT.GPTQ)
    gsq: Optional[GSQConfig] = field(default=None)

    _METHOD = METHOD.GPTQ
    _EXPORT_FORMATS = RTN_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False
    _WEIGHT_ONLY_LIFECYCLE = True
    _FACTORY_KWARGS_NORMALIZER = staticmethod(_normalize_rtn_kwargs)

    def __post_init__(self):
        super().__post_init__()
        self.gsq = normalize_gsq_config(self.gsq)
        if self.gsq is not None and self.gsq.enabled:
            if self.format not in (FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GEMM, FORMAT.GEMV,
                                   FORMAT.GEMV_FAST, FORMAT.LLM_AWQ):
                raise ValueError("RTNConfig: GSQ requires scalar GPTQ or AWQ export")
            if self.format in (FORMAT.GEMM, FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ) and self.bits != 4:
                raise ValueError("RTNConfig: AWQ GSQ requires 4 bits")

    def _update_output_payload(self, out: Dict[str, Any]) -> None:
        out["sym"] = self.sym
        out["gsq"] = asdict(self.gsq) if self.gsq is not None else None

    def _update_meta_payload(self, meta_payload: Dict[str, Any]) -> None:
        super()._update_meta_payload(meta_payload)
        meta_payload["weight_only"] = {
            "smooth": _serialize_smooth_method(self.smooth),
        }


def _normalize_sinq_kwargs(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a SINQ payload, including legacy ``weight_only`` knobs."""

    normalized = _normalize_rtn_kwargs(payload)
    weight_only = payload.get("weight_only")
    if isinstance(weight_only, dict):
        for key in ("sinkhorn_iters", "kurtosis_threshold", "tiling_mode"):
            if key in weight_only and key not in normalized:
                normalized[key] = weight_only[key]
    return normalized


@dataclass
class SINQConfig(RTNConfig):
    """Calibration-free SINQ weight-only quantization.

    SINQ normalizes each weight tile with a Sinkhorn-Knopp-style row/column
    standard-deviation pass, then quantizes the normalized tile with the
    ordinary affine RTN grid. The input-side column scale is stored as the
    ``sinq_scale`` checkpoint tensor and folded into the decoded weight by
    :class:`~gptqmodel.nn_modules.qlinear.sinq.SinqLinear`.

    The native checkpoint reuses GPT-QModel's GPTQ-shaped packing
    (``qweight`` / ``qzeros`` / ``scales`` / ``g_idx``) plus ``sinq_scale``.
    It is not the official Transformers SINQ layout (``W_q`` / ``meta``), so
    the published ``quant_method`` is ``gptqmodel_sinq``.
    """

    bits: int = field(default=4, metadata={"choices": [2, 3, 4, 8]})
    group_size: int = field(default=64)
    method: METHOD = field(default=METHOD.SINQ)
    format: FORMAT = field(default=FORMAT.SINQ)
    sym: bool = field(default=False)
    desc_act: Optional[bool] = field(default=False)
    sinkhorn_iters: int = field(default=16)
    kurtosis_threshold: Optional[float] = field(default=5.0)
    tiling_mode: str = field(default="1d")

    _METHOD = METHOD.SINQ
    _EXPORT_FORMATS = SINQ_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False
    _WEIGHT_ONLY_LIFECYCLE = True
    _OUTPUT_FIELDS = ("sinkhorn_iters", "kurtosis_threshold", "tiling_mode")
    _FACTORY_FORMATS = (FORMAT.SINQ,)
    _FACTORY_KWARGS_NORMALIZER = staticmethod(_normalize_sinq_kwargs)

    def __post_init__(self):
        # SINQ owns the normalization and consumes the affine RTN grid
        # directly. The RTN smoother, GSQ and MSE shrink search would either
        # double-transform the weights or change the grid, so force them off
        # before the shared validation runs.
        self.gsq = None
        self.smooth = None
        self.smoother = None
        self.sym = False
        self.desc_act = False
        # Dropping the caller's ``mse`` must not drop its validation (#6362):
        # NaN/inf is a caller error even for an option SINQ does not apply.
        _normalize_mse(self.mse)
        self.mse = MSEConfig(norm=0.0)
        super().__post_init__()

        if self.method != METHOD.SINQ:
            raise ValueError(
                f"SINQConfig: `method` must be `{METHOD.SINQ.value}`, got `{self.method}`."
            )
        if self.format != FORMAT.SINQ:
            raise ValueError(
                f"SINQConfig: `format` must be `{FORMAT.SINQ.value}`, got `{self.format}`."
            )
        if self.bits not in METHOD_SUPPORTED_BITS[METHOD.SINQ]:
            raise ValueError(
                f"SINQConfig: `bits` must be one of {METHOD_SUPPORTED_BITS[METHOD.SINQ]}, "
                f"got {self.bits}."
            )
        if self.group_size not in SINQ_SUPPORTED_GROUP_SIZES:
            raise ValueError(
                "SINQConfig: `group_size` must be one of "
                f"{SINQ_SUPPORTED_GROUP_SIZES}, got {self.group_size}."
            )
        if self.pack_dtype != torch.int32:
            raise ValueError("SINQConfig: `pack_dtype` must be `torch.int32`.")
        if self.rotation is not None:
            raise ValueError("SINQConfig: `rotation` is not supported by SINQ.")
        if self.activation is not None:
            raise ValueError("SINQConfig: activation quantization is not supported by SINQ.")
        if type(self.sinkhorn_iters) is not int or self.sinkhorn_iters <= 0:
            raise ValueError(
                f"SINQConfig: `sinkhorn_iters` must be a positive integer, got {self.sinkhorn_iters!r}."
            )
        if self.kurtosis_threshold is not None:
            if isinstance(self.kurtosis_threshold, bool) or not isinstance(
                self.kurtosis_threshold, (int, float)
            ):
                raise TypeError(
                    "SINQConfig: `kurtosis_threshold` must be a number or None, "
                    f"got {type(self.kurtosis_threshold).__name__}."
                )
            self.kurtosis_threshold = float(self.kurtosis_threshold)
            if not math.isfinite(self.kurtosis_threshold) or self.kurtosis_threshold <= 0:
                raise ValueError(
                    "SINQConfig: `kurtosis_threshold` must be finite and positive, "
                    f"got {self.kurtosis_threshold!r}."
                )
        self.tiling_mode = str(self.tiling_mode).strip().lower()
        if self.tiling_mode != "1d":
            raise ValueError(
                f"SINQConfig: `tiling_mode` must be '1d' in this version, got {self.tiling_mode!r}."
            )

    def _normalize_dynamic_layer_config(
        self,
        layer_name: str,
        layer_dict: Dict[str, Any],
        *,
        valid_bit_widths: List[int],
        checkpoint_format: FORMAT,
    ) -> None:
        super()._normalize_dynamic_layer_config(
            layer_name,
            layer_dict,
            valid_bit_widths=valid_bit_widths,
            checkpoint_format=checkpoint_format,
        )
        for key, value in layer_dict.items():
            if key == "group_size" and value not in SINQ_SUPPORTED_GROUP_SIZES:
                raise ValueError(
                    f"SINQConfig: dynamic group_size for layer {layer_name!r} must be "
                    f"one of {SINQ_SUPPORTED_GROUP_SIZES}, got {value}."
                )
            if key in (
                "sym",
                "desc_act",
                "smooth",
                "smoother",
                "mse",
                "gsq",
                "sinkhorn_iters",
                "kurtosis_threshold",
                "tiling_mode",
            ):
                raise ValueError(
                    f"SINQConfig: dynamic override `{key}` is not supported for layer `{layer_name}`."
                )
            if key in (FORMAT_FIELD_CODE, FORMAT_FIELD_CHECKPOINT) and value != FORMAT.SINQ:
                raise ValueError(
                    f"SINQConfig: dynamic override `{key}` must stay `{FORMAT.SINQ.value}` "
                    f"for layer `{layer_name}`."
                )

    def _update_meta_payload(self, meta_payload: Dict[str, Any]) -> None:
        super()._update_meta_payload(meta_payload)
        meta_payload["weight_only"] = {
            "method": "sinq",
            "sinkhorn_iters": self.sinkhorn_iters,
            "kurtosis_threshold": self.kurtosis_threshold,
            "tiling_mode": self.tiling_mode,
        }


@dataclass
class GGUFConfig(PreProcessorConfig):
    bits: Union[int, str, GGUFBits] = field(default=4, metadata={"choices": [1, 2, 3, 4, 5, 6, 8]})
    format: Optional[str] = field(default=None)
    method: METHOD = field(default=METHOD.GGUF, init=False)
    group_size: int = field(default=-1, init=False, repr=False)
    desc_act: Optional[bool] = field(default=False, init=False, repr=False)
    sym: bool = field(default=True, init=False, repr=False)
    _gguf_bits: GGUFBits = field(init=False, repr=False, compare=False)

    _METHOD = METHOD.GGUF
    _EXPORT_FORMATS = GGUF_EXPORT_FORMATS
    _DEFAULT_DESC_ACT = False
    _WEIGHT_ONLY_LIFECYCLE = True
    _FACTORY_KWARGS_NORMALIZER = staticmethod(_normalize_gguf_kwargs)
    _STRIP_META_KEYS = ("fallback", *_EXECUTION_ONLY_META_KEYS)

    @property
    def runtime_bits(self) -> GGUFBits:
        return self._gguf_bits

    def _resolve_checkpoint_format(self) -> FORMAT:
        self.bits, self.format, self._gguf_bits = _normalize_gguf_config(self.bits, self.format)
        return FORMAT.GGUF

    def _normalize_bits_field(
        self,
        bits_value,
        checkpoint_format: FORMAT,
        *,
        field: str = "bits",
    ):
        normalized = _normalize_quant_bits(
            bits_value,
            format_value=FORMAT.GGUF,
            field=field,
            valid_bit_widths=self.supported_bit_widths(),
            method=self.method,
        )
        return normalized.bits if isinstance(normalized, GGUFBits) else normalized

    def _normalize_dynamic_layer_config(
        self,
        layer_name: str,
        layer_dict: Dict[str, Any],
        *,
        valid_bit_widths: List[int],
        checkpoint_format: FORMAT,
    ) -> None:
        _validate_dynamic_numeric_overrides(self, layer_name, layer_dict)
        _validate_dynamic_boolean_overrides(self, layer_name, layer_dict)
        bits_override_present = "bits" in layer_dict
        format_override_present = FORMAT_FIELD_CODE in layer_dict

        if bits_override_present or format_override_present:
            raw_bits = layer_dict.get("bits", self.bits)
            bits_implied_format = _gguf_bits_implies_format(raw_bits)
            if format_override_present:
                raw_format = layer_dict[FORMAT_FIELD_CODE]
            elif bits_implied_format:
                # The subtype already fixes the format. Inheriting the global
                # subtype here rejected the common Q4_K_M + Q6_K recipe with
                # "Unsupported GGUF combination".
                raw_format = None
            else:
                raw_format = self.format
            normalized_bits, normalized_format, normalized_runtime_bits = _normalize_gguf_config(raw_bits, raw_format)
            _warn_gguf_quality_alias(normalized_runtime_bits)

            layer_dict["bits"] = normalized_bits

            if format_override_present or bits_implied_format:
                layer_dict[FORMAT_FIELD_CODE] = normalized_format

            if quant_bits_width(normalized_runtime_bits) not in valid_bit_widths:
                raise ValueError(
                    f"QuantizeConfig: Layer `{layer_name}` only support quantization of `{valid_bit_widths}` bits."
                )

        if "group_size" in layer_dict and layer_dict["group_size"] != -1 and layer_dict["group_size"] <= 0:
            raise ValueError(_resolve_dynamic_group_size_error())

    def __post_init__(self):
        self._normalize_preprocessor_state()
        # GGUFConfig already normalized preprocessors above; skip the parent hook to
        # avoid running that normalization twice.
        BaseQuantizeConfig.__post_init__(self)
        self._gguf_bits = _gguf_bits_from_components(self.bits, self.format)
        _warn_gguf_quality_alias(self._gguf_bits)

    def to_dict(self):
        out = super().to_dict()
        out.pop(GROUP_SIZE_FIELD_CODE, None)
        out.pop("desc_act", None)
        out.pop(PACK_DTYPE_FIELD, None)
        return out

    def calculate_bits_per_weight(self):
        bits_name = self.runtime_bits.to_string()
        bpw = _GGUF_APPROX_BITS_PER_WEIGHT_BY_ALIAS.get(bits_name, float(quant_bits_width(self.runtime_bits)))
        log.info(
            f"Estimated Quantization BPW (bits per weight): {bpw} bpw, based on [bits: {self.bits}, format: {self.format}]"
        )

def clone_weight_only_config_for_module(
    qcfg: Union[RTNConfig, SINQConfig, GGUFConfig, FP8Config, BitsAndBytesConfig, CPTCConfig, NF12Config],
    module_full_name: str,
    *,
    resolved_cfg: Optional[ResolvedModuleConfig] = None,
) -> Optional[Union[RTNConfig, SINQConfig, GGUFConfig, FP8Config, BitsAndBytesConfig, CPTCConfig, NF12Config]]:
    resolved_cfg = resolved_cfg or qcfg.resolve_module_config(module_full_name)
    if resolved_cfg.excluded:
        return None

    qcfg_clone = copy.deepcopy(qcfg)

    if qcfg.dynamic is not None:
        smooth_override = resolved_cfg.get("smoother", None)
        if smooth_override is None:
            smooth_override = resolved_cfg.get("smooth", None)
        if smooth_override is not None:
            qcfg_clone.smoother = _normalize_smoother_config(smooth_override)
            qcfg_clone.smooth = qcfg_clone.resolve_smooth_method()

        if isinstance(qcfg_clone, GGUFConfig):
            dynamic_bits = resolved_cfg.get("bits", qcfg_clone.bits)
            dynamic_format = resolved_cfg.get(FORMAT_FIELD_CODE, qcfg_clone.format)
            qcfg_clone.bits, qcfg_clone.format, qcfg_clone._gguf_bits = _normalize_gguf_config(
                dynamic_bits,
                dynamic_format,
            )
        elif isinstance(qcfg_clone, FP8Config):
            dynamic_format = resolved_cfg.get(FORMAT_FIELD_CODE, None)
            if dynamic_format is None:
                dynamic_format = resolved_cfg.get("fmt", qcfg_clone.format)
            dynamic_block_size = resolved_cfg.get("weight_block_size", qcfg_clone.weight_block_size)
            block_size = _normalize_fp8_weight_block_size(dynamic_block_size)
            qcfg_clone.format = _normalize_fp8_fmt(dynamic_format)
            qcfg_clone.weight_scale_method = _normalize_fp8_weight_scale_method(
                resolved_cfg.get("weight_scale_method", qcfg_clone.weight_scale_method),
                weight_block_size=block_size,
            )
            qcfg_clone.weight_block_size = list(block_size) if block_size is not None else None
            qcfg_clone.weight_scale_semantics = _normalize_fp8_scale_semantics(
                resolved_cfg.get("weight_scale_semantics", qcfg_clone.weight_scale_semantics)
            )
        elif isinstance(qcfg_clone, BitsAndBytesConfig):
            qcfg_clone.bits = _normalize_quant_bits(
                resolved_cfg.get("bits", qcfg_clone.bits),
                format_value=FORMAT.BITSANDBYTES,
            )
            qcfg_clone.format = _normalize_bitsandbytes_format(
                resolved_cfg.get(FORMAT_FIELD_CODE, resolved_cfg.get("bnb_quant_type", qcfg_clone.format)),
                bits=int(qcfg_clone.bits),
            )
            qcfg_clone.block_size = _normalize_bitsandbytes_block_size(
                resolved_cfg.get("block_size", resolved_cfg.get("bnb_block_size", qcfg_clone.block_size)),
            )
            qcfg_clone.compress_statistics = bool(
                resolved_cfg.get(
                    "compress_statistics",
                    resolved_cfg.get("bnb_compress_statistics", qcfg_clone.compress_statistics),
                )
            )
        else:
            qcfg_clone.bits = _normalize_quant_bits(
                resolved_cfg.get("bits", qcfg_clone.bits),
                format_value=resolve_quant_format(qcfg_clone.format, qcfg_clone.method),
            )

        if isinstance(qcfg_clone, RTNConfig):
            qcfg_clone.sym = resolved_cfg.get("sym", qcfg_clone.sym)
            qcfg_clone.group_size = resolved_cfg.get("group_size", qcfg_clone.group_size)
            # RTN's `Quantizer.find_params` runs the MSE shrink grid from
            # `qcfg.mse`, but this clone never copied the rule, so a per-module
            # `mse` was accepted, saved and ignored (#5573).
            qcfg_clone.mse = _normalize_mse(resolved_cfg.get("mse", None), base=qcfg_clone.mse)

            desc_act_override = resolved_cfg.get("desc_act", None)
            if desc_act_override is not None:
                qcfg_clone.desc_act = desc_act_override

            if isinstance(qcfg_clone, SINQConfig):
                # The clone bypasses `SINQConfig.__post_init__`; keep the
                # fixed grid and normalization policy even when a dynamic
                # rule tries to override them.
                if qcfg_clone.sym or qcfg_clone.desc_act:
                    raise ValueError(
                        f"SINQConfig: dynamic overrides for `{module_full_name}` must keep "
                        "`sym=False` and `desc_act=False`."
                    )
                if qcfg_clone.smooth is not None:
                    raise ValueError(
                        f"SINQConfig: dynamic smoother override is not supported for `{module_full_name}`."
                    )
                qcfg_clone.mse = MSEConfig(norm=0.0)

    return qcfg_clone


clone_rtn_config_for_module = clone_weight_only_config_for_module


# Ordered `method == M or format == F` rows of `_resolve_quantize_config_class`,
# checked after its GGUF, weight-only, FP8 and bitsandbytes probes. `None`
# never matches.
_METHOD_OR_FORMAT_CONFIG_CLASSES = (
    (METHOD.EXL3, FORMAT.EXL3, EXL3Config),
    (METHOD.PARO, FORMAT.PARO, ParoConfig),
    (METHOD.VPTQ, FORMAT.VPTQ, VPTQConfig),
    (None, FORMAT.MXFP4_MACAQ, MacaqConfig),
    (METHOD.NVFP4, FORMAT.NVFP4, NVFP4Config),
    (METHOD.NF12, FORMAT.NF12, NF12Config),
    (METHOD.CPTC, FORMAT.CPTC, CPTCConfig),
    (METHOD.SINQ, FORMAT.SINQ, SINQConfig),
    (METHOD.TT_BLOCKFLOAT, FORMAT.TT_BLOCKFLOAT, TTBlockfloatConfig),
    (METHOD.QQQ, FORMAT.QQQ, QQQConfig),
    (METHOD.ADMMQ, None, ADMMQConfig),
    (METHOD.OSTQUANT, None, OstQuantConfig),
    (METHOD.AWQ, None, AWQConfig),
)


def _resolve_quantize_config_class(payload: Dict[str, Any]) -> type[BaseQuantizeConfig]:
    method = payload.get(METHOD_FIELD_CODE, payload.get(QUANT_METHOD_FIELD, METHOD.GPTQ))
    raw_format_value = payload.get(FORMAT_FIELD_CODE, payload.get(FORMAT_FIELD_CHECKPOINT, FORMAT.GPTQ))
    weight_only = payload.get("weight_only")
    bits = payload.get(BITS_FIELD_CODE)
    gguf_public_format = payload.get(FORMAT_FIELD_CODE)

    try:
        method = _normalize_quant_method(method)
    except Exception:
        method = METHOD.GPTQ

    if _looks_like_fp8_fmt(raw_format_value):
        format_value = FORMAT.FP8
    else:
        try:
            format_value = _normalize_format(raw_format_value)
        except Exception:
            try:
                gguf_public_format = _normalize_gguf_public_format(raw_format_value)
            except ValueError:
                gguf_public_format = payload.get(FORMAT_FIELD_CODE)
            format_value = FORMAT.GPTQ

    gguf_format_detected = False
    if gguf_public_format is not None:
        try:
            gguf_format_detected = _normalize_gguf_public_format(gguf_public_format) is not None
        except ValueError:
            gguf_format_detected = False

    weight_only_method = _peek_weight_only_method(weight_only)
    fp8_storage_fmt = payload.get(FORMAT_FIELD_CODE, payload.get("fmt"))
    if weight_only is not None and weight_only_method not in {
        None,
        WeightOnlyMethod.RTN,
        WeightOnlyMethod.GGUF,
        WeightOnlyMethod.FP8,
        WeightOnlyMethod.BITSANDBYTES,
        WeightOnlyMethod.SINQ,
    }:
        raise ValueError(
            "QuantizeConfig: unsupported weight-only config. Weight-only export currently supports "
            "`rtn`, `sinq`, `gguf`, `fp8`, and `bitsandbytes`."
        )
    # GGUF also has an `mxfp4` subtype; an explicit MACaQ method owns the
    # plain `mxfp4` format, while a bare `mxfp4` stays GGUF.
    if method == METHOD.MACAQ:
        return MacaqConfig
    if method == METHOD.NVFP4:
        return NVFP4Config
    if (
        format_value == FORMAT.GGUF
        or method == METHOD.GGUF
        or weight_only_method == WeightOnlyMethod.GGUF
        or _looks_like_gguf_bits(bits)
        or gguf_format_detected
    ):
        return GGUFConfig
    if weight_only_method == WeightOnlyMethod.FP8:
        raise ValueError(
            "QuantizeConfig: weight-only FP8 export was removed. GPT-QModel no longer "
            "produces FP8 checkpoints; load a production FP8 checkpoint, or quantize "
            "with `rtn`, `gguf`, or `bitsandbytes`."
        )
    if weight_only_method == WeightOnlyMethod.BITSANDBYTES:
        return BitsAndBytesConfig
    if weight_only_method == WeightOnlyMethod.SINQ:
        return SINQConfig
    if weight_only_method == WeightOnlyMethod.RTN:
        return RTNConfig
    if weight_only is not None:
        return RTNConfig
    if method == METHOD.FP8 or format_value == FORMAT.FP8 or _looks_like_fp8_fmt(fp8_storage_fmt):
        return FP8Config
    if method == METHOD.BITSANDBYTES or format_value == FORMAT.BITSANDBYTES or _looks_like_bitsandbytes_format(raw_format_value):
        return BitsAndBytesConfig
    for row_method, row_format, config_cls in _METHOD_OR_FORMAT_CONFIG_CLASSES:
        if method == row_method or format_value == row_format:
            return config_cls
    if format_value in {FORMAT.GEMM, FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ}:
        return AWQConfig
    if format_value == FORMAT.MARLIN:
        return AWQConfig if method == METHOD.AWQ else GPTQConfig
    return GPTQConfig


_CONCRETE_QUANTIZE_CONFIG_CLASSES = (
    GPTQConfig, ADMMQConfig, OstQuantConfig, AWQConfig, ParoConfig, QQQConfig, VPTQConfig,
    MacaqConfig, NVFP4Config, CPTCConfig, NF12Config, TTBlockfloatConfig, FP8Config,
    BitsAndBytesConfig, EXL3Config, RTNConfig, SINQConfig, GGUFConfig,
)


def _known_quantize_config_field_names() -> set[str]:
    # Every concrete class inherits the base fields.
    return {field.name for cls in _CONCRETE_QUANTIZE_CONFIG_CLASSES for field in fields(cls)}
