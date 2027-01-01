# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import sys
from functools import lru_cache
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from packaging import version

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.config import (
    _normalize_bitsandbytes_block_size,
    _normalize_bitsandbytes_format,
)
from ...utils.arch import tuning_family
from ...utils.backend import BACKEND
from ...utils.cpu_features import cpu_bf16x3_matmul, has_avx512_bf16
from ...utils.host import to_cpu
from ...utils.kernel import resolve_kernel_config
from ...utils.logger import setup_logger
from ...utils.mlx_runtime import mlx_quantization_available as _mlx_quantization_available
from ...utils.mlx_runtime import to_mx as _to_mx
from ...utils.tensor import _weight_to_matrix
from . import WeightOnlyQuantLinear
from ._compile_support import COMPILE_LEVEL
from ._numerics import (
    fp32_epilogue_context,
    linear_wide_bias,
    linear_wide_bias_tiled,
    matmul_fp32_reduce,
    needs_wide_bias_epilogue,
    tensor_device_context,
    wide_bias_is_tileable,
)
from .gguf import _apply_optional_smoother


log = setup_logger()

MINIMUM_BITSANDBYTES_VERSION = "0.49.0"
BITSANDBYTES_INSTALL_HINT = (
    "bitsandbytes is not installed or is too old. "
    "Install a recent 0.49.x build, for example `pip install bitsandbytes>=0.49.3`."
)

_BITSANDBYTES_4BIT_STATE_BUFFER_NAMES = (
    "weight_absmax",
    "weight_quant_map",
    "weight_nested_absmax",
    "weight_nested_quant_map",
    "weight_quant_state",
)
_BITSANDBYTES_8BIT_STATE_BUFFER_NAMES = ("weight_scb",)
_MLX_4BIT_MIN_ELEMENTS = 4 * 1024 * 1024
_MLX_INT8_MIN_ELEMENTS = 8 * 1024 * 1024
_CPU_PACKED_SMALL_WEIGHT_ELEMENTS = 512 * 512
_CPU_PACKED_SMALL_WEIGHT_MAX_M = 512
_CPU_PACKED_SMALL_WEIGHT_MULTITHREAD_MAX_M = 64
_CPU_PACKED_WIDE_WEIGHT_MAX_M = 48
_CPU_PACKED_SINGLE_THREAD_MAX_M = 32
_CPU_PACKED_SMALL_WEIGHT_MIN_THREADS = 4
_CPU_PACKED_REL_TOL = 2e-3
_CPU_INT8_DENSE_MIN_ROWS = 64
_CPU_INT8_DENSE_MAX_ROWS = 256
_CPU_INT8_DENSE_SQUARE = 512
_CPU_INT8_DENSE_MAX_WEIGHT_ELEMENTS = 512 * 512
_CPU_INT8_DENSE_TILE_FEATURES = 512
# bitsandbytes uses a separate small-M kernel for at most 16 rows; above that
# the 2-D INT8 GEMM goes to cuBLASLt IMMA (#4746).
_BNB_INT8_IMMA_MAX_ROWS = 16
# The native fused INT8 epilogue indexes its single output buffer with 32-bit
# arithmetic; a problem holding 2**31 elements or more answers with
# ``Error invalid argument ... ops.cu``, which terminates the interpreter
# instead of raising (#5097). Stay below that limit.
_INT8_NATIVE_EPILOGUE_MAX_ELEMENTS = 2**31 - 1
# ``int8_vectorwise_quant`` indexes the flattened activation with 32-bit
# arithmetic as well. At 2**31 input elements and above its CUDA kernel faults
# with ``cudaErrorIllegalAddress``; the error is sticky and takes the CUDA
# context down with it (#5205). The quantizer is row-local, so above this limit
# it is run over bounded row chunks instead of one launch.
_INT8_NATIVE_QUANT_MAX_ELEMENTS = 2**31 - 1
# Elements per FP32 activation-quantization chunk: bounds the transient FP32
# activation scratch to one bounded tile regardless of the activation width.
_INT8_FP32_QUANT_CHUNK_ELEMENTS = 1 << 24
# Below this size the out-of-place expression is faster (fewer launches) and
# its transient scratch is small enough to keep. Larger activations take the
# bounded, in-place path.
_INT8_FP32_QUANT_COMPACT_MAX_ELEMENTS = 1 << 22
# Elements per FP32 epilogue chunk: bounds the transient scratch to a few
# 2**21-element tiles (the FP32 chunk and its INT32 exponent) regardless of the
# output width.
_INT8_EPILOGUE_CHUNK_ELEMENTS = 1 << 21
# Outputs no larger than this are computed in one chunk; splitting them only
# adds kernel launches without a meaningful scratch reduction.
_INT8_EPILOGUE_SINGLE_CHUNK_MAX_ELEMENTS = 1 << 22
# Bounded output-row tile widths for the 4-bit wide-bias fallback.  Small
# decode batches use a larger tile to keep launch overhead low; prefill
# batches trade a smaller tile for a lower transient peak.  Layers whose
# output width is at or below the prefill tile width keep the measured
# full-weight path because splitting them does not beat the full GEMM.
_WIDE_BIAS_DECODE_MAX_ROWS = 64
_WIDE_BIAS_DECODE_TILE_COLUMNS = {"ada": 4096, "blackwell": 6144}
_WIDE_BIAS_PREFILL_TILE_COLUMNS = {"ada": 2048}
_WIDE_BIAS_MIN_OUTFEATURES = 4096
_WIDE_BIAS_TILE_MAX_BYTES = 64 << 20
_WIDE_BIAS_MIN_FULL_BYTES = 48 << 20
_WIDE_BIAS_FP16_DECODE_MAX_ROWS = 4
_WIDE_BIAS_FP16_DECODE_ALWAYS_ROWS = 2
_WIDE_BIAS_FP16_DECODE_ROW34_MIN_BYTES = 64 << 20
# The vendor 4-bit FP16 custom kernel forms individual products in FP16.  For
# a layer whose weight bound can exceed one, that product can overflow even
# when the final cancellation is representable.  Tiny row counts use the
# vendor FP32-activation kernel; larger inference batches dequantize for
# a GEMM with FP32 output so the bias can cancel before output rounding.
_BNB4_FP16_RANGE_GUARD_FP32_MAX_ROWS = 8
_FP16_MAX = torch.finfo(torch.float16).max
_DTYPE_BYTES = {
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
}


def _is_bitsandbytes_available() -> bool:
    try:
        import bitsandbytes as bnb
        return version.parse(bnb.__version__) >= version.parse(MINIMUM_BITSANDBYTES_VERSION)
    except Exception as exc:  # pragma: no cover - optional dependency
        # A missing package, a shared-library failure, or an unparsable
        # ``__version__`` all mean "this backend is unusable", never a crash.
        # ``validate_once`` promises a ``(bool, exception)`` tuple, so the probe
        # must not raise either.
        log.debug("bitsandbytes is unavailable: %s", exc)
        return False


@lru_cache(maxsize=1)
def _probe_bitsandbytes_available() -> bool:
    """Probe bitsandbytes once, on first real use.

    Importing bitsandbytes is expensive and must not happen while the kernel
    registry is merely being discovered. The probe is cached so repeated
    ``validate_once`` calls stay cheap.
    """

    return _is_bitsandbytes_available()


_probe_cache_clear = _probe_bitsandbytes_available.cache_clear


def bitsandbytes_available() -> bool:
    """Return whether a supported bitsandbytes is usable.

    The legacy ``BITSANDBYTES_AVAILABLE`` name is materialized from the probe on first
    attribute access, so this accessor reads the same attribute when present
    and otherwise probes.
    """

    namespace = sys.modules[__name__].__dict__
    if "BITSANDBYTES_AVAILABLE" in namespace:
        return bool(namespace["BITSANDBYTES_AVAILABLE"])
    return _probe_bitsandbytes_available()


def _clear_availability_state() -> None:
    """Drop the materialized value, the probe result and validation caches.

    This is the escape hatch for tests and for long-lived processes where the
    environment changes after the first probe (a package installed later, a
    toolchain that becomes available). It also removes a value restored by
    ``monkeypatch.undo()``, which is indistinguishable from an explicit
    override once materialized.

    The kernel's ``cached_validate_once()`` result is invalidated as well, or a
    kernel that failed before the backend appeared stays unselectable until the
    process ends.
    """

    global _VALIDATED_BITSANDBYTES

    sys.modules[__name__].__dict__.pop("BITSANDBYTES_AVAILABLE", None)
    # The validated module is cached on the forward path; drop it with the
    # version probe so a later install/upgrade is re-validated.
    _VALIDATED_BITSANDBYTES = None
    _probe_cache_clear()
    cls = globals().get("BitsAndBytesLinear")
    if cls is not None:
        cls.cached_validate_once.cache_clear()
    # ``validate_quant_linear()`` keeps its own bounded cache of
    # ``(bool, error)`` results. Clearing only the kernel-level cache leaves a
    # stale "unavailable" answer there, and that cache short-circuits before
    # ``validate()`` is ever called again. Import lazily: ``importer`` imports
    # the kernel package, so a module-level import here would be circular.
    from ...utils.importer import clear_validation_cache

    clear_validation_cache()


# ``cache_clear`` is the documented knob; keep it on the probe, extended with
# the materialized attribute so clearing really re-arms everything.
_probe_bitsandbytes_available.cache_clear = _clear_availability_state


def __getattr__(name: str):
    if name == "BITSANDBYTES_AVAILABLE":
        # Materialize the probe as a normal module attribute. A plain attribute
        # keeps ``del`` and ``monkeypatch`` semantics working: pytest reads the
        # old value from ``__dict__`` and restores it on ``undo()``, so two
        # consecutive patch contexts behave like they did before the lazy
        # change.
        value = _probe_bitsandbytes_available()
        sys.modules[__name__].__dict__[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    # ``__getattr__`` names are invisible to ``dir()``/star-import unless
    # advertised. Keep the pre-lazy surface.
    return sorted(set(globals()) | {"BITSANDBYTES_AVAILABLE"})


_VALIDATED_BITSANDBYTES = None


def import_bitsandbytes():
    """Import bitsandbytes and validate its version once per process."""

    global _VALIDATED_BITSANDBYTES

    cached = _VALIDATED_BITSANDBYTES
    if cached is not None:
        return cached

    import bitsandbytes as bnb

    # ``getattr`` + ``try`` keep a build with a missing or unparsable
    # ``__version__`` on the documented ``ImportError`` path instead of letting
    # ``AttributeError`` escape the kernel constructor.
    try:
        parsed_version = version.parse(getattr(bnb, "__version__", ""))
    except Exception as exc:
        raise ImportError(BITSANDBYTES_INSTALL_HINT) from exc
    if parsed_version < version.parse(MINIMUM_BITSANDBYTES_VERSION):
        raise ImportError(BITSANDBYTES_INSTALL_HINT)

    _VALIDATED_BITSANDBYTES = bnb
    return bnb


@lru_cache(maxsize=1)
def _cpu_packed_kernels():
    try:
        from bitsandbytes.functional import (
            _convert_weight_packed_for_cpu,
            _convert_weight_packed_for_cpu_inverse,
            has_avx512bf16,
        )
    except Exception as exc:  # pragma: no cover - optional dependency
        log.debug("bitsandbytes CPU packed kernels unavailable: %s", exc)
        return None

    try:
        if not has_avx512bf16():
            return None
    except Exception as exc:  # pragma: no cover - optional dependency
        log.debug("bitsandbytes AVX512-BF16 probe failed: %s", exc)
        return None

    return _convert_weight_packed_for_cpu, _convert_weight_packed_for_cpu_inverse


@lru_cache(maxsize=1)
def _triton_backend():
    """Load the RDNA Triton 4-bit kernels lazily; ``None`` when unavailable."""

    try:
        from . import bitsandbytes_triton

        return bitsandbytes_triton
    except Exception as exc:  # pragma: no cover - optional acceleration
        log.debug("bitsandbytes Triton kernels unavailable: %s", exc)
        return None


def _mlx_array_to_cpu_tensor(value) -> torch.Tensor:
    from gptqmodel_torch.linalg._bridge import array_to_torch

    return array_to_torch(value).contiguous()


def _quantize_4bit_weight_mlx_to_torch(
    weight: torch.Tensor,
    *,
    bnb,
    quant_type: str,
    block_size: int,
    compress_statistics: bool,
):

    from ...quantization.mlx_bitsandbytes import quantize_4bit_weight_mlx

    packed, absmax = quantize_4bit_weight_mlx(
        _to_mx(weight),
        quant_type=quant_type,
        block_size=block_size,
        compress_statistics=False,
    )
    absmax = _mlx_array_to_cpu_tensor(absmax)
    code = bnb.functional.get_4bit_type(quant_type, device="cpu")
    if compress_statistics:
        offset = absmax.mean()
        nested_absmax, nested_state = bnb.functional.quantize_blockwise(
            absmax - offset,
            blocksize=256,
        )
        quant_state = bnb.functional.QuantState(
            absmax=nested_absmax,
            shape=weight.shape,
            code=code,
            blocksize=block_size,
            quant_type=quant_type,
            dtype=weight.dtype,
            offset=offset,
            state2=nested_state,
        )
    else:
        quant_state = bnb.functional.QuantState(
            absmax=absmax,
            shape=weight.shape,
            code=code,
            blocksize=block_size,
            quant_type=quant_type,
            dtype=weight.dtype,
        )
    return _mlx_array_to_cpu_tensor(packed), quant_state


def _quantize_int8_weight_mlx_to_torch(weight: torch.Tensor):

    from ...quantization.mlx_bitsandbytes import quantize_int8_weight_mlx

    packed, scales = quantize_int8_weight_mlx(_to_mx(weight))
    return _mlx_array_to_cpu_tensor(packed), _mlx_array_to_cpu_tensor(scales)


def _dequantize_int8_weight(
    weight: torch.Tensor,
    weight_scb: torch.Tensor,
) -> torch.Tensor:
    """Dequantize BnB INT8 weights with the same row-scale math as the native op.

    Divide the code by 127 before applying the row scale. Evaluating
    ``weight_scb / 127`` first underflows to zero for a subnormal row absmax
    (for example ``2**-145``) and erases every finite value in that row.
    """

    tile = weight.to(torch.float32, copy=True)
    return tile.div_(127.0).mul_(weight_scb.to(torch.float32).unsqueeze(1))


def _int8_imma_misaligned(in_features: int, out_features: int) -> bool:
    """Return whether cuBLASLt INT8 IMMA rejects this 2-D GEMM shape.

    ``int8_linear_matmul`` handles ``in_features % 4 != 0`` itself with an FP32
    fallback. For the remaining shapes, cuBLASLt IMMA needs ``in_features``
    divisible by 16 and ``out_features`` divisible by 4; otherwise the first
    launch with more than 16 rows raises ``cublasLt ran into an error!``
    (#4746). Keep this predicate exact so aligned shapes stay on the native
    kernel.
    """

    if in_features % 4 != 0:
        return False
    return in_features % 16 != 0 or out_features % 4 != 0


def _wide_bias_tile_columns(family: str, rows: int) -> int:
    """Return the measured output-row tile width for this device family."""

    if rows <= _WIDE_BIAS_DECODE_MAX_ROWS:
        return _WIDE_BIAS_DECODE_TILE_COLUMNS.get(family, 0)
    return _WIDE_BIAS_PREFILL_TILE_COLUMNS.get(family, 0)


def _wide_bias_4bit_tile_width(
    quant_state, rows: int, family: str = "", *, weight_dtype: Optional[torch.dtype] = None
) -> int:
    """Return a block-aligned output-row tile width for a wide 4-bit bias.

    Only output widths above the prefill tile column count are split.  The
    tile width is capped by a byte budget, and small decode batches keep a
    larger tile to avoid launch overhead while prefill batches take a smaller
    tile for a lower transient peak.
    """

    out_features, in_features = quant_state.shape
    if out_features <= _WIDE_BIAS_MIN_OUTFEATURES:
        return out_features
    if not family:
        family = tuning_family(quant_state.absmax.device)
    target = _wide_bias_tile_columns(family, rows)
    if target <= 0:
        return out_features
    blocksize = int(quant_state.blocksize)
    if blocksize <= 0 or in_features <= 0:
        return out_features
    if getattr(quant_state.absmax, "dtype", None) == torch.uint8:
        state2 = getattr(quant_state, "state2", None)
        nested_blocksize = int(getattr(state2, "blocksize", 0)) if state2 is not None else 0
        if nested_blocksize <= 0:
            return out_features
        alignment = blocksize * nested_blocksize
    else:
        alignment = blocksize
    step = alignment // math.gcd(alignment, in_features)
    element_size = _DTYPE_BYTES.get(quant_state.dtype, 2)
    full_bytes = out_features * in_features * element_size
    if full_bytes < _WIDE_BIAS_MIN_FULL_BYTES:
        return out_features
    tile_element_size = _DTYPE_BYTES.get(weight_dtype or quant_state.dtype, 2)
    # The measured decode widths budget two bytes per reconstructed weight.
    if weight_dtype == torch.float32:
        target = target // 2
    fit = _WIDE_BIAS_TILE_MAX_BYTES // max(1, in_features * tile_element_size)
    if weight_dtype == torch.float32 and step > fit:
        return out_features
    target = min(target, fit)
    tile_width = (target // step) * step
    if tile_width < step:
        tile_width = step
    return min(out_features, tile_width)


def _int8_vectorwise_quant_native_chunked(
    x: torch.Tensor,
    *,
    in_features: int,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run the native FP16 row quantizer over bounded row chunks.

    ``bitsandbytes.functional.int8_vectorwise_quant`` faults with
    ``cudaErrorIllegalAddress`` once the flattened activation holds 2**31
    elements or more, and the sticky error kills the CUDA context (#5205).
    Quantization is row-local, so visiting rows in chunks below that limit is
    value-identical to a single launch while the fast native kernel is kept.
    """

    bnb = import_bitsandbytes()
    rows = x.shape[0]
    chunk_rows = max(1, _INT8_NATIVE_QUANT_MAX_ELEMENTS // max(in_features, 1))
    codes = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    stats: Optional[torch.Tensor] = None
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        chunk_codes, chunk_stats, chunk_outliers = bnb.functional.int8_vectorwise_quant(
            x[start:end],
            threshold=0.0,
        )
        if chunk_outliers is not None and chunk_outliers.numel() > 0:
            return codes, chunk_stats, chunk_outliers
        if stats is None:
            stats = torch.empty((rows,), dtype=chunk_stats.dtype, device=chunk_stats.device)
        codes[start:end] = chunk_codes
        stats[start:end] = chunk_stats
        del chunk_codes, chunk_stats, chunk_outliers
    if stats is None:  # pragma: no cover - the caller never passes an empty row set
        stats = torch.empty((rows,), dtype=torch.float32, device=x.device)
    return codes, stats, None


def _int8_vectorwise_quant_fp32(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, None]:
    """LLM.int8() row quantizer that keeps the row scale in FP32.

    ``bitsandbytes.functional.int8_vectorwise_quant`` accepts FP16 only, so a
    BF16/FP32 activation had to be narrowed first and any magnitude above
    65504 became inf. Compute the row absmax and codes in FP32 instead. The
    returned statistics match the native op (the row absmax, not the divided
    scale), so the shared dequant epilogue stays valid.

    Rows are visited in bounded chunks and the FP32 working tile is updated in
    place, so a prefill activation never materializes the full row-scale
    intermediates more than once. The operations are row-local and elementwise,
    so every code and row absmax is bitwise identical to the unchunked form.
    """

    flat = x.reshape(-1, x.shape[-1])
    if (
        flat.numel() <= _INT8_FP32_QUANT_COMPACT_MAX_ELEMENTS
        or (torch.is_grad_enabled() and flat.requires_grad)
    ):
        # Small decode/attention activations stay on the original expression:
        # its few extra full-width temporaries are negligible here and it
        # avoids the extra launch overhead of the bounded path. A grad-enabled
        # activation also keeps the out-of-place differentiable expression.
        x_fp32 = flat.to(torch.float32)
        row_absmax = x_fp32.abs().amax(dim=1)
        safe_absmax = torch.where(
            row_absmax == 0, torch.ones_like(row_absmax), row_absmax
        )
        codes = (
            (x_fp32 / safe_absmax[:, None] * 127.0)
            .round()
            .clamp(-127, 127)
            .to(torch.int8)
        )
        return codes, row_absmax, None

    rows, cols = flat.shape
    chunk_rows = max(1, _INT8_FP32_QUANT_CHUNK_ELEMENTS // max(cols, 1))

    def _quantize_chunk(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Absmax over the source dtype is exact: FP16/BF16/FP32 magnitudes are
        # representable in FP32, and the max is an element of the row. This
        # avoids a full-width FP32 abs temporary.
        absmax = src.abs().amax(dim=1)
        if absmax.dtype != torch.float32:
            absmax = absmax.to(torch.float32)
        # Normalize by the row absmax before applying the code range. Computing
        # ``row_absmax / 127`` first underflows to zero for a subnormal row and
        # then selects the unit denominator meant for a genuinely zero row,
        # which erases every finite code. A zero row keeps the unit denominator
        # so its codes stay zero. ``copy=True`` keeps an FP32 input untouched.
        safe = torch.where(absmax == 0, torch.ones_like(absmax), absmax)
        work = src.to(dtype=torch.float32, copy=True)
        work.div_(safe[:, None]).mul_(127.0).round_().clamp_(-127, 127)
        return work.to(torch.int8), absmax

    if rows <= chunk_rows:
        codes, row_absmax = _quantize_chunk(flat)
        return codes, row_absmax, None

    codes = torch.empty(flat.shape, dtype=torch.int8, device=flat.device)
    row_absmax = torch.empty((rows,), dtype=torch.float32, device=flat.device)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        chunk_codes, chunk_absmax = _quantize_chunk(flat[start:end])
        codes[start:end] = chunk_codes
        row_absmax[start:end] = chunk_absmax
        del chunk_codes, chunk_absmax
    return codes, row_absmax, None


def _int8_fp32_epilogue_scale(
    mm_out: torch.Tensor,
    x_stats: torch.Tensor,
    weight_scb: torch.Tensor,
) -> torch.Tensor:
    """Scale an exact INT32 INT8 dot product by both absmaxes in FP32.

    The epilogue value is ``mm_out * row_absmax * col_absmax / 127**2``, a
    single product of finite FP32 values. Evaluating it left to right can
    overflow an intermediate even though the product is representable: an
    activation absmax of ``2**120`` times a weight absmax of ``2**-120``
    overflows at ``16129 * 2**120`` before the decreasing weight absmax is
    applied (#5694). Split both absmaxes into a mantissa in ``[0.5, 1)`` and a
    binary exponent, multiply the integer dot by the sub-unit mantissas, and
    restore the summed exponent with ``ldexp``. ``frexp``/``ldexp`` are exact,
    so the power-of-two rescaling adds no rounding and saturates only where
    the exact product itself leaves the FP32 range.
    """

    row_mant, row_exp = torch.frexp(x_stats.to(torch.float32).reshape(-1, 1))
    col_mant, col_exp = torch.frexp(weight_scb.to(torch.float32).reshape(1, -1))
    needs_autograd = torch.is_grad_enabled() and (
        mm_out.requires_grad or x_stats.requires_grad or weight_scb.requires_grad
    )
    if needs_autograd:
        # ``ldexp(out=...)`` has no autograd formula; keep the differentiable
        # out-of-place expression when any operand requires gradients.
        scaled = mm_out.to(torch.float32) * (row_mant / 127.0) * (col_mant / 127.0)
        with tensor_device_context(scaled):
            return torch.ldexp(scaled, row_exp + col_exp)
    # The ``/ 127**2`` rides on the sub-unit mantissas so the integer dot is
    # multiplied by values below one: no intermediate can overflow. Applying
    # both factors in place keeps one full-width FP32 tile instead of one per
    # multiplication while preserving the exact left-to-right rounding order.
    # ``copy=True`` keeps a float32 ``mm_out`` from being mutated in place by
    # the scaling below; an INT32 input always allocates here anyway.
    scaled = mm_out.to(torch.float32, copy=True)
    scaled.mul_(row_mant / 127.0).mul_(col_mant / 127.0)
    # ``ldexp`` launches on the *current* CUDA device and faults when the
    # operands live on another one (a multi-device placement, or a caller that
    # left ``cuda:0`` current while this layer sits on ``cuda:1``) (#5263).
    with tensor_device_context(scaled):
        # Writing the result back into ``scaled`` avoids a second full-width
        # FP32 allocation; the elementwise exponent scaling cannot alias rows.
        torch.ldexp(scaled, row_exp + col_exp, out=scaled)
    return scaled


def _int8_chunked_fp32_epilogue(
    mm_out: torch.Tensor,
    x_stats: torch.Tensor,
    weight_scb: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Apply the INT8 row/column scales over bounded row chunks.

    This is the FP32 epilogue already used for bias and non-FP16 activations:
    scale the exact INT32 product first, add a bias before the single output
    rounding, and never materialize more than one chunk of FP32 scratch. The
    chunking only decides which rows are visited together, so every element
    keeps the value the unchunked expression produces.
    """

    rows, cols = mm_out.shape
    needs_autograd = torch.is_grad_enabled() and (
        mm_out.requires_grad
        or x_stats.requires_grad
        or weight_scb.requires_grad
        or (bias is not None and bias.requires_grad)
    )
    if needs_autograd:
        # Keep the pre-existing differentiable expression; in-place chunk
        # assignment does not participate in autograd.
        chunk = _int8_fp32_epilogue_scale(mm_out, x_stats, weight_scb)
        if bias is not None:
            chunk = chunk + bias.to(torch.float32)
        return chunk if chunk.dtype == out_dtype else chunk.to(out_dtype)
    if rows * cols <= _INT8_EPILOGUE_SINGLE_CHUNK_MAX_ELEMENTS:
        chunk = _int8_fp32_epilogue_scale(mm_out, x_stats, weight_scb)
        if bias is not None:
            chunk.add_(bias.to(torch.float32))
        return chunk if chunk.dtype == out_dtype else chunk.to(out_dtype)

    chunk_rows = max(1, _INT8_EPILOGUE_CHUNK_ELEMENTS // max(cols, 1))

    out = torch.empty((rows, cols), dtype=out_dtype, device=mm_out.device)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        # The same exponent-safe scaling as the unchunked FP32 epilogue, so a
        # chunked result is bitwise identical to the single-expression form.
        chunk = _int8_fp32_epilogue_scale(
            mm_out[start:end],
            x_stats[start:end],
            weight_scb,
        )
        if bias is not None:
            chunk.add_(bias.to(torch.float32))
        # ``copy_`` performs the output cast inside the assignment, avoiding an
        # extra full-chunk destination-dtype temporary.
        out[start:end].copy_(chunk)
        # Release the FP32 tile before allocating the next row chunk.
        del chunk
    return out


def _cpu_packed_max_rows(
    *,
    in_features: int,
    out_features: int,
    threads: Optional[int] = None,
) -> int:
    """Return the measured packed-kernel crossover for the current CPU shape.

    The packed GEMV path wins decode-sized batches. Its tiled GEMM scales worse
    than canonical dequantize-plus-GEMM as rows grow, while smaller weights
    amortize that overhead over more rows. The crossover also depends on the
    active PyTorch intra-op thread count.
    """

    if threads is None:
        threads = torch.get_num_threads()
    if threads <= 1:
        return _CPU_PACKED_SINGLE_THREAD_MAX_M
    if in_features * out_features <= _CPU_PACKED_SMALL_WEIGHT_ELEMENTS:
        if threads >= _CPU_PACKED_SMALL_WEIGHT_MIN_THREADS:
            return _CPU_PACKED_SMALL_WEIGHT_MAX_M
        return _CPU_PACKED_SMALL_WEIGHT_MULTITHREAD_MAX_M
    return _CPU_PACKED_WIDE_WEIGHT_MAX_M


def _cpu_int8_dense_should_use(
    *,
    rows: int,
    in_features: int,
    out_features: int,
    compute_dtype: torch.dtype,
    kernel=None,
) -> bool:
    """Return whether a tiled FP32 recompute is accurate and faster than native INT8.

    The native path is an A8W8 format: it quantizes activations as well as
    weights. The measured crossover for a 512x512 BF16 layer is 64 to 256 rows;
    below that the native A8W8 kernel wins, and above it the larger oneDNN
    native GEMM catches up. Other small shapes regress in the current oneDNN
    dispatch, so they stay native until a shape-specific crossover is measured.
    The tiled path dequantizes only one bounded feature tile at a time and never
    retains a dense weight.
    """

    if not resolve_kernel_config(kernel).bitsandbytes_cpu_int8_dense:
        return False
    if not has_avx512_bf16():
        return False
    if compute_dtype != torch.bfloat16 or not (
        _CPU_INT8_DENSE_MIN_ROWS <= rows <= _CPU_INT8_DENSE_MAX_ROWS
    ):
        return False
    if in_features != _CPU_INT8_DENSE_SQUARE or out_features != _CPU_INT8_DENSE_SQUARE:
        return False
    return in_features * out_features <= _CPU_INT8_DENSE_MAX_WEIGHT_ELEMENTS


def _packed_state_key_to_buffer_name(key: str) -> str:
    if key.startswith("quant_state."):
        return "weight_quant_state"
    return f"weight_{key}"


@lru_cache(maxsize=256)
@torch.inference_mode(False)
@torch.no_grad()
def _buffer_spec_4bit(
    *,
    in_features: int,
    out_features: int,
    compute_dtype: torch.dtype,
    quant_type: str,
    block_size: int,
    compress_statistics: bool,
) -> Tuple[Tuple[str, Tuple[int, ...], torch.dtype], ...]:
    bnb = import_bitsandbytes()

    # Quantize a template once so the registered buffers match the exact
    # packed layout bitsandbytes expects during checkpoint load.
    template_dtype = compute_dtype if compute_dtype is not None else torch.float16
    template = torch.zeros((out_features, in_features), dtype=template_dtype, device="cpu")
    # Metadata construction also creates temporary tensors inside BNB. Do not
    # inherit a caller's meta-device context when deriving the packed schema.
    with torch.device("cpu"):
        qweight, quant_state = bnb.functional.quantize_4bit(
            template,
            blocksize=block_size,
            compress_statistics=compress_statistics,
            quant_type=quant_type,
            quant_storage=torch.uint8,
        )

        spec = [("weight", tuple(qweight.shape), qweight.dtype)]
        for key, tensor in quant_state.as_dict(packed=True).items():
            spec.append((_packed_state_key_to_buffer_name(key), tuple(tensor.shape), tensor.dtype))
    return tuple(spec)


class BitsAndBytesLinear(WeightOnlyQuantLinear):
    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"

    # 4-bit stores `weight` plus the quant-state metadata/absmax/quant-map
    # tensors; compressed statistics add the nested pair, and 8-bit stores
    # `weight_scb`. A buffer this instance does not allocate (uncompressed
    # stats, the other bit width) is skipped by the validator, so the union
    # never refuses a valid checkpoint.
    CHECKPOINT_REQUIRED_BUFFERS = (
        "weight",
        "weight_absmax",
        "weight_quant_map",
        "weight_nested_absmax",
        "weight_nested_quant_map",
        "weight_quant_state",
        "weight_scb",
    )
    # The 4-bit QuantState is JSON bytes whose length depends on the serialized
    # `nested_offset` float, so the template-sized buffer can be a few bytes short.
    VARIABLE_SHAPE_BUFFERS = ("weight_quant_state",)

    # Measured on RTX 4090 (sm_89), RTX 5090 (sm_120) and Radeon R9700
    # (gfx1201) with torch 2.15/2.16: dynamo, aot_eager, inductor and
    # reduce-overhead all pass, and an explicit eager CUDA-graph capture
    # replays the eager output. The accelerator path is straight-line; the CPU
    # packing branch is never taken on a device. (The old static `data_ptr()`
    # hit came from a comment, not an executed call.)
    # CPU, torch 2.16.0.dev20261021+cpu: the CPU forward is plain tensor
    # math and reaches ``INDUCTOR`` (dynamo/aot_eager/inductor pass); only
    # the CUDA path is capture-safe, so the base stays ``CUDAGRAPH``.
    # ... and the #4669 policy flag follows the capability: a static-cache
    # `generate()` compiles this forward to one graph with zero breaks and the
    # compiled decode is 2.2-3.5x faster than eager on the same hardware
    # (#4984). AUTO selects this kernel for every BitsAndBytes checkpoint on
    # CUDA, so opting out here made the default 3.5x slower.

    @staticmethod
    def _weight_to_matrix(linear: nn.Module) -> torch.Tensor:
        """Expose the weight-only processor's reference-weight conversion hook."""
        return _weight_to_matrix(linear)

    # HIP uses torch's CUDA namespace for both the vendor 4/8-bit kernels and
    # our tuned 4-bit Triton path. Keep AMD explicit at the support-family gate.
    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.COMPILE,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.CUDAGRAPH,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        backends=(BACKEND.BITSANDBYTES,),
        methods=(METHOD.BITSANDBYTES,),
        formats={FORMAT.BITSANDBYTES: 40},
        bits=(4, 8),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32, torch.int64),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    QUANT_TYPE = "bitsandbytes"
    MODEL_DTYPE_BUFFERS = ()

    def __init__(
        self,
        bits: int,
        group_size: int,
        sym: bool,
        desc_act: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        dtype: torch.dtype = torch.float16,
        register_buffers: bool = True,
        format: Optional[str] = None,
        block_size: Optional[int] = None,
        compress_statistics: Optional[bool] = None,
        bnb_quant_type: Optional[str] = None,
        bnb_block_size: Optional[int] = None,
        bnb_compress_statistics: Optional[bool] = None,
        **kwargs,
    ):
        raw_format = format if format is not None else bnb_quant_type
        raw_block_size = block_size if block_size is not None else bnb_block_size
        raw_compress_statistics = (
            compress_statistics if compress_statistics is not None else bnb_compress_statistics
        )

        self.bnb_format = _normalize_bitsandbytes_format(raw_format, bits=bits)
        self.bnb_block_size = _normalize_bitsandbytes_block_size(raw_block_size)
        self.bnb_compress_statistics = True if raw_compress_statistics is None else bool(raw_compress_statistics)
        self.compute_dtype = dtype
        self.quant_state = None
        self._quant_state_signature = None
        self._cpu_packing_active = False
        self._cpu_packing_disabled = False
        self._int8_dense_disabled = False
        self._bnb4_weight_bound: Optional[float] = None

        super().__init__(
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            backend=kwargs.pop("backend", BACKEND.BITSANDBYTES),
            adapter=kwargs.pop("adapter", None),
            register_buffers=False,
            dtype=dtype,
            pack_dtype=pack_dtype,
            **kwargs,
        )

        if register_buffers:
            self._allocate_buffers(bias=bias)

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if not bitsandbytes_available():
            return False, ImportError(BITSANDBYTES_INSTALL_HINT)

        try:
            import_bitsandbytes()
        except Exception as exc:
            return False, exc
        return True, None

    @property
    def is_4bit(self) -> bool:
        return self.bits == 4

    def smooth_block_size(self) -> int:
        return self.bnb_block_size

    def _allocate_buffers(self, *, bias: bool) -> None:
        if self.is_4bit:
            buffer_spec = _buffer_spec_4bit(
                in_features=self.in_features,
                out_features=self.out_features,
                compute_dtype=self.compute_dtype,
                quant_type=self.bnb_format,
                block_size=self.bnb_block_size,
                compress_statistics=self.bnb_compress_statistics,
            )
        else:
            buffer_spec = (
                ("weight", (self.out_features, self.in_features), torch.int8),
                ("weight_scb", (self.out_features,), torch.float32),
            )

        for buffer_name, shape, dtype in buffer_spec:
            value = torch.zeros(shape, dtype=dtype)
            if buffer_name in self._buffers:
                self._buffers[buffer_name] = value
            else:
                self.register_buffer(buffer_name, value)

        if bias:
            # Allocate an ordinary template; either load path installs the
            # stored bias dtype before copying values into it.
            bias_dtype = self.compute_dtype if self.is_4bit else torch.float32
            bias_tensor = torch.zeros(self.out_features, dtype=bias_dtype)
            if "bias" in self._buffers:
                self._buffers["bias"] = bias_tensor
            else:
                self.register_buffer("bias", bias_tensor)
        else:
            self.bias = None

    def list_buffers(self):
        self._ensure_unpacked()
        buffers = []
        if hasattr(self, "weight") and self.weight is not None:
            buffers.append(self.weight)

        state_buffer_names = (
            _BITSANDBYTES_4BIT_STATE_BUFFER_NAMES if self.is_4bit else _BITSANDBYTES_8BIT_STATE_BUFFER_NAMES
        )
        for buffer_name in state_buffer_names:
            tensor = getattr(self, buffer_name, None)
            if tensor is not None:
                buffers.append(tensor)

        if hasattr(self, "bias") and self.bias is not None:
            buffers.append(self.bias)
        return buffers

    def extra_repr(self) -> str:
        extra = (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, bits={self.bits}"
        )
        if self.is_4bit:
            return (
                f"{extra}, format={self.bnb_format}, "
                f"block_size={self.bnb_block_size}, "
                f"compress_statistics={self.bnb_compress_statistics}"
            )
        return f"{extra}, format={self.bnb_format}"

    def _quant_state_payload(self) -> Dict[str, torch.Tensor]:
        payload: Dict[str, torch.Tensor] = {
            "absmax": self.weight_absmax,
            "quant_map": self.weight_quant_map,
            f"quant_state.bitsandbytes__{self.bnb_format}": self.weight_quant_state,
        }
        if hasattr(self, "weight_nested_absmax"):
            payload["nested_absmax"] = self.weight_nested_absmax
        if hasattr(self, "weight_nested_quant_map"):
            payload["nested_quant_map"] = self.weight_nested_quant_map
        return payload

    def _refresh_quant_state(self, *, force: bool = False):
        if not self.is_4bit:
            self.quant_state = None
            self._quant_state_signature = None
            return None

        if self._cpu_packing_active:
            self._ensure_unpacked()

        bnb = import_bitsandbytes()
        # Read registered buffers from ``_buffers``: the module attribute path
        # is a per-tensor dictionary-chain lookup and this signature runs on
        # every forward. ``torch.Size`` and ``torch.device`` compare by value,
        # so the cached-state guard is unchanged. Test doubles that are not
        # modules keep the attribute fallback.
        buffers = getattr(self, "_buffers", None)
        if buffers is not None:
            weight = buffers.get("weight")
            absmax = buffers.get("weight_absmax")
            quant_map = buffers.get("weight_quant_map")
            quant_state_tensor = buffers.get("weight_quant_state")
            if (
                weight is not None
                and absmax is not None
                and quant_map is not None
                and quant_state_tensor is not None
            ):
                tensors = (weight, absmax, quant_map, quant_state_tensor)
            else:
                tensors = (
                    self.weight,
                    self.weight_absmax,
                    self.weight_quant_map,
                    self.weight_quant_state,
                )
        else:
            tensors = (
                self.weight,
                self.weight_absmax,
                self.weight_quant_map,
                self.weight_quant_state,
            )
        signature = tuple(
            (tensor.shape, tensor.device, tensor.dtype)
            for tensor in tensors
        )
        if not force and self.quant_state is not None and signature == self._quant_state_signature:
            return self.quant_state

        self.quant_state = bnb.functional.QuantState.from_dict(
            self._quant_state_payload(),
            device=self.weight.device,
        )
        self._quant_state_signature = signature
        return self.quant_state

    @staticmethod
    def _tensor_max_abs(tensor: Optional[torch.Tensor]) -> float:
        if tensor is None or tensor.numel() == 0:
            return 0.0
        return float(tensor.detach().abs().max().item())

    def _update_4bit_weight_bound(self, quant_state=None) -> None:
        """Cache the decoded weight bound for FP16 range decisions.

        ``quant_state.absmax`` is the per-block scale.  Compressed statistics
        quantize that scale through a nested codebook, nested scale and offset;
        the nested metadata gives a conservative bound without expanding the
        full scale vector.  The bound is computed at ``post_init`` so the
        forward path has no per-call host synchronization.
        """

        if self.weight.device.type == "meta":
            return

        try:
            if quant_state is None:
                quant_state = self._refresh_quant_state()
            absmax = quant_state.absmax
            if getattr(quant_state, "code", None) is None or absmax is None:
                raise ValueError("4-bit state is missing its codebook or scales")
            code_max = self._tensor_max_abs(quant_state.code)
            if absmax.dtype == torch.uint8:
                state2 = getattr(quant_state, "state2", None)
                if state2 is None:
                    raise ValueError("compressed 4-bit state is missing state2")
                offset = getattr(quant_state, "offset", None)
                offset_abs = (
                    self._tensor_max_abs(offset)
                    if isinstance(offset, torch.Tensor)
                    else abs(float(offset or 0.0))
                )
                scale_max = (
                    self._tensor_max_abs(state2.code)
                    * self._tensor_max_abs(state2.absmax)
                    + offset_abs
                )
            else:
                scale_max = self._tensor_max_abs(absmax)

            weight_max = code_max * scale_max
            self._bnb4_weight_bound = weight_max if math.isfinite(weight_max) else math.inf
        except Exception as exc:
            # A malformed or not-yet-materialized state must not disable the
            # guard.  Keep the conservative path until post_init or checkpoint
            # loading refreshes the metadata.
            log.debug("bitsandbytes 4-bit range probe failed: %s", exc)
            self._bnb4_weight_bound = math.inf

    def _range_safe_4bit_linear(
        self,
        x_compute: torch.Tensor,
        bias: Optional[torch.Tensor],
        input_dtype: torch.dtype,
        bnb,
    ) -> Optional[torch.Tensor]:
        """Route range-risky FP16 4-bit calls through FP32-product arithmetic."""

        if torch.version.hip is not None or self.weight.device.type != "cuda":
            return None
        if x_compute.dtype != torch.float16:
            return None
        if self._bnb4_weight_bound is None:
            self._update_4bit_weight_bound()
        weight_bound = self._bnb4_weight_bound
        if weight_bound is not None and weight_bound <= 1.0:
            return None

        rows = x_compute.numel() // self.in_features
        needs_grad = torch.is_grad_enabled() and (
            x_compute.requires_grad or (bias is not None and bias.requires_grad)
        )
        # Loading a checkpoint with wider scales can also overflow the weight
        # itself during FP16 reconstruction, before any multiply takes place.
        needs_wide_weight = weight_bound is None or weight_bound > _FP16_MAX
        if needs_grad or needs_wide_weight or rows < _BNB4_FP16_RANGE_GUARD_FP32_MAX_ROWS:
            quant_state = self._refresh_quant_state()
            fp32_bias = None if bias is None else bias.to(torch.float32)
            # The vendor backward reduces bias gradients along dimension zero
            # and reconstructs weights from packed storage only when needed.
            operand = x_compute.reshape(rows, self.in_features) if needs_grad else x_compute
            with fp32_epilogue_context(x_compute.device.type):
                out = bnb.matmul_4bit(
                    operand.float(),
                    self.weight.t(),
                    quant_state=quant_state,
                    bias=fp32_bias,
                )
            if needs_grad:
                out = out.reshape(*x_compute.shape[:-1], self.out_features)
            return out.to(input_dtype)

        # F.linear can round the GEMM output before adding bias for strided
        # batches. Keep the product wide and disable autocast through the add.
        weight = self.dequantize_weight().to(x_compute.dtype)
        with fp32_epilogue_context(x_compute.device.type):
            return matmul_fp32_reduce(x_compute, weight.t(), bias, out_dtype=input_dtype)

    def _cpu_packing_supported(self, x: torch.Tensor, compute_dtype: torch.dtype) -> bool:
        if self._cpu_packing_disabled or not self.kernel.bitsandbytes_cpu_packed:
            return False
        if not self.is_4bit or self.training or self.weight.device.type != "cpu":
            return False
        if compute_dtype != torch.bfloat16:
            return False
        if self.out_features % 32 != 0 or self.in_features % 2 != 0:
            return False
        if self.in_features % self.bnb_block_size != 0:
            return False
        if torch.is_grad_enabled() and (
            x.requires_grad or (self.bias is not None and self.bias.requires_grad)
        ):
            return False

        rows = x.numel() // self.in_features
        if rows <= 0 or rows > _cpu_packed_max_rows(
            in_features=self.in_features,
            out_features=self.out_features,
        ):
            return False
        return _cpu_packed_kernels() is not None

    def _pack_cpu(self) -> bool:
        kernels = _cpu_packed_kernels()
        if kernels is None or self.quant_state is None:
            return False

        convert, _ = kernels
        bnb = import_bitsandbytes()
        try:
            state_copy = bnb.functional.QuantState.from_dict(
                self.quant_state.as_dict(),
                device=self.weight.device,
            )
            packed_weight, packed_state = convert(self.weight, state_copy)
        except Exception as exc:
            log.debug("bitsandbytes CPU packed conversion failed: %s", exc)
            self._cpu_packing_disabled = True
            return False

        self._buffers["weight"] = packed_weight
        self.quant_state = packed_state
        self._cpu_packing_active = True
        return True

    def _ensure_unpacked(self, *, refresh: bool = False) -> None:
        if not self._cpu_packing_active:
            return

        kernels = _cpu_packed_kernels()
        if kernels is None:
            raise RuntimeError("bitsandbytes CPU packed kernel is no longer available.")

        _, inverse = kernels
        qweight, _ = inverse(self.weight, self.quant_state)
        self._buffers["weight"] = qweight
        self._cpu_packing_active = False
        self.quant_state = None
        self._quant_state_signature = None
        if refresh and self.is_4bit:
            self._refresh_quant_state(force=True)

    def _cpu_packing_accuracy_ok(
        self,
        packed_out: torch.Tensor,
        canonical_out: torch.Tensor,
    ) -> bool:
        packed = packed_out.float()
        canonical = canonical_out.float()
        if not torch.isfinite(packed).all() or not torch.isfinite(canonical).all():
            return False

        denominator = canonical.norm()
        if denominator == 0:
            return torch.equal(packed, canonical)
        relative_error = (packed - canonical).norm() / denominator
        return bool(relative_error <= _CPU_PACKED_REL_TOL)

    def _int8_dequant_tiled_forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Recompute an INT8 layer from bounded FP32 tiles without caching weights."""

        x_flat = x.reshape(-1, self.in_features)
        output = torch.zeros(
            (x_flat.shape[0], self.out_features),
            dtype=torch.float32,
            device=x_flat.device,
        )

        with fp32_epilogue_context(x.device.type):
            for start in range(0, self.in_features, _CPU_INT8_DENSE_TILE_FEATURES):
                end = min(start + _CPU_INT8_DENSE_TILE_FEATURES, self.in_features)
                weight = _dequantize_int8_weight(
                    self.weight[:, start:end],
                    self.weight_scb,
                )
                output.add_(
                    torch.matmul(
                        x_flat[:, start:end].to(torch.float32),
                        weight.t(),
                    )
                )
                del weight

        if bias is not None:
            output.add_(bias.to(torch.float32))
        return output.reshape(x.shape[:-1] + (self.out_features,)).to(x.dtype)

    def _cpu_int8_tiled_forward(
        self,
        x: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run the tiled INT8 recompute with oneDNN BF16x3 on the CPU."""

        with cpu_bf16x3_matmul():
            return self._int8_dequant_tiled_forward(x, bias)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        self._ensure_unpacked()
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        self._ensure_unpacked()
        quant_state_key = f"{prefix}weight_quant_state"
        loaded_quant_state = state_dict.get(quant_state_key)
        if loaded_quant_state is not None and self.is_4bit:
            current = self._buffers.get("weight_quant_state")
            if current is None or current.shape != loaded_quant_state.shape:
                self._buffers["weight_quant_state"] = torch.empty_like(loaded_quant_state)
        stored_bias = state_dict.get(f"{prefix}bias")
        bias = self._buffers.get("bias")
        if self.is_4bit and stored_bias is not None and bias is not None and stored_bias.dtype != bias.dtype:
            self._buffers["bias"] = torch.empty_like(bias, dtype=stored_bias.dtype)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._cpu_packing_disabled = False
        self.quant_state = None
        self._quant_state_signature = None
        self._bnb4_weight_bound = None

    def _apply(self, fn, recurse=True):
        self._ensure_unpacked()
        bias = self._buffers.get("bias")
        if bias is None:
            return super()._apply(fn, recurse=recurse)

        # The stored bias is independent of the native compute dtype.
        # Hide it from the generic transform so ``to(bfloat16)``/``to(float16)``
        # cannot round it, then move it to the device the transform selected.
        # ``to_empty`` materializes buffers from uninitialized storage, so a
        # meta bias is recreated on the target device instead of copied.
        self._buffers["bias"] = None
        try:
            result = super()._apply(fn, recurse=recurse)
        finally:
            self._buffers["bias"] = bias
        target_device = self.weight.device
        bias_dtype = bias.dtype if self.is_4bit else torch.float32
        if bias.device.type == "meta" and target_device.type != "meta":
            self._buffers["bias"] = torch.empty_like(bias, device=target_device, dtype=bias_dtype)
        else:
            self._buffers["bias"] = bias.to(device=target_device, dtype=bias_dtype)
        return result

    def post_init(self):
        self._ensure_unpacked()
        super().post_init()
        if self.is_4bit:
            quant_state = self._refresh_quant_state(force=True)
            if torch.version.hip is None and self.compute_dtype in (None, torch.float16):
                self._update_4bit_weight_bound(quant_state)

    def model_frame_weight_dtype(self) -> Optional[torch.dtype]:
        if self.is_4bit:
            quant_state = getattr(self, "quant_state", None)
            return getattr(quant_state, "dtype", None)
        return torch.float32

    def _decode_model_frame_source(self, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        weight = self.effective_weight()
        return weight if dtype is None else weight.to(dtype=dtype)

    def dequantize_weight(self) -> torch.Tensor:
        self._ensure_unpacked()
        bnb = import_bitsandbytes()
        if self.is_4bit:
            quant_state = self._refresh_quant_state()
            return bnb.functional.dequantize_4bit(self.weight, quant_state=quant_state).contiguous()
        return _dequantize_int8_weight(self.weight, self.weight_scb).contiguous()

    def _wide_bias_4bit_tiled(
        self,
        x_compute: torch.Tensor,
        bias: Optional[torch.Tensor],
        family: str = "",
        *,
        weight_dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        """Bound a wide 4-bit bias reduction to output-row weight tiles."""

        if self.out_features <= _WIDE_BIAS_MIN_OUTFEATURES:
            return None
        element_size = _DTYPE_BYTES.get(self.compute_dtype or x_compute.dtype, 2)
        if (
            self.out_features * self.in_features * element_size
            < _WIDE_BIAS_MIN_FULL_BYTES
        ):
            return None
        if bias is None or not wide_bias_is_tileable(bias, self.out_features):
            return None
        if torch.is_grad_enabled() and (
            x_compute.requires_grad
            or bias.requires_grad
            or self.weight.requires_grad
        ):
            return None
        if bias.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            return None
        if weight_dtype is None and x_compute.dtype not in (torch.float16, torch.bfloat16):
            return None
        self._ensure_unpacked()
        quant_state = self._refresh_quant_state()
        if weight_dtype is None and x_compute.dtype != quant_state.dtype:
            return None
        rows = x_compute.numel() // self.in_features
        tile_width = _wide_bias_4bit_tile_width(
            quant_state, rows, family, weight_dtype=weight_dtype
        )
        if tile_width >= self.out_features:
            return None

        from .bitsandbytes_cuda import dequantize_4bit_rows

        weight_dtype = weight_dtype or quant_state.dtype

        def weight_tile(start: int, stop: int) -> torch.Tensor:
            tile = dequantize_4bit_rows(
                self.weight, quant_state, start, stop, out_dtype=weight_dtype
            )
            return tile.t()

        return linear_wide_bias_tiled(
            x_compute,
            weight_tile,
            self.out_features,
            bias,
            tile_width=tile_width,
            weight_dtype=weight_dtype,
        )

    def _wide_bias_4bit_fp32_activation(
        self,
        x_compute: torch.Tensor,
        bias: Optional[torch.Tensor],
        input_dtype: torch.dtype,
        compute_dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Preserve FP32 4-bit weight decode and bias reduction for small batches."""

        if bias is None or bias.dtype != torch.float32:
            return None
        if bias.ndim != 1 or bias.shape[0] != self.out_features:
            return None
        if compute_dtype != torch.float16 or torch.version.hip is not None:
            return None
        if self.weight.device.type != "cuda":
            return None
        if (
            bias.device != self.weight.device
            or x_compute.device != self.weight.device
        ):
            return None
        if torch.is_grad_enabled() and (
            x_compute.requires_grad
            or bias.requires_grad
            or self.weight.requires_grad
        ):
            return None
        rows = x_compute.numel() // self.in_features
        if rows > _WIDE_BIAS_FP16_DECODE_MAX_ROWS:
            return None
        weight_bytes = self.out_features * self.in_features * 2
        if (
            rows > _WIDE_BIAS_FP16_DECODE_ALWAYS_ROWS
            and weight_bytes < _WIDE_BIAS_FP16_DECODE_ROW34_MIN_BYTES
        ):
            return None
        self._ensure_unpacked()
        quant_state = self._refresh_quant_state()
        blocksize = int(getattr(quant_state, "blocksize", 0) or 0)
        if blocksize <= 0:
            return None
        if self.in_features % blocksize != 0:
            # Match the vendor fallback's FP32 weight decode so weight
            # rounding cannot perturb the dot product before bias cancellation.
            x_wide = x_compute.float()
            family = tuning_family(self.weight.device)
            if family in ("ada", "blackwell"):
                tiled = self._wide_bias_4bit_tiled(
                    x_wide, bias, family, weight_dtype=torch.float32
                )
                if tiled is not None:
                    return tiled.to(input_dtype)

            from .bitsandbytes_cuda import dequantize_4bit

            weight = dequantize_4bit(self.weight, quant_state, out_dtype=torch.float32)
            return linear_wide_bias(x_wide, weight, bias, out_dtype=input_dtype)
        bnb = import_bitsandbytes()
        out = bnb.matmul_4bit(
            x_compute.float(),
            self.weight,
            quant_state=quant_state,
            bias=bias,
        )
        return out.to(input_dtype)

    def pack(self, linear: nn.Module, scales: torch.Tensor, zeros: torch.Tensor, g_idx: torch.Tensor = None):
        self.pack_original(linear=linear, scales=scales, zeros=zeros, g_idx=g_idx)

    def pack_block(
        self,
        linear: nn.Module,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor = None,
        block_in: int = 8192,
        workers: int = 1,
    ):
        del block_in, workers
        self.pack_original(linear=linear, scales=scales, zeros=zeros, g_idx=g_idx)

    @torch.inference_mode(False)
    @torch.no_grad()
    def pack_original(
        self,
        linear: nn.Module,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor = None,
        smooth=None,
    ):
        del scales, zeros, g_idx

        self._ensure_unpacked()
        self._cpu_packing_disabled = False
        self._bnb4_weight_bound = None
        bnb = import_bitsandbytes()
        weight = to_cpu(_weight_to_matrix(linear))
        if self.is_4bit or smooth is not None:
            weight = _apply_optional_smoother(
                weight.clone(),
                smooth=smooth,
                group_size=self.smooth_block_size(),
                maxq=2 ** int(self.bits) - 1,
            )
        weight = weight.contiguous()

        if self.is_4bit:
            weight = weight.to(torch.float32 if self.compute_dtype == torch.float32 else self.compute_dtype)
            if (
                _mlx_quantization_available()
                and weight.numel() >= _MLX_4BIT_MIN_ELEMENTS
            ):
                qweight, quant_state = _quantize_4bit_weight_mlx_to_torch(
                    weight,
                    bnb=bnb,
                    quant_type=self.bnb_format,
                    block_size=self.bnb_block_size,
                    compress_statistics=self.bnb_compress_statistics,
                )
            else:
                qweight, quant_state = bnb.functional.quantize_4bit(
                    weight,
                    blocksize=self.bnb_block_size,
                    compress_statistics=self.bnb_compress_statistics,
                    quant_type=self.bnb_format,
                    quant_storage=torch.uint8,
                )
            self._buffers["weight"] = qweight.contiguous()
            for key, tensor in quant_state.as_dict(packed=True).items():
                self._buffers[_packed_state_key_to_buffer_name(key)] = tensor.contiguous()
            self._refresh_quant_state(force=True)
        else:
            if _mlx_quantization_available() and weight.numel() >= _MLX_INT8_MIN_ELEMENTS:
                qweight, scales = _quantize_int8_weight_mlx_to_torch(weight.float().to(torch.float16))
                outlier_cols = None
            else:
                # The row quantizer reads its input and widens each tile to FP32.
                # Avoid a full FP32 matrix while preserving the original cast
                # for dtypes outside the quantizer's exact absmax contract.
                if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    weight = weight.float()
                qweight, scales, outlier_cols = _int8_vectorwise_quant_fp32(weight)
            if outlier_cols is not None and outlier_cols.numel() > 0:
                raise NotImplementedError(
                    "BitsAndBytesLinear only supports the direct int8 vectorwise path without outlier routing."
                )
            self._buffers["weight"] = qweight.contiguous()
            self._buffers["weight_scb"] = scales.contiguous()

        if linear.bias is not None:
            # Keep the NF4/FP4 source dtype and the INT8 format's FP32 bias.
            bias_dtype = linear.bias.dtype if self.is_4bit else torch.float32
            bias = to_cpu(linear.bias.detach(), dtype=bias_dtype).contiguous()
            if "bias" in self._buffers:
                self._buffers["bias"] = bias
            else:
                self.register_buffer("bias", bias)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor):
        # The native INT8 vectorwise quantizer and matmul reject an M=0
        # problem, and bitsandbytes answers with ``Error invalid argument``
        # from ops.cu, which terminates the interpreter instead of raising.
        # Return the empty Linear output before any native launch.
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        bnb = import_bitsandbytes()

        input_dtype = x.dtype
        compute_dtype = self.compute_dtype if self.compute_dtype is not None else input_dtype
        bias = self.bias

        if self.is_4bit:
            x_compute = x.to(compute_dtype)
            # RDNA (and other tuned ROCm families) get a fused Triton GEMM for
            # the row band where the vendor HIP kernel is 2.4x-6.3x slower.
            # Below that band, and everywhere on CUDA/CPU, bitsandbytes stays.
            triton_backend = _triton_backend()
            if (
                triton_backend is not None
                and self.weight.device.type == "cuda"
                and not self._cpu_packing_active
                # The raw Triton launch has no backward; fall back to the
                # vendor kernel when autograd must flow through the input.
                and not (torch.is_grad_enabled() and x.requires_grad)
                and triton_backend.should_use(
                    self.weight.device,
                    compute_dtype,
                    x.numel() // self.in_features,
                    kernel=self.kernel,
                )
            ):
                quant_state = self._refresh_quant_state()
                out = triton_backend.matmul_4bit(
                    x_compute,
                    self.weight,
                    quant_state,
                    bias=bias,
                    out_dtype=input_dtype,
                )
                return out.to(input_dtype)
            if needs_wide_bias_epilogue(bias, compute_dtype):
                # The vendor 4-bit op requires matching dtypes. Decode only
                # for this call so the stored bias cancels the wide product.
                if input_dtype != compute_dtype:
                    x_compute = x_compute.float()
                if self.is_4bit:
                    rows = x_compute.numel() // self.in_features
                    element_size = _DTYPE_BYTES.get(
                        self.compute_dtype or x_compute.dtype, 2
                    )
                    weight_bytes = self.out_features * self.in_features * element_size
                    if (
                        rows <= _WIDE_BIAS_FP16_DECODE_MAX_ROWS
                        and (
                            rows <= _WIDE_BIAS_FP16_DECODE_ALWAYS_ROWS
                            or weight_bytes
                            >= _WIDE_BIAS_FP16_DECODE_ROW34_MIN_BYTES
                        )
                    ):
                        fp32_out = self._wide_bias_4bit_fp32_activation(
                            x_compute, bias, input_dtype, compute_dtype
                        )
                        if fp32_out is not None:
                            return fp32_out
                    if (
                        self.out_features > _WIDE_BIAS_MIN_OUTFEATURES
                        and weight_bytes >= _WIDE_BIAS_MIN_FULL_BYTES
                    ):
                        family = tuning_family(self.weight.device)
                        if family in ("ada", "blackwell"):
                            tiled = self._wide_bias_4bit_tiled(
                                x_compute, bias, family
                            )
                            if tiled is not None:
                                return tiled.to(input_dtype)
                return linear_wide_bias(x_compute, self.dequantize_weight(), bias).to(input_dtype)
            weight_bound = self._bnb4_weight_bound
            if weight_bound is None or weight_bound > 1.0:
                range_safe = self._range_safe_4bit_linear(
                    x_compute, bias, input_dtype, bnb
                )
                if range_safe is not None:
                    return range_safe
            if bias is not None and bias.dtype != compute_dtype:
                bias = bias.to(compute_dtype)
            if self._cpu_packing_active:
                if not self._cpu_packing_supported(x, compute_dtype):
                    self._ensure_unpacked(refresh=True)
                    quant_state = self._refresh_quant_state()
                    out = bnb.matmul_4bit(
                        x_compute,
                        self.weight.t(),
                        quant_state=quant_state,
                        bias=bias,
                    )
                else:
                    try:
                        out = bnb.matmul_4bit(
                            x_compute,
                            self.weight,
                            quant_state=self.quant_state,
                            bias=bias,
                        )
                    except Exception as exc:
                        log.debug("bitsandbytes CPU packed forward failed: %s", exc)
                        self._cpu_packing_disabled = True
                        self._ensure_unpacked(refresh=True)
                        quant_state = self._refresh_quant_state()
                        out = bnb.matmul_4bit(
                            x_compute,
                            self.weight.t(),
                            quant_state=quant_state,
                            bias=bias,
                        )
            elif self._cpu_packing_supported(x, compute_dtype):
                quant_state = self._refresh_quant_state()
                canonical_out = bnb.matmul_4bit(
                    x_compute,
                    self.weight.t(),
                    quant_state=quant_state,
                    bias=bias,
                )
                if self._pack_cpu():
                    try:
                        packed_out = bnb.matmul_4bit(
                            x_compute,
                            self.weight,
                            quant_state=self.quant_state,
                            bias=bias,
                        )
                    except Exception as exc:
                        log.debug("bitsandbytes CPU packed forward failed: %s", exc)
                        self._cpu_packing_disabled = True
                        self._ensure_unpacked(refresh=True)
                        out = canonical_out
                    else:
                        if self._cpu_packing_accuracy_ok(packed_out, canonical_out):
                            out = packed_out
                        else:
                            self._cpu_packing_disabled = True
                            self._ensure_unpacked(refresh=True)
                            out = canonical_out
                else:
                    out = canonical_out
            else:
                quant_state = self._refresh_quant_state()
                out = bnb.matmul_4bit(
                    x_compute,
                    self.weight.t(),
                    quant_state=quant_state,
                    bias=bias,
                )
            return out.to(input_dtype)

        rows = x.numel() // self.in_features
        if (
            not self._int8_dense_disabled
            and self.weight.device.type == "cpu"
            and not (torch.is_grad_enabled() and x.requires_grad)
            and _cpu_int8_dense_should_use(
                rows=rows,
                in_features=self.in_features,
                out_features=self.out_features,
                compute_dtype=compute_dtype,
                kernel=self.kernel,
            )
        ):
            return self._cpu_int8_tiled_forward(x, bias)

        if (
            self.weight.device.type == "cuda"
            and rows > _BNB_INT8_IMMA_MAX_ROWS
            and _int8_imma_misaligned(self.in_features, self.out_features)
        ):
            # cuBLASLt IMMA raises for these shapes once M > 16 (#4746).
            # Dequantize the INT8 weight and use the same bounded FP32 tiled
            # epilogue as the CPU recompute; decode-sized M stays native.
            return self._int8_dequant_tiled_forward(x, bias)

        # ``int8_vectorwise_quant`` and ``int8_linear_matmul`` are rank-2
        # kernels. Flatten arbitrary leading activation dimensions and restore
        # them afterwards. Without the flatten, a [batch, seq, K] activation
        # reduces the wrong axis in the row quantizer and the rank-2 row scale
        # no longer matches the rank-3 product in the epilogue. The copy is
        # required: ``reshape`` can return a row-strided view (for example
        # ``hidden[:, -1:, :]``), and the native quantizer reads ``data_ptr()``
        # as packed [M, K] rows instead of honoring the tensor strides.
        x_flat = x.reshape(-1, self.in_features).contiguous()

        if x.dtype == torch.float16:
            if x_flat.numel() <= _INT8_NATIVE_QUANT_MAX_ELEMENTS:
                x_int8, x_stats, outlier_cols = bnb.functional.int8_vectorwise_quant(
                    x_flat,
                    threshold=0.0,
                )
            else:
                # #5205: the native quantizer's 32-bit input indexing faults
                # above 2**31 elements, so chunk the same kernel by rows.
                x_int8, x_stats, outlier_cols = _int8_vectorwise_quant_native_chunked(
                    x_flat,
                    in_features=self.in_features,
                )
        else:
            x_int8, x_stats, outlier_cols = _int8_vectorwise_quant_fp32(x_flat)
        if outlier_cols is not None and outlier_cols.numel() > 0:
            raise NotImplementedError(
                "BitsAndBytesLinear only supports the direct int8 vectorwise path without outlier routing."
            )

        x_int8 = x_int8.contiguous()
        mm_out = bnb.functional.int8_linear_matmul(x_int8, self.weight)
        fits_native_epilogue = mm_out.numel() <= _INT8_NATIVE_EPILOGUE_MAX_ELEMENTS
        if x.dtype == torch.float16 and bias is None and fits_native_epilogue:
            # The native fused epilogue is safe without a bias: there is no
            # later cancellation that could be destroyed by its FP16 rounding.
            out = bnb.functional.int8_mm_dequant(mm_out, x_stats, self.weight_scb)
        else:
            # ``int8_mm_dequant`` runs its epilogue in FP16, which rounds (or
            # overflows) the partial sum before a cancelling bias is added. Keep
            # the row/column scales and the bias in FP32 and round once, in
            # bounded row chunks. #5097: at 2**31 output elements the native
            # epilogue also fails with ``Error invalid argument`` from ops.cu,
            # which exits the interpreter instead of raising.
            out = _int8_chunked_fp32_epilogue(
                mm_out,
                x_stats,
                self.weight_scb,
                bias=bias,
                out_dtype=input_dtype,
            )
        return out.reshape(x.shape[:-1] + (self.out_features,)).to(input_dtype)


BitsAndBytes4bitLinear = BitsAndBytesLinear

__all__ = [
    # Resolved lazily by module ``__getattr__``; ruff cannot see it as a global.
    "BITSANDBYTES_AVAILABLE",  # noqa: F822
    "BITSANDBYTES_INSTALL_HINT",
    "bitsandbytes_available",
    "BitsAndBytes4bitLinear",
    "BitsAndBytesLinear",
    "import_bitsandbytes",
]
