# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.config import (
    _normalize_fp8_fmt,
    _normalize_fp8_weight_block_size,
    _normalize_fp8_weight_scale_method,
)
from ...quantization.dtype import (
    available_float8_dtype_names,
    dequantize_fp8,
    device_supports_native_fp8,
)
from ...utils.backend import BACKEND
from ...utils.fp8_block_cuda import FP8_BLOCK_FORMATS, _repair_bf16, fp8_block_decode, fp8_block_decode_supported
from ...utils.fp8_lean_cuda import (
    fp8_lean_epilogue,
    fp8_lean_epilogue_supported,
    fp8_lean_epilogue_tiled,
)
from ...utils.fp8_prescale import fp8_lean_prescale
from ...utils.host import to_cpu
from ...utils.kernel import get_kernel_config
from ...utils.logger import setup_logger
from ...utils.rocm import IS_ROCM
from ...utils.tensor import _weight_to_matrix
from ...utils.torch import TORCH_HAS_COMPILE, dynamo_is_compiling, torch_compile
from . import WeightOnlyQuantLinear, empty_linear_output
from ._adapter_output import finish_adapter, finish_flat_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import autocast_active, fp32_epilogue_context, matmul_fp32_reduce


log = setup_logger()

_FP8_ACTIVATION_QUANT_METHODS = ("none", "per_token")

#: Activation row counts served by the fused block-scale product instead of
#: the single-pass decode plus a GEMM. The decode-in-the-loop tiling is
#: bandwidth-bound, so it wins at decode sizes; a general GEMM overtakes it from
#: roughly M=128 on narrow projections and M=256 on wide ones (measured on
#: sm_89 across K/N from 4096/1024 to 14336/4096).
_FUSED_DECODE_MAX_ROWS = 64
_FUSED_DECODE_MAX_ROWS_WIDE = 192
_FUSED_DECODE_WIDE_OUT_FEATURES = 2048

#: Fraction of the FP32 maximum a row's unscaled FP8 reduction may reach
#: before the Torch fallback rescales that row's activations by a power of two.
#: The unscaled codes carry the inverse weight scale, so a large inverse scale
#: (or a small multiplier) makes the reduction much larger than the
#: decoded-weight result; a BF16 activation near its maximum can then overflow
#: FP32 before the epilogue divides it back into range.
_LEAN_UNSCALED_HEADROOM = 0.25

#: Keep even a BF16 subnormal times the smallest FP8 code normal in FP32.
_LEAN_SMALL_ACTIVATION_BOOST = 2.0**32

#: Per-token W8A8 activation quantization works on an FP32 copy of the
#: activation rows. Rows are independent, so bound that working copy instead
#: of letting a long prefill allocate several full-size FP32 temporaries.
#: Below the direct element budget the single-pass path is faster than
#: chunking; above it, row chunks are capped at the scratch budget.
_FP8_QUANTIZE_DIRECT_ELEMENTS = 4 * 1024 * 1024
_FP8_QUANTIZE_SCRATCH_BYTES = 32 * 1024 * 1024

#: Upper bound on one decoded-weight chunk (FP32/FP64 working plane). Row and
#: output-column chunks are independent, so the forward decodes into bounded
#: slices and fills the caller-visible output directly.
_FP8_DECODE_SCRATCH_BYTES = 8 * 1024 * 1024

#: Upper bound on the per-row scratch used by ``_prescale_lean_activations``.
#: The row work (magnitude, mask and part writes) is bounded independently of
#: the token count; the returned two-part operand still holds every row.
_FP8_PRESCALE_SCRATCH_BYTES = 8 * 1024 * 1024

#: Per-call budgets for the BF16 lean W8A16 output-column tile: the cast code
#: panel and its FP32 product together.  The activation operand and the final
#: output stay whole because output columns are independent in the GEMM
#: reduction.  Decode and short prefill batches keep a tighter 48 MiB budget
#: so a wide reduction row stays cache-resident; longer prefills use 64 MiB
#: to amortise the GEMM tiles.
_FP8_LEAN_TILE_ROWS = 256
_FP8_LEAN_TILE_SMALL_ROW_BYTES = 48 * 1024 * 1024
_FP8_LEAN_TILE_BYTES = 64 * 1024 * 1024
_FP8_LEAN_CODE_SMALL_ROW_BYTES = 32 * 1024 * 1024
_FP8_LEAN_CODE_BYTES = 64 * 1024 * 1024

#: Per-call budget for one row slice of the lean Torch fallback epilogue.  Its
#: FP64 restore, scale and bias planes are bounded independently of the token
#: count; the activation-dtype output stays whole.
_FP8_LEAN_FALLBACK_EPILOGUE_BYTES = 16 * 1024 * 1024

#: Decode-sized batches keep the cache-resident output-column tile; larger
#: batches chunk rows so every GEMM keeps its full output width.  A row chunk
#: targets this per-chunk budget for the activation operand and FP32 product,
#: with a 512-row floor (1024 GEMM rows for the BF16 two-part operand) so
#: cuBLAS keeps its prefill throughput.
_FP8_LEAN_FALLBACK_COLUMN_TILE_ROWS = 16
_FP8_LEAN_FALLBACK_CHUNK_BYTES = 32 * 1024 * 1024
_FP8_LEAN_FALLBACK_MIN_CHUNK_ROWS = 512
#: Below this whole-plane staging estimate, the original single-panel Torch
#: path is already bounded and avoids the staging overhead.
_FP8_LEAN_FALLBACK_FULL_BYTES = 64 * 1024 * 1024

#: Candidate output-column tile widths.  GEMM throughput on the measured
#: Ada/Blackwell shapes favours power-of-two widths; 512 is the normal floor,
#: with 256 and 128 only reached for very large panels.
_FP8_LEAN_TILE_WIDTHS = (4096, 2048, 1024, 512, 256, 128)

#: Upper bound on the FP64 working weight plane used by the wide fallbacks.
#: Output columns are independent; larger chunks amortise GEMM launches while
#: staying far below a full ``N x K`` FP64 plane.
_FP8_WIDE_SCRATCH_BYTES = 24 * 1024 * 1024

#: Per-call budget for the W8A8 block-scale FP64 fallback. Its output column
#: chunks are wider because the GEMM reduction is FP64 and launch-bound below
#: the measured crossover; 64 MiB stays far under the old full weight plane.
_FP8_W8A8_BLOCK_SCRATCH_BYTES = 64 * 1024 * 1024

#: Per-call budget for one row slice of the W8A8 per-token scale epilogue.
#: Activation rows are independent in the per-token scale, bias and output
#: rounding, so the visible output stays whole while the FP64 scaled plane is
#: bounded independently of the token count.
_FP8_W8A8_EPILOGUE_SCRATCH_BYTES = 24 * 1024 * 1024

#: Per-call budget for one FP32 activation row slice in the block-scale
#: W8A16 FP32-decode fallback.  Activation rows are independent in the block
#: decode and FP32 matmul, so the output stays whole while the decoded weight
#: panel and activation slice stay bounded.
_FP8_BLOCK_FALLBACK_ACT_BYTES = 64 * 1024 * 1024

#: Full-plane activation, weight and product budget below which the block-scale
#: W8A16 FP32 fallback keeps its original single-GEMM path.  Larger
#: projections tile so the decoded weight and product never scale with the
#: layer shape.
_FP8_BLOCK_FALLBACK_FULL_BYTES = 96 * 1024 * 1024

#: Working-plane budget for one row chunk of a decoded block panel.  The
#: compute plane, expanded scale plane and target plane coexist for the chunk,
#: so this bounds their sum while keeping the chunk wide enough to amortise
#: kernel launches.
_FP8_BLOCK_PANEL_CHUNK_BYTES = 24 * 1024 * 1024

#: Combined decoded-panel plus FP32 product budget for the FP32 block fallback.
#: A 5120-column panel and its product fit when the product is narrow; wider
#: prefill products step down to 4096-column panels while the 24 MiB row chunks
#: bound the decode planes independently.
_FP8_BLOCK_FALLBACK_PANEL_BYTES = 96 * 1024 * 1024

#: Budget for the W8A8 block wide fallback's FP64 activation and product row
#: slice.  The fallback splits rows only when the whole FP64 activation plane
#: exceeds this, and keeps slices aligned to 1024 rows so the FP64 GEMM stays
#: at full throughput on Ada and Blackwell.
_FP8_W8A8_WIDE_ROW_BYTES = 128 * 1024 * 1024

#: Combined budget for the full-plane activation and FP32 product of the W8A8
#: block fast branch.  Below this size the original whole-plane path runs
#: unchanged; above it the per-token block product tiles rows and columns so
#: neither plane scales with the prefill token count.
_FP8_W8A8_BLOCK_FULL_BYTES = 64 * 1024 * 1024

#: Full-plane activation, weight and product budget below which the portable
#: W8A8 block fallback keeps the original single-GEMM path instead of paying
#: column-tiling overhead.  Larger projections tile so the decoded weight never
#: scales with the layer shape.
_FP8_W8A8_BLOCK_FULL_FALLBACK_BYTES = 128 * 1024 * 1024

#: Per-call budget for one FP32 activation row slice in the tiled W8A8 block
#: fast branch.  Rows are independent in the block decode and per-token scale,
#: so the FP8 code plane stays whole while the FP32 activation plane is bounded.
_FP8_W8A8_BLOCK_ACT_BYTES = 64 * 1024 * 1024

#: Upper bound on the decoded-weight panel and its FP32 product for the
#: block-scale single-pass decode.  Output columns are independent, so a wide
#: projection decodes bounded panels instead of materialising the full
#: ``[out_features, in_features]`` activation-dtype weight.  The 80 MiB
#: combined budget and the 5120-column leading width keep the panel GEMMs at
#: full-width latency on both Ada and Blackwell while cutting wide-prefill
#: scratch by about 40%; block-aligned fallback widths cover unusual block
#: sizes.
_FP8_BLOCK_DECODE_SCRATCH_BYTES = 80 * 1024 * 1024
_FP8_BLOCK_TILE_WIDTHS = (5120, 4096, 2048, 1024, 512, 256, 128)


#: ``(hip?, device index, output dtype) -> bool`` answers for the row-wise
#: ``torch._scaled_mm`` contract, measured once per process.
_SCALED_MM_ROW_SCALE_SUPPORT: dict = {}

#: ``(device index, fp8 dtype, output dtype) -> bool`` answers for the native
#: FP8 cast contract, measured once per process on HIP devices (#5429).
_NATIVE_FP8_CAST_SUPPORT: dict = {}


def _lean_tile_columns(
    out_features: int,
    in_features: int,
    rows: int,
    budget_bytes: int,
    code_budget_bytes: int,
    *,
    product_rows: int | None = None,
) -> int:
    """Width of one bounded lean output-column tile.

    One tile holds the activation-dtype code panel (2 bytes per weight) and
    the FP32 GEMM product (4 bytes per output element).  Output columns are
    independent in the reduction, so splitting them does not change the
    operands.  The code panel is also capped so a memory-bound decode tile
    stays cache-resident instead of streaming a wider panel than the GEMM can
    reuse.

    ``product_rows`` overrides the row count of that FP32 product for the
    Torch fallback, whose two-part BF16 activation operand doubles the GEMM
    rows.  It defaults to ``rows``.
    """

    if out_features <= 0:
        return 0
    if product_rows is None:
        product_rows = rows
    per_column = 2 * in_features + 4 * product_rows
    total_bytes = out_features * per_column
    if total_bytes < budget_bytes:
        return out_features
    for width in _FP8_LEAN_TILE_WIDTHS:
        if (
            width < out_features
            and width * per_column < budget_bytes
            and width * 2 * in_features <= code_budget_bytes
        ):
            return width
    fallback = _FP8_LEAN_TILE_WIDTHS[-1]
    return min(out_features, fallback)


def _lean_slice_metadata(
    tensor: torch.Tensor | None,
    start: int,
    stop: int,
    out_features: int,
) -> torch.Tensor | None:
    """Slice per-output metadata for one output-column tile, or broadcast it."""

    if tensor is None:
        return None
    if tensor.dim() == 1 and tensor.shape[0] == out_features:
        return tensor[start:stop]
    return tensor


def _lean_torch_epilogue(
    product: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    restore: torch.Tensor | None,
    out: torch.Tensor,
    *,
    start: int,
    stop: int,
    inverse: bool,
    scratch_bytes: int,
) -> None:
    """Write one Torch lean output-column tile into ``out[:, start:stop]``.

    ``product`` is the fresh FP32 GEMM result for this tile, with two halves
    when ``restore`` is present.  The activation-dtype code panel and FP32
    product are already bounded by the caller's tile width.  The FP64 restore,
    scale and bias planes are additionally sliced by rows under
    ``scratch_bytes`` so a wide tile cannot recreate a full-plane FP64
    temporary.  All arithmetic matches the untiled fallback element for
    element.
    """

    columns = stop - start
    if columns <= 0:
        return
    if restore is None:
        scaled = product
        if inverse:
            torch.div(scaled, scale, out=scaled)
        else:
            torch.mul(scaled, scale, out=scaled)
        if bias is not None:
            scaled.add_(bias)
        out[:, start:stop].copy_(scaled)
        return

    rows = out.shape[0]
    restore_col = restore if restore.dim() == 2 else restore.unsqueeze(1)
    shifted = restore_col > 1
    # Each row slice holds a FP64 restored plane and a FP64 withheld plane.
    chunk_rows = max(1, scratch_bytes // max(1, columns * 16))
    for row_start in range(0, rows, chunk_rows):
        row_stop = min(rows, row_start + chunk_rows)
        large = product[row_start:row_stop]
        small = product[rows + row_start:rows + row_stop]
        restored = large.double()
        restored.mul_(restore_col[row_start:row_stop])
        withheld = small.double()
        if bias is not None:
            # The second GEMM half only contributes on shifted rows. Zeros
            # multiplied by nonfinite codes can otherwise contaminate it.
            withheld.masked_fill_(~shifted[row_start:row_stop], 0.0)
        withheld.div_(_LEAN_SMALL_ACTIVATION_BOOST)
        restored.add_(withheld)
        del withheld
        if inverse:
            restored.div_(scale)
        else:
            restored.mul_(scale)
        dest = out[row_start:row_stop, start:stop]
        if bias is not None:
            restored.add_(bias)
            dest.copy_(restored)
            continue
        # Unshifted rows keep the original FP32 scale-and-round path.
        if inverse:
            torch.div(large, scale, out=large)
        else:
            torch.mul(large, scale, out=large)
        dest.copy_(large)
        torch.where(
            shifted[row_start:row_stop],
            restored.to(out.dtype),
            dest,
            out=dest,
        )


def _lean_full_output(
    activations: torch.Tensor,
    codes: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    restore: torch.Tensor | None,
    *,
    inverse: bool,
    dtype: torch.dtype,
) -> torch.Tensor:
    """The original whole-plane Torch lean output for small staging sizes."""

    output = torch.mm(activations, codes.t(), out_dtype=torch.float32)
    scale_output = torch.mul if not inverse else torch.div
    if restore is None:
        scaled = scale_output(output, scale)
        if bias is not None:
            scaled = scaled + bias
        return scaled.to(dtype)
    output, small_output = output.chunk(2, dim=0)
    shifted = restore > 1
    if bias is not None:
        small_output = torch.where(shifted, small_output, 0.0)
    restored = output.double() * restore + small_output.double() / _LEAN_SMALL_ACTIVATION_BOOST
    restored = scale_output(restored, scale)
    if bias is not None:
        return (restored + bias).to(dtype)
    return torch.where(shifted, restored.to(dtype), scale_output(output, scale).to(dtype))


def _block_decode_tile_columns(
    out_features: int,
    in_features: int,
    rows: int,
    dtype: torch.dtype,
    block_rows: int,
    budget_bytes: int | None = None,
) -> int:
    """Width of one bounded block-decode output-column tile.

    A tile holds the decoded weight panel in the activation dtype and the
    FP32-reduced GEMM product for those columns.  The weight panel's rows are
    output columns, so the width must be a multiple of ``block_rows`` for the
    scale grid slice to keep its exact per-block shape.  Output columns are
    independent in the reduction; splitting them does not change the operands.
    """

    if budget_bytes is None:
        budget_bytes = _FP8_BLOCK_DECODE_SCRATCH_BYTES
    if out_features <= 0:
        return 0
    element_bytes = torch.finfo(dtype).bits // 8
    per_column = element_bytes * in_features + 4 * rows
    if out_features * per_column <= budget_bytes:
        return out_features
    for width in _FP8_BLOCK_TILE_WIDTHS:
        if (
            width < out_features
            and width % block_rows == 0
            and width * per_column <= budget_bytes
        ):
            return width
    width = max(block_rows, min(out_features, budget_bytes // max(1, per_column)))
    width = min(width, 4096)
    width -= width % block_rows
    return max(block_rows, min(out_features, width))


def _w8a8_block_row_chunk(rows: int, in_features: int) -> int:
    """Rows of one FP32 activation slice under the W8A8 block budget.

    Activation rows are independent in the block decode and per-token scale.
    The slice width is a multiple of 256 when the budget admits one, keeping
    the FP32 GEMM tile at full throughput on Ada and Blackwell.
    """

    if rows <= 0:
        return 0
    row_bytes = max(1, in_features * 4)
    budget_rows = max(1, _FP8_W8A8_BLOCK_ACT_BYTES // row_bytes)
    aligned = (budget_rows // 256) * 256
    if aligned > 0:
        budget_rows = aligned
    return min(rows, budget_rows)


def _block_fallback_row_chunk(rows: int, in_features: int) -> int:
    """Rows of one FP32 activation slice under the W8A16 block fallback budget."""

    if rows <= 0:
        return 0
    row_bytes = max(1, in_features * 4)
    budget_rows = max(1, _FP8_BLOCK_FALLBACK_ACT_BYTES // row_bytes)
    aligned = (budget_rows // 256) * 256
    if aligned > 0:
        budget_rows = aligned
    return min(rows, budget_rows)


def _w8a8_block_fits_whole_plane(
    rows: int, in_features: int, out_features: int
) -> bool:
    """Whether the whole FP32 activation and product fit the bloat budget."""

    return rows * (in_features + out_features) * 4 <= _FP8_W8A8_BLOCK_FULL_BYTES


def _scale_per_token_output(
    output: torch.Tensor,
    scale_a: torch.Tensor,
    *,
    out_device: torch.device,
    out_dtype: torch.dtype,
    weight_scale: Optional[torch.Tensor] = None,
    weight_scale_inverse: bool = True,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply the per-token and weight scales, bias and final rounding.

    ``output`` is the unscaled FP32 ``[rows, out_features]`` product.  Each
    output row only depends on its own ``scale_a`` row, so the FP64 scaled
    plane is produced in bounded row slices and written into an
    activation-dtype output.  A caller that already owns a destination view
    passes it as ``out`` and avoids a second output-sized copy.  The
    arithmetic order (FP64 scale products, then bias, then one rounding) is
    unchanged; only the working plane is bounded.
    """

    rows, out_features = output.shape
    if out is None:
        out = torch.empty((rows, out_features), dtype=out_dtype, device=out_device)
    elif (
        out.shape != (rows, out_features)
        or out.dtype != out_dtype
        or out.device != out_device
    ):
        raise ValueError(
            "The per-token output destination must match the product shape, dtype and device."
        )
    if rows == 0 or out_features == 0:
        return out
    chunk_rows = max(
        1, _FP8_W8A8_EPILOGUE_SCRATCH_BYTES // max(1, out_features * 8)
    )
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        part = output[start:stop].double()
        part.mul_(scale_a[start:stop])
        if weight_scale is not None:
            if weight_scale_inverse:
                part.div_(weight_scale)
            else:
                part.mul_(weight_scale)
        if bias is not None:
            bias_part = (
                bias[start:stop]
                if bias.ndim == 2 and bias.shape[0] == rows
                else bias
            )
            part = part + bias_part
        # ``copy_`` rounds directly into ``out_dtype``; a separate cast tensor
        # would add a second output-sized transient beside the FP64 slice.
        source = part if part.device == out.device else part.to(device=out.device)
        out[start:stop].copy_(source)
        del source, part
    return out

#: ``KernelConfig.fp8_scaled_mm``: ``None`` (default) measures the contract,
#: ``True``/``False`` skip the measurement and force the answer. ``False``
#: keeps a device with a broken row-wise kernel (for example #5174) on the
#: correct dequantize + matmul path without paying for a probe; ``True`` is for
#: a deployment that already knows the kernel is correct.


def _is_compiling() -> bool:
    """Whether this call is being traced by ``torch.compile``/``torch.export``."""

    return dynamo_is_compiling()


def _tensor_version(tensor: torch.Tensor) -> int:
    """Return ``tensor._version``, or ``-1`` for an inference tensor.

    Tensors created inside ``torch.inference_mode()`` do not track a version
    counter, and reading ``_version`` on them raises. In-place writes to such a
    tensor are only legal inside inference mode, so the identity half of a
    payload key still covers a rebind.
    """

    try:
        return tensor._version
    except RuntimeError:
        return -1


def _probe_must_wait() -> bool:
    """Whether the current context cannot host a device-to-host capability probe.

    A measurement ends with a device-to-host read of its verdict, and
    CUDA-graph capture forbids that copy (the pre-#5195 probe also created a
    ``torch.Generator``, which dynamo cannot trace). Inside either context the
    answer is therefore "unknown", not "unsupported": callers take the correct
    fallback and do not cache it, so the fast path is still available to the
    next eager call.
    """

    if _is_compiling():
        return True
    # ``is_initialized`` avoids creating a CUDA context for a CPU-only load;
    # an uninitialised context cannot be capturing.
    if not torch.cuda.is_initialized():
        return False
    return torch.cuda.is_current_stream_capturing()


def _probe_fp8_codes(rows: int, cols: int, device: torch.device, offset: int) -> torch.Tensor:
    """Deterministic FP8 codes for the contract probe.

    Every entry is ``n / 16`` for an integer ``n`` in ``1..16``, which is exact
    in ``float8_e4m3fn``. Unlike ``torch.randn``, this needs no
    ``torch.Generator``, so the probe is traceable (#5195).
    """

    index = torch.arange(rows * cols, device=device, dtype=torch.int64)
    codes = ((index * 7 + offset) % 16 + 1).to(torch.float32) * 0.0625
    return codes.reshape(rows, cols).to(torch.float8_e4m3fn)


def _probe_scaled_mm_row_scale(device: torch.device, out_dtype: torch.dtype) -> torch.Tensor:
    """Device-side verdict for the row-wise ``_scaled_mm`` contract.

    Returns a 0-dim bool tensor, so measuring performs no host synchronisation:
    no ``bool()``, no ``torch.allclose`` and no ``torch.Generator``. Only
    ``_scaled_mm_row_scale_verdict`` reads it, and only outside capture and
    tracing.
    """

    rows, inner, cols = 16, 32, 16
    x_q = _probe_fp8_codes(rows, inner, device, offset=1)
    w_q = _probe_fp8_codes(cols, inner, device, offset=5)
    scale_a = torch.linspace(0.5, 1.5, rows, device=device, dtype=torch.float32).reshape(rows, 1)
    scale_b = torch.linspace(0.5, 1.5, cols, device=device, dtype=torch.float32).reshape(1, cols)
    reference = (x_q.float() @ w_q.t().float()) * scale_a * scale_b
    out = torch._scaled_mm(
        x_q, w_q.t(), scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype
    )
    return torch.isclose(out.float(), reference, rtol=2e-2, atol=1e-2).all()


def _scaled_mm_row_scale_verdict(
    device: torch.device, out_dtype: torch.dtype
) -> Optional[bool]:
    """Whether this device computes the row-wise ``_scaled_mm`` contract.

    ``_scaled_mm`` takes ``scale_a=(tokens, 1)`` and ``scale_b=(1, out_features)``
    and is documented to apply both. On sm_121 with torch 2.11.0+cu130 the
    ``float16`` output silently drops the row-wise scaling: it returns a result
    ~1e3x away from ``(A @ B) * scale_a * scale_b`` and raises nothing (#5174),
    while the same call with ``bfloat16`` output is correct. A caller therefore
    cannot detect the defect from an exception, and the answer depends on the
    requested output dtype. The contract is measured once per process, device
    and output dtype and memoised on the device index, so the per-forward guard
    costs one dict lookup.

    ``None`` means "this context could not measure it" -- a CUDA-graph capture,
    a ``torch.compile`` trace, or an allocation failure. It is deliberately not
    cached: the fallback runs for this call and the next eager call asks again,
    so a probe that could not run never disables the fast path for the process
    (#5195).
    """

    override = get_kernel_config().fp8_scaled_mm
    if override is not None:
        return override

    index = device.index
    if index is None:  # pragma: no cover - tensors always carry an index
        index = torch.cuda.current_device()
    key = (IS_ROCM, index, out_dtype)
    cached = _SCALED_MM_ROW_SCALE_SUPPORT.get(key)
    if cached is not None:
        return cached

    if _probe_must_wait():
        return None

    try:
        supported = bool(_probe_scaled_mm_row_scale(device, out_dtype))
    except torch.cuda.OutOfMemoryError:
        # An allocation failure says nothing about the kernel contract.
        return None
    except Exception:
        # A build/kernel rejection is a real answer for this combination.
        supported = False

    if _probe_must_wait():
        # Defensive: the context turned into capture/tracing mid-measurement.
        return supported

    _SCALED_MM_ROW_SCALE_SUPPORT[key] = supported
    if not supported:
        log.warn.once(
            "FP8: `torch._scaled_mm` does not compute the row-wise scale contract on "
            f"this device for `{str(out_dtype).replace('torch.', '')}` output; per-token "
            "(W8A8) layers use the dequantize + matmul path."
        )
    return supported


def _scaled_mm_row_scale_supported(device: torch.device, out_dtype: torch.dtype) -> bool:
    """``True`` only when the contract is known and correct for this device.

    An unmeasured combination (``None`` above) reports ``False`` for this call
    but stays uncached, so a capture-time or traced call cannot poison the
    process-wide answer (#5195).
    """

    return _scaled_mm_row_scale_verdict(device, out_dtype) is True


def _compare_fp8_casts(expected: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    """Whether *actual* matches *expected* for every code, NaN payloads aside.

    A NaN cannot contribute a finite value to a matmul and the IEEE conversion
    contract does not pin its sign or payload, so two casts agree when they
    agree on which codes are NaN and are bit-equal on the rest. ROCm preserves
    the source NaN payload while the CPU reference canonicalises it; comparing
    raw bits rejected every otherwise bit-exact ROCm cast (#5570). NaN-ness
    itself is still compared, so a cast that turns a NaN into a number (or the
    reverse) is rejected.
    """

    expected_nan = torch.isnan(expected)
    nan_matches = torch.equal(expected_nan, torch.isnan(actual))
    finite = ~expected_nan
    bits_match = (
        actual[finite].view(torch.uint8) == expected[finite].view(torch.uint8)
    ).all()
    return torch.tensor(nan_matches, dtype=torch.bool) & bits_match


def _probe_native_fp8_cast(
    device: torch.device, fp8_dtype: torch.dtype, out_dtype: torch.dtype
) -> torch.Tensor:
    """Device-side verdict for the native FP8 -> *out_dtype* cast.

    Every 8-bit pattern is a code in each of the four FP8 formats, so the 256
    patterns cover the whole domain. The CPU cast is the reference: a device
    whose cast matches it for every non-NaN code cannot lose weight precision
    when the lean epilogue casts the codes to the activation dtype (#5429).
    NaN payloads are allowed to differ (#5570); see ``_compare_fp8_casts``.
    Returns a 0-dim bool tensor.
    """

    codes = torch.arange(256, dtype=torch.uint8).view(fp8_dtype)
    expected = codes.to(out_dtype)
    actual = to_cpu(codes.to(device).to(out_dtype))
    return _compare_fp8_casts(expected, actual)


def _native_fp8_cast_verdict(
    device: torch.device, fp8_dtype: torch.dtype, out_dtype: torch.dtype
) -> Optional[bool]:
    """Whether this device casts every FP8 code to *out_dtype* bit-exactly.

    CUDA casts are already qualified, so the answer is ``True`` without a
    measurement there. HIP targets are not: gfx1201 is bit-exact for all four
    formats and both activation dtypes, but the gate used to reject every ROCm
    device wholesale (#5429). The cast is therefore measured once per process,
    device and dtype pair, like the row-wise ``torch._scaled_mm`` contract
    above. ``None`` means this context could not measure it (a CUDA-graph
    capture or a ``torch.compile`` trace); the caller keeps the reference path
    for this call without caching a "no".
    """

    if not IS_ROCM:
        return True

    index = device.index
    if index is None:  # pragma: no cover - tensors always carry an index
        index = torch.cuda.current_device() if device.type == "cuda" else -1
    key = (index, fp8_dtype, out_dtype)
    cached = _NATIVE_FP8_CAST_SUPPORT.get(key)
    if cached is not None:
        return cached

    if _probe_must_wait():
        return None

    try:
        supported = bool(_probe_native_fp8_cast(device, fp8_dtype, out_dtype))
    except torch.cuda.OutOfMemoryError:
        # An allocation failure says nothing about the cast contract.
        return None
    except Exception:
        # A build/kernel rejection is a real answer for this combination.
        supported = False

    if _probe_must_wait():
        # Defensive: the context turned into capture/tracing mid-measurement.
        return supported

    _NATIVE_FP8_CAST_SUPPORT[key] = supported
    if not supported:
        log.warn.once(
            "FP8: the native "
            f"`{str(fp8_dtype).replace('torch.', '')}` -> "
            f"`{str(out_dtype).replace('torch.', '')}` cast is not bit-exact on "
            "this device; row/tensor FP8 layers use the dequantize + matmul path."
        )
    return supported


def _native_fp8_cast_supported(
    device: torch.device, fp8_dtype: torch.dtype, out_dtype: torch.dtype
) -> bool:
    """``True`` only when the cast contract is known and bit-exact.

    An unmeasured combination reports ``False`` for this call but stays
    uncached, so a capture-time or traced call cannot poison the process-wide
    answer (#5195, #5429).
    """

    return _native_fp8_cast_verdict(device, fp8_dtype, out_dtype) is True


def _normalize_fp8_activation_quant_method(value: Optional[str]) -> str:
    """Normalize the activation-quantization policy of a Torch FP8 layer.

    ``none`` keeps the layer weight-only (W8A16): the packed FP8 weight is
    dequantized for the current matmul and activations stay in FP16/BF16.
    ``per_token`` explicitly opts into W8A8 with one activation scale per
    token. There is deliberately no per-tensor activation mode: a per-tensor
    amax makes a row's output depend on its batch neighbours.
    """

    normalized = "none" if value is None else str(value).strip().lower()
    if normalized not in _FP8_ACTIVATION_QUANT_METHODS:
        raise ValueError(
            "FP8 activation quantization must be one of "
            f"{{{', '.join(repr(method) for method in _FP8_ACTIVATION_QUANT_METHODS)}}}, "
            f"got `{value}`."
        )
    return normalized


def _validate_fp8_activation_quant_format(fmt: str, method: str) -> None:
    if method == "per_token" and fmt == "float8_e8m0fnu":
        raise ValueError(
            "FP8 `per_token` activation quantization requires a signed FP8 format; "
            "`float8_e8m0fnu` is unsigned."
        )


def _normalize_linear_scale_semantics(value: Optional[str]) -> str:
    """Normalize a loaded checkpoint's ``weight_scale_inv`` convention.

    A loaded HF/DeepSeek checkpoint can store a multiplier under the
    historical ``weight_scale_inv`` name, while legacy GPT-QModel checkpoints
    store an inverse. This wrapper decodes either.
    """

    normalized = "inverse" if value is None else str(value).strip().lower()
    if normalized not in {"inverse", "multiplier"}:
        raise ValueError(
            "FP8 weight scale semantics must be 'inverse' or 'multiplier', "
            f"got `{value}`."
        )
    return normalized
def _fp8_dtype_from_name(fmt: str) -> torch.dtype:
    return getattr(torch, _normalize_fp8_fmt(fmt))


def _compute_scale_inv(abs_max: torch.Tensor, fp8_max: float) -> torch.Tensor:
    abs_max = abs_max.to(torch.float32)
    eps = torch.finfo(torch.float32).tiny
    return torch.where(
        abs_max > 0,
        # tiny bounds the denominator but does not bound the quotient: even
        # fp8_max / tiny overflows FP32. Keep zero*scale finite too.
        (torch.full_like(abs_max, float(fp8_max)) / abs_max.clamp_min(eps)).clamp_max(torch.finfo(torch.float32).max),
        torch.ones_like(abs_max),
    )


class TorchFP8Linear(WeightOnlyQuantLinear):
    # FP8 stores the scaled weight and its inverse scale; either one missing
    # decodes to zeros or a wrong scale (the issue measured a 20.2 logit diff).
    CHECKPOINT_REQUIRED_BUFFERS = ("weight", "weight_scale_inv")

    # Measured on GB10 (sm_121), torch 2.11.0+cu130: eager, dynamo, aot_eager,
    # inductor and reduce-overhead pass, and an explicit torch.cuda.graph
    # capture succeeds with output matching eager.
    # CPU, torch 2.16.0.dev20261021+cpu: the CPU forward is plain tensor
    # math and reaches ``INDUCTOR`` (dynamo/aot_eager/inductor pass); only
    # the CUDA path is capture-safe, so the base stays ``CUDAGRAPH``.

    # Trace-clean: ``forward`` branches only on host-visible constants (device
    # type, dtypes, shapes, config strings) and every decision that needs a
    # device-to-host read -- the rowwise ``_scaled_mm`` contract and the
    # decoded-weight range bound -- is resolved eagerly by
    # ``_warm_runtime_decisions()`` at load/opt-in, never from the traced or
    # captured forward (#5195). Measured on
    # sm_121 (tiny Llama, 4 prompts x 32 greedy tokens): static-cache decode
    # 0.126 s eager -> 0.055 s compiled (2.3x, 1 graph, 0 breaks); the reporter
    # of #4669 measured 0.77 s -> 0.175 s on a 4090. FP8 is the format that
    # gains the most from the static-cache auto-compile, so opting out was a
    # 4x regression (#4739).
    # torch-npu 2.9 exposes FP8 dtypes on CPU, but CANN rejects float8 tensors
    # on Ascend devices, so FP8 is not an NPU-capable torch backend yet.
    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.COMPILE,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.CUDAGRAPH,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        backends=(BACKEND.FP8_TORCH,),
        methods=(METHOD.FP8,),
        formats={FORMAT.FP8: 15},
        bits=(8,),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32, torch.int64),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    QUANT_TYPE = "fp8"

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
        adapter: Adapter = None,
        register_buffers: bool = True,
        format: str = "float8_e4m3fn",
        weight_scale_method: str = "row",
        weight_block_size: Optional[Tuple[int, int]] = None,
        weight_scale_semantics: str = "inverse",
        activation_quant_method: str = "none",
        **kwargs,
    ):
        self.fp8_format = _normalize_fp8_fmt(format)
        self.fp8_dtype = _fp8_dtype_from_name(self.fp8_format)
        block_size = _normalize_fp8_weight_block_size(weight_block_size)
        self.weight_scale_method = _normalize_fp8_weight_scale_method(
            weight_scale_method,
            weight_block_size=block_size,
        )
        self.weight_block_size = block_size
        self.weight_scale_semantics = _normalize_linear_scale_semantics(weight_scale_semantics)
        # Weight-only by default. ``per_token`` is the only supported W8A8
        # opt-in; see ``set_activation_quant_method``.
        self.activation_quant_method = _normalize_fp8_activation_quant_method(
            activation_quant_method
        )
        _validate_fp8_activation_quant_format(self.fp8_format, self.activation_quant_method)
        self._scaled_mm_hard_disabled = False
        # Set when a HIP build cannot cast this format natively, so later forwards
        # go straight to the validated CPU path instead of retrying the GPU cast.
        self._native_dequant_disabled = False
        # The block-scale decode plan is payload-derived and published as one
        # immutable ``(key, value)`` tuple: a free-threaded reader sees either
        # the old pair or the new pair, never a new key with the old value
        # (#5592). ``_invalidate_compiled`` drops the tuple.
        self._fp8_block_plan: Optional[tuple] = None
        # Range-bound cache for the in-dtype weight narrowing, keyed on the
        # inverse-scale payload so a rebind or in-place ``copy_`` recomputes it
        # (#5592). ``post_init`` warms it, so a captured/traced forward only
        # reads it (#5195).
        self._decoded_weight_cache: Optional[tuple] = None
        # Host verdict for the current scale payload. Resolve it eagerly so
        # captured forwards can validate the payload without a device read.
        self._scaled_mm_weight_scale_cache: Optional[tuple] = None

        super().__init__(
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            backend=kwargs.pop("backend", BACKEND.FP8_TORCH),
            adapter=adapter,
            register_buffers=False,
            pack_dtype=pack_dtype,
            **kwargs,
        )

        self._compiled_forward = None

        if register_buffers:
            self._allocate_buffers(bias=bias)

    @classmethod
    def validate_once(cls):
        if not available_float8_dtype_names():
            return False, RuntimeError("TorchFP8Linear requires a PyTorch build with FP8 dtypes.")
        return True, None

    def post_init(self):
        """Resolve the host-side runtime decisions after the weight is loaded.

        ``gptqmodel_post_init`` runs this on the final device, which is the last
        safe moment to measure a capability: a later ``torch.cuda.graph``
        capture or ``torch.compile`` trace must not synchronise the device
        (#5195).
        """

        super().post_init()
        self._warm_runtime_decisions()

    def _warm_runtime_decisions(self) -> None:
        """Measure the device-to-host decisions ``forward`` must not make.

        The rowwise ``_scaled_mm`` contract, the decoded-weight range bound
        and the FP32 multiplier verdict can require device-to-host reads.
        Resolve them in eager code. During capture or tracing, an unresolved
        decision uses the fallback until an eager call can measure it (#5195).
        """

        if _probe_must_wait():
            return
        weight = getattr(self, "weight", None)
        scale = getattr(self, "weight_scale_inv", None)
        if weight is None or scale is None or weight.device.type == "meta":
            return

        # ``_invalidate_compiled`` clears this cache on every device/dtype move.
        self._decoded_weight_absmax_bound()

        if self.activation_quant_method != "per_token" or weight.device.type != "cuda":
            return
        if self.weight_scale_method in {"tensor", "row"}:
            # Resolve the multiplier's representability now: ``forward`` must
            # not synchronise the device to answer it (#5195).
            self._scaled_mm_weight_scale_is_finite(device=weight.device)
            _native_fp8_cast_supported(weight.device, self.fp8_dtype, torch.float16)
        for out_dtype in self._scaled_mm_out_dtypes():
            _scaled_mm_row_scale_supported(weight.device, out_dtype)

    def smooth_block_size(self) -> int:
        if self.weight_scale_method == "block" and self.weight_block_size is not None:
            return self.weight_block_size[1]
        return -1

    def _scale_shape(self) -> tuple[int, ...]:
        if self.weight_scale_method == "tensor":
            return ()
        if self.weight_scale_method == "row":
            return (self.out_features,)
        if self.weight_block_size is None:
            raise ValueError("TorchFP8Linear block scaling requires `weight_block_size`.")
        block_rows, block_cols = self.weight_block_size
        # A checkpoint may use ceil blocking, where the last block covers only
        # the remainder of the axis. Store that compact grid instead of
        # expanding it to the dense weight shape (#5593).
        return (
            (self.out_features + block_rows - 1) // block_rows,
            (self.in_features + block_cols - 1) // block_cols,
        )

    def _allocate_buffers(self, *, bias: bool) -> None:
        weight = torch.zeros((self.out_features, self.in_features), dtype=self.fp8_dtype)
        scale = torch.ones(self._scale_shape(), dtype=torch.float32)

        if "weight" in self._buffers:
            self.weight = weight
        else:
            self.register_buffer("weight", weight)

        if "weight_scale_inv" in self._buffers:
            self.weight_scale_inv = scale
        else:
            self.register_buffer("weight_scale_inv", scale)

        if bias:
            # Preserve the full checkpoint bias range. Forward narrows a
            # working copy to the activation dtype after reading the buffer.
            bias_tensor = torch.zeros(self.out_features, dtype=torch.float32)
            if "bias" in self._buffers:
                self.bias = bias_tensor
            else:
                self.register_buffer("bias", bias_tensor)
        else:
            self.bias = None

    def list_buffers(self):
        buffers = []
        if hasattr(self, "weight") and self.weight is not None:
            buffers.append(self.weight)
        if hasattr(self, "weight_scale_inv") and self.weight_scale_inv is not None:
            buffers.append(self.weight_scale_inv)
        if hasattr(self, "bias") and self.bias is not None:
            buffers.append(self.bias)
        return buffers

    @property
    def qweight(self) -> torch.Tensor:
        """The packed FP8 weight, under the name PEFT's GPTQ dispatcher reads.

        ``TorchFP8Linear`` stores its codes in ``weight`` (the name the FP8
        checkpoint and ``WeightOnlyQuantLinear`` use), while every other
        trainable GPT-QModel kernel keeps them in ``qweight``. PEFT routes each
        ``BaseQuantLinear`` through ``peft.tuners.lora.gptq.dispatch_gptq``,
        which does ``target.qweight = target_base_layer.qweight`` and therefore
        raised ``AttributeError`` before any LoRA training could start (#4948).
        The setter exists because the dispatcher then writes that same tensor
        back: ``target`` is this module when it is not already a
        ``BaseTunerLayer``, so ``target.qweight = ...`` lands here. It rebinds
        ``weight`` and keeps the slot's kind, so a rebind cannot silently turn a
        parameter into a plain tensor.
        """

        return self.weight

    @qweight.setter
    def qweight(self, value: torch.Tensor) -> None:
        if "weight" in self._parameters:
            self.weight = torch.nn.Parameter(value, requires_grad=value.requires_grad)
        else:
            self.weight = value

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, format={self.fp8_format}, "
            f"weight_scale_method={self.weight_scale_method}, "
            f"activation_quant_method={self.activation_quant_method}"
        )

    def set_activation_quant_method(self, method: str) -> "TorchFP8Linear":
        """Select the activation arithmetic explicitly.

        ``"none"`` (the default) runs W8A16: the FP8 weight tile is dequantized
        for the current matmul and activations keep their input dtype.
        ``"per_token"`` opts into W8A8, quantizing each token to FP8 with its
        own scale before ``torch._scaled_mm``.
        """

        normalized = _normalize_fp8_activation_quant_method(method)
        _validate_fp8_activation_quant_format(self.fp8_format, normalized)
        self.activation_quant_method = normalized
        self._scaled_mm_hard_disabled = False
        # The documented W8A8 opt-in: measure the contract now, while the caller
        # is in plain eager code, so a later capture/trace keeps the fast path
        # instead of falling back to dequantize + matmul (#5195).
        self._warm_runtime_decisions()
        return self

    def _weight_to_matrix(self, linear: nn.Module) -> torch.Tensor:
        return _weight_to_matrix(linear)

    def _refuse_fp8_encode(self, *_args, **_kwargs):
        raise ValueError(
            "FP8 is load-only: GPT-QModel no longer quantizes or exports FP8 "
            "weights. Load a production FP8 checkpoint (transformers "
            "`FineGrainedFP8`, DeepSeek/Qwen block scales, NVIDIA ModelOpt, "
            "MXFP8, or NVFP8) instead."
        )

    pack = _refuse_fp8_encode
    pack_block = _refuse_fp8_encode
    pack_gpu = _refuse_fp8_encode
    pack_original = _refuse_fp8_encode

    def _resolve_target(self, device=None, dtype=None) -> tuple[torch.device, torch.dtype]:
        target_device = self.weight.device if device is None else torch.device(device)
        target_dtype = torch.float32 if dtype is None else dtype
        return target_device, target_dtype

    def _expanded_scale_inv(self, *, target_device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        scale_inv = self.weight_scale_inv
        if scale_inv.device != target_device or scale_inv.dtype != target_dtype:
            scale_inv = scale_inv.to(device=target_device, dtype=target_dtype)

        if self.weight_scale_method == "tensor":
            return scale_inv
        if self.weight_scale_method == "row":
            return scale_inv.view(-1, 1)
        if self.weight_block_size is None:
            raise ValueError("TorchFP8Linear block scaling requires `weight_block_size`.")
        if scale_inv.shape == (self.out_features, self.in_features):
            # An element-wise scale is already dense; repeating it as a block
            # grid would apply only its first row/column.
            return scale_inv

        block_rows, block_cols = self.weight_block_size
        expanded = scale_inv.repeat_interleave(block_rows, dim=0)
        expanded = expanded.repeat_interleave(block_cols, dim=1)
        rows, cols = self.weight.shape
        if expanded.shape[0] < rows:
            expanded = torch.cat([expanded, expanded[-1:].expand(rows - expanded.shape[0], -1)], dim=0)
        if expanded.shape[1] < cols:
            expanded = torch.cat([expanded, expanded[:, -1:].expand(-1, cols - expanded.shape[1])], dim=1)
        return expanded[:rows, :cols]

    def dequantize_weight(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        target_device, target_dtype = self._resolve_target(device=device, dtype=dtype)

        # Older GPUs can store the module on CUDA but still miss native FP8 math.
        # In that case, dequantize on CPU directly to fp16/bf16 and only then move.
        prefer_cpu_dequant = target_device.type == "cpu"
        # PyTorch's CUDA cast path for E8M0 currently produces NaNs when used as a
        # dense weight matrix, so force the validated CPU LUT path for that format.
        if self.fp8_format == "float8_e8m0fnu":
            prefer_cpu_dequant = True
        if target_device.type == "cuda" and not IS_ROCM and not device_supports_native_fp8(target_device):
            prefer_cpu_dequant = True

        if not prefer_cpu_dequant and not self._native_dequant_disabled:
            try:
                return self._dequantize_native(target_device=target_device, target_dtype=target_dtype)
            except Exception as exc:
                # This is a *ROCm* probe only.  HIP builds advertise FP8 support
                # differently from CUDA and ``get_device_capability`` cannot be
                # trusted there, so the native cast is attempted once instead.
                # On gfx1201 both ``float8_e4m3fn`` and ``float8_e4m3fnuz`` casts
                # work (measured), so this only fires on builds that lack one.
                # On NVIDIA a failure is a real error (including OOM) and must
                # propagate instead of silently turning into a CPU copy.
                if not IS_ROCM or target_device.type != "cuda":
                    raise
                self._native_dequant_disabled = True
                log.warn.once(
                    f"FP8 native `{self.fp8_format}` dequantization on {target_device} failed "
                    f"({type(exc).__name__}: {exc}); falling back to CPU dequantization "
                    "for the rest of this module's lifetime."
                )

        return self._dequantize_cpu(target_device=target_device, target_dtype=target_dtype)

    def _expanded_scale_chunk(
        self,
        start: int,
        stop: int,
        *,
        target_device: torch.device,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Expand a compact block-scale grid for ``weight[start:stop]`` only.

        Mirrors ``_expanded_scale_inv`` row and column padding/cropping without
        allocating the full ``N x K`` plane.
        """

        block_rows, block_cols = self.weight_block_size
        rows, cols = self.weight.shape
        scale = self.weight_scale_inv
        if scale.shape == (rows, cols):
            chunk = scale[start:stop]
            if chunk.device != target_device or chunk.dtype != compute_dtype:
                chunk = chunk.to(device=target_device, dtype=compute_dtype)
            return chunk
        if scale.device != target_device or scale.dtype != compute_dtype:
            scale = scale.to(device=target_device, dtype=compute_dtype)
        first = start // block_rows
        last = min(scale.shape[0], (stop - 1) // block_rows + 1)
        block = scale[first:last].repeat_interleave(block_rows, dim=0)
        offset = start - first * block_rows
        needed = stop - start
        if block.shape[0] < offset + needed:
            block = torch.cat(
                [
                    block,
                    block[-1:].expand(offset + needed - block.shape[0], block.shape[1]),
                ],
                dim=0,
            )
        block = block[offset : offset + needed]
        expanded = block.repeat_interleave(block_cols, dim=1)
        if expanded.shape[1] < cols:
            expanded = torch.cat(
                [expanded, expanded[:, -1:].expand(needed, cols - expanded.shape[1])],
                dim=1,
            )
        return expanded[:, :cols]

    def _decode_weight_chunk(
        self,
        start: int,
        stop: int,
        *,
        target_device: torch.device,
        target_dtype: torch.dtype,
        compute_dtype: torch.dtype = torch.float32,
        cast_device: torch.device | None = None,
        apply_scale: bool = True,
        weight: torch.Tensor | None = None,
        scale_inv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode ``weight[start:stop]`` into ``target_dtype`` without a full plane.

        FP8 codes are widened exactly, the stored scale is applied in
        ``compute_dtype``, and the chunk is rounded once into ``target_dtype``.
        A padded block-scale grid divides aligned full blocks in place and
        broadcasts only the partial trailing row or column scale, so a
        non-divisible checkpoint never expands a full ``N x K`` or chunk-sized
        scale plane.  Unaligned chunks keep the expanded-chunk fallback.
        """

        weight = self.weight if weight is None else weight
        rows, cols = weight.shape
        codes = weight[start:stop]
        if cast_device is not None:
            # Older devices cannot cast FP8 codes directly; route through FP32
            # on the same device that owns the cast, then widen if requested.
            if codes.device != cast_device:
                codes = codes.to(device=cast_device)
            deq = codes.float()
            if deq.device != target_device or compute_dtype != torch.float32:
                deq = deq.to(device=target_device, dtype=compute_dtype)
        else:
            if codes.device != target_device:
                codes = codes.to(device=target_device)
            deq = codes if codes.dtype == compute_dtype else codes.to(dtype=compute_dtype)

        if not apply_scale:
            return deq.to(dtype=target_dtype)

        scale_inv = self.weight_scale_inv if scale_inv is None else scale_inv
        multiply = self.weight_scale_semantics == "multiplier"
        method = self.weight_scale_method
        if method == "tensor":
            if scale_inv.device != target_device or scale_inv.dtype != compute_dtype:
                scale_inv = scale_inv.to(device=target_device, dtype=compute_dtype)
            if multiply:
                deq.mul_(scale_inv)
            else:
                deq.div_(scale_inv)
        elif method == "row":
            if scale_inv.device != target_device or scale_inv.dtype != compute_dtype:
                scale_inv = scale_inv.to(device=target_device, dtype=compute_dtype)
            flat = scale_inv.reshape(-1)
            if flat.numel() == 1:
                scale_chunk = flat.view(1, 1)
            else:
                scale_chunk = flat[start:stop].view(-1, 1)
            if multiply:
                deq.mul_(scale_chunk)
            else:
                deq.div_(scale_chunk)
        else:
            if self.weight_block_size is None:
                raise ValueError("TorchFP8Linear block scaling requires `weight_block_size`.")
            block_rows, block_cols = self.weight_block_size
            if scale_inv.device != target_device or scale_inv.dtype != compute_dtype:
                scale_inv = scale_inv.to(device=target_device, dtype=compute_dtype)
            if scale_inv.shape == (rows, cols):
                scale_chunk = scale_inv[start:stop]
                if multiply:
                    deq.mul_(scale_chunk)
                else:
                    deq.div_(scale_chunk)
            else:
                if (
                    rows % block_rows == 0
                    and cols % block_cols == 0
                    and start % block_rows == 0
                    and (stop - start) % block_rows == 0
                ):
                    view = deq.view(
                        (stop - start) // block_rows,
                        block_rows,
                        cols // block_cols,
                        block_cols,
                    )
                    scale_chunk = scale_inv[start // block_rows : stop // block_rows]
                    if multiply:
                        view.mul_(scale_chunk[:, None, :, None])
                    else:
                        view.div_(scale_chunk[:, None, :, None])
                else:
                    # A padded block grid still divides most of the chunk as
                    # full block views.  Only the partial trailing row or
                    # column block needs a broadcast edge scale, so a padded
                    # checkpoint never expands a full same-shape scale plane.
                    nrows = stop - start
                    first_block = start // block_rows
                    full_rows, rem_rows = divmod(nrows, block_rows)
                    full_cols, rem_cols = divmod(cols, block_cols)
                    need_rows = full_rows + (1 if rem_rows else 0)
                    need_cols = full_cols + (1 if rem_cols else 0)
                    if (
                        start % block_rows == 0
                        and cols > 0
                        and first_block + need_rows <= scale_inv.shape[0]
                        and need_cols <= scale_inv.shape[1]
                    ):
                        scale_block = scale_inv[
                            first_block : first_block + need_rows, :need_cols
                        ]
                        main_rows = full_rows * block_rows
                        main_cols = full_cols * block_cols
                        if full_rows and full_cols:
                            view = deq[:main_rows, :main_cols].view(
                                full_rows, block_rows, full_cols, block_cols
                            )
                            scale_view = scale_block[:full_rows, :full_cols]
                            if multiply:
                                view.mul_(scale_view[:, None, :, None])
                            else:
                                view.div_(scale_view[:, None, :, None])
                        if rem_cols and full_rows:
                            edge = deq[:main_rows, main_cols:]
                            edge_scale = scale_block[
                                :full_rows, full_cols
                            ].repeat_interleave(block_rows, dim=0)
                            if multiply:
                                edge.mul_(edge_scale[:, None])
                            else:
                                edge.div_(edge_scale[:, None])
                        if rem_rows:
                            tail = deq[main_rows:]
                            tail_scale = scale_block[full_rows, :need_cols]
                            if block_cols > 1:
                                tail_scale = tail_scale.repeat_interleave(
                                    block_cols, dim=0
                                )[:cols]
                            if multiply:
                                tail.mul_(tail_scale[None, :])
                            else:
                                tail.div_(tail_scale[None, :])
                    else:
                        scale_chunk = self._expanded_scale_chunk(
                            start,
                            stop,
                            target_device=target_device,
                            compute_dtype=compute_dtype,
                        )
                        if multiply:
                            deq.mul_(scale_chunk)
                        else:
                            deq.div_(scale_chunk)
        return deq.to(dtype=target_dtype)

    def _decode_block_panel(
        self,
        start: int,
        stop: int,
        *,
        target_device: torch.device,
        target_dtype: torch.dtype,
        compute_dtype: torch.dtype = torch.float32,
        weight: torch.Tensor | None = None,
        scale_inv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode one output-column panel in row chunks as a GEMM operand.

        Returns ``weight[start:stop]`` transposed into the GEMM orientation
        ``(in_features, stop - start)``.  On CUDA the plane is contiguous so
        cuBLAS selects the same fast GEMM layout as ``dequantize_weight``; on
        CPU it is a transpose view of the ``(stop - start, in_features)``
        decode plane, avoiding a transpose copy.  The internal compute, target
        and any expanded block-scale planes are bounded to
        ``_FP8_BLOCK_PANEL_CHUNK_BYTES`` per row chunk, so a padded or
        non-divisible block-scale grid never expands beside the whole panel.
        """

        weight = self.weight if weight is None else weight
        cols = weight.shape[1]
        transpose = target_device.type != "cpu"
        panel = torch.empty(
            (cols, stop - start) if transpose else (stop - start, cols),
            dtype=target_dtype,
            device=target_device,
        )
        if stop <= start or cols == 0:
            return panel if transpose else panel.t()
        compute_bytes = torch.empty(0, dtype=compute_dtype).element_size()
        target_bytes = torch.empty(0, dtype=target_dtype).element_size()
        # A compact block grid divides in the compute dtype without an expanded
        # scale plane; padded or element-wise scales add a same-size scale plane.
        expanded = not self._block_scale_matches_weight()
        per_weight = compute_bytes + (compute_bytes if expanded else 0)
        if target_dtype != compute_dtype:
            per_weight += target_bytes
        cpu_fast = target_device.type == "cpu" and self.weight_scale_method == "block"
        if cpu_fast:
            # Match ``_dequantize_cpu``: one chunk holds the FP32 decode result
            # beside its expanded block-scale plane.
            chunk_rows = max(
                1, _FP8_DECODE_SCRATCH_BYTES // max(1, cols * 8)
            )
        else:
            chunk_rows = max(
                1, _FP8_BLOCK_PANEL_CHUNK_BYTES // max(1, cols * per_weight)
            )
        for row_start in range(start, stop, chunk_rows):
            row_stop = min(stop, row_start + chunk_rows)
            if cpu_fast:
                codes_cpu = to_cpu(weight[row_start:row_stop])
                scale_chunk = self._expanded_scale_chunk(
                    row_start,
                    row_stop,
                    target_device=torch.device("cpu"),
                    compute_dtype=torch.float32,
                )
                tile = dequantize_fp8(
                    codes_cpu,
                    scale_inv=scale_chunk,
                    scale_semantics=self.weight_scale_semantics,
                    axis=None,
                    target_dtype=target_dtype,
                )
                del codes_cpu, scale_chunk
            else:
                tile = self._decode_weight_chunk(
                    row_start,
                    row_stop,
                    target_device=target_device,
                    target_dtype=target_dtype,
                    compute_dtype=compute_dtype,
                    weight=weight,
                    scale_inv=scale_inv,
                )
            if transpose:
                panel[:, row_start - start : row_stop - start].copy_(tile.t())
            else:
                panel[row_start - start : row_stop - start].copy_(tile)
            del tile
        return panel if transpose else panel.t()

    def _dequantize_native(
        self, *, target_device: torch.device, target_dtype: torch.dtype, compute_dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        rows, cols = self.weight.shape
        out = torch.empty((cols, rows), dtype=target_dtype, device=target_device)
        if rows == 0 or cols == 0:
            return out
        # Widening FP8 codes is exact. Decode independent output rows into a
        # bounded working chunk and fill the visible [in, out] plane directly,
        # avoiding both a full FP32 plane and a second transposed copy.
        chunk_rows = max(
            1,
            _FP8_DECODE_SCRATCH_BYTES
            // max(1, cols * torch.empty((), dtype=compute_dtype).element_size()),
        )
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            tile = self._decode_weight_chunk(
                start,
                stop,
                target_device=target_device,
                target_dtype=target_dtype,
                compute_dtype=compute_dtype,
            )
            out[:, start:stop] = tile.t()
            # Release the consumed tile before decoding the next one.
            del tile
        return out

    def _dequantize_cpu(self, *, target_device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        # Pass the stored scale through with its declared semantics so an
        # inverse scale is divided out directly. Recreating its reciprocal
        # first overflows FP32 for a finite scale below 2**-128 and turns an
        # exact decode into ``inf``/``NaN`` (#5654).
        rows, cols = self.weight.shape
        out = torch.empty((cols, rows), dtype=target_dtype, device=target_device)
        if rows == 0 or cols == 0:
            return out

        method = self.weight_scale_method
        scale_inv = self.weight_scale_inv
        if method == "tensor":
            scale_cpu = to_cpu(scale_inv, dtype=torch.float32)
        elif method == "row":
            scale_cpu = to_cpu(scale_inv, dtype=torch.float32).reshape(-1)
        else:
            scale_cpu = None

        # One chunk holds the FP32 decode result and, for block scales, the
        # chunk-sized expanded scale plane beside it.
        chunk_rows = max(1, _FP8_DECODE_SCRATCH_BYTES // max(1, cols * 8))
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            codes_cpu = to_cpu(self.weight[start:stop])
            if method == "tensor":
                scale_chunk = scale_cpu
                axis = 0
            elif method == "row":
                scale_chunk = scale_cpu if scale_cpu.numel() == 1 else scale_cpu[start:stop]
                axis = 0
            else:
                if self.weight_block_size is None:
                    raise ValueError("TorchFP8Linear block scaling requires `weight_block_size`.")
                scale_chunk = self._expanded_scale_chunk(
                    start,
                    stop,
                    target_device=torch.device("cpu"),
                    compute_dtype=torch.float32,
                )
                axis = None
            chunk = dequantize_fp8(
                codes_cpu,
                scale_inv=scale_chunk,
                scale_semantics=self.weight_scale_semantics,
                axis=axis,
                target_dtype=target_dtype,
            )
            if target_device.type != "cpu":
                chunk = chunk.to(device=target_device)
            out[:, start:stop] = chunk.t()
            del chunk, codes_cpu, scale_chunk
        return out

    def _scaled_mm_weight_multiplier(self, *, device: torch.device) -> torch.Tensor:
        """The per-column weight multiplier in FP32, before layout expansion."""

        scale_inv = self.weight_scale_inv
        if scale_inv.device != device:
            scale_inv = scale_inv.to(device=device)
        scale = scale_inv.to(torch.float32)
        if self.weight_scale_semantics == "inverse":
            scale = torch.reciprocal(scale)
        return scale

    def _scaled_mm_weight_scale(self, *, device: torch.device) -> torch.Tensor:
        scale = self._scaled_mm_weight_multiplier(device=device)
        if self.weight_scale_method == "tensor":
            # Rowwise ``_scaled_mm`` scaling requires a per-column scale_b even
            # when the weight scale itself is per-tensor.
            return scale.reshape(1, 1).expand(1, self.out_features).contiguous()
        if self.weight_scale_method == "row":
            return scale.view(1, -1).contiguous()
        raise NotImplementedError("scaled_mm is only used for tensorwise or rowwise FP8 scales.")

    def _scaled_mm_weight_scale_is_finite(self, *, device: torch.device) -> bool:
        """Whether the FP32 weight multiplier handed to ``_scaled_mm`` is finite.

        The FP32 reciprocal of a finite inverse scale such as ``2**-128``
        overflows. Key the host verdict on the current payload so a warm
        forward can use it without a device-to-host read.
        """

        cache = self._scaled_mm_weight_scale_cache
        if _is_compiling():
            # Dynamo cannot guard the payload's pointer and mutation version.
            # The wide epilogue divides by the live inverse scale in FP64.
            return self.weight_scale_semantics == "multiplier" and cache is not None and cache[1]
        key = (device, self._scale_payload_key())
        if cache is not None and cache[0] == key:
            return cache[1]
        if _probe_must_wait():
            # Capture can compare host metadata but must defer a fresh read.
            return False
        finite = bool(torch.isfinite(self._scaled_mm_weight_multiplier(device=device)).all())
        self._scaled_mm_weight_scale_cache = (key, finite)
        return finite

    def _quantize_input_for_scaled_mm(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fp8_max = torch.finfo(self.fp8_dtype).max
        # W8A8 always uses one activation scale per token. A per-tensor amax
        # would couple every row's output to the largest activation in the
        # batch, so it is never used here.
        if _is_compiling():
            # Keep the traced graph identical; the bounded eager path below
            # loops over row chunks.
            x_work = x_flat.to(torch.float32)
            scale_inv = _compute_scale_inv(x_work.abs().amax(dim=1, keepdim=True), fp8_max)
            x_q = torch.clamp(x_work * scale_inv, min=-fp8_max, max=fp8_max).to(self.fp8_dtype)
            return x_q, torch.reciprocal(scale_inv).to(torch.float32)

        rows, cols = x_flat.shape
        if rows * cols <= _FP8_QUANTIZE_DIRECT_ELEMENTS:
            x_work = x_flat.to(torch.float32, copy=True)
            scale_inv = _compute_scale_inv(x_work.abs().amax(dim=1, keepdim=True), fp8_max)
            x_work.mul_(scale_inv)
            x_work.clamp_(min=-fp8_max, max=fp8_max)
            return x_work.to(self.fp8_dtype), torch.reciprocal(scale_inv).to(torch.float32)

        chunk_rows = max(1, _FP8_QUANTIZE_SCRATCH_BYTES // max(1, cols * 4))
        if rows <= chunk_rows:
            x_work = x_flat.to(torch.float32, copy=True)
            abs_max = torch.maximum(
                x_work.amax(dim=1, keepdim=True), -x_work.amin(dim=1, keepdim=True)
            )
            scale_inv = _compute_scale_inv(abs_max, fp8_max)
            x_work.mul_(scale_inv)
            x_work.clamp_(min=-fp8_max, max=fp8_max)
            return x_work.to(self.fp8_dtype), torch.reciprocal(scale_inv).to(torch.float32)

        x_q = torch.empty((rows, cols), dtype=self.fp8_dtype, device=x_flat.device)
        scale_a = torch.empty((rows, 1), dtype=torch.float32, device=x_flat.device)
        x_work = torch.empty((min(rows, chunk_rows), cols), dtype=torch.float32, device=x_flat.device)
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            chunk = x_work[: stop - start]
            chunk.copy_(x_flat[start:stop])
            abs_max = torch.maximum(
                chunk.amax(dim=1, keepdim=True), -chunk.amin(dim=1, keepdim=True)
            )
            scale_inv = _compute_scale_inv(abs_max, fp8_max)
            chunk.mul_(scale_inv)
            chunk.clamp_(min=-fp8_max, max=fp8_max)
            x_q[start:stop].copy_(chunk)
            scale_a[start:stop].copy_(torch.reciprocal(scale_inv))
        return x_q, scale_a

    def _uses_per_token_activations(self, x_flat: torch.Tensor) -> bool:
        return self.activation_quant_method == "per_token" and not (
            torch.is_grad_enabled()
            and (x_flat.requires_grad or self.weight.requires_grad or self.weight_scale_inv.requires_grad)
        )

    def _scaled_mm_out_dtype(self, x_flat: torch.Tensor) -> torch.dtype:
        """Output dtype ``_forward_scaled_mm`` requests, and the probe's key.

        Rowwise scaling is the W8A8 contract: ``scale_a`` is ``(tokens, 1)`` and
        ``scale_b`` is ``(1, out_features)``. HIP only emits BF16 from that
        kernel; CUDA can keep FP32 so a bias is added before the final rounding.
        """

        return torch.bfloat16 if IS_ROCM else (
            torch.float32 if self.bias is not None else x_flat.dtype
        )

    def _scaled_mm_out_dtypes(self) -> tuple[torch.dtype, ...]:
        """Every output dtype ``_scaled_mm_out_dtype`` can return for this layer.

        Mirrors the per-input answer without an input tensor, so the contract
        can be measured at opt-in/load time. Bias-free CUDA layers request the
        activation dtype, which is FP16 or BF16; a bias keeps FP32 so the
        epilogue can add it before the final rounding.
        """

        if IS_ROCM:
            return (torch.bfloat16,)
        if self.bias is not None:
            return (torch.float32,)
        return (torch.float16, torch.bfloat16)

    def _can_use_scaled_mm(self, x_flat: torch.Tensor) -> bool:
        # ROCm support is decided by the guarded call in ``forward``, not by
        # ``get_device_capability`` (meaningless under HIP).  Measured on gfx1201
        # (R9700, torch 2.16/ROCm 7.16): ``_scaled_mm`` accepts the OCP
        # ``float8_e4m3fn``/``float8_e5m2`` encodings and raises
        # ``HIPBLAS_STATUS_NOT_SUPPORTED`` for the AMD-native
        # ``float8_e4m3fnuz``/``float8_e5m2fnuz`` ones, i.e. the opposite of
        # what the gfx9x CDNA path historically did.  The first failure is
        # logged once and the module then stays on dequantize + matmul.
        return (
            not self._scaled_mm_hard_disabled
            and hasattr(torch, "_scaled_mm")
            and x_flat.device.type == "cuda"
            # Tensorwise amax on an empty input would disable this path permanently.
            and x_flat.numel() > 0
            # ``torch._scaled_mm`` quantizes activations. It is only correct
            # for this weight-only layer when W8A8 was explicitly requested.
            and self._uses_per_token_activations(x_flat)
            and self.weight_scale_method in {"tensor", "row"}
            and x_flat.dtype in {torch.float16, torch.bfloat16}
            # HIP's rowwise kernel emits BF16 only. FP16 activations and a
            # bias both need a wide result before the final output cast.
            and not (IS_ROCM and (x_flat.dtype != torch.bfloat16 or self.bias is not None))
            # The W8A8 contract is the row-wise scale layout. Some devices
            # accept it and return a wrong result without raising (#5174), so
            # the contract is measured once per process for the exact output
            # dtype this forward would request. Inside capture/tracing the
            # answer is unknown, so this call takes the correct fallback
            # without caching a "no" (#5195).
            and _scaled_mm_row_scale_supported(
                x_flat.device, self._scaled_mm_out_dtype(x_flat)
            )
            and x_flat.shape[-1] == self.in_features
            and self.in_features % 16 == 0
            and self.out_features % 16 == 0
        )

    # Read the real buffer's metadata when tracing a fixed checkpoint. Dynamo
    # cannot compare a traced data_ptr() or branch on a traced tensor version.
    @torch.compiler.assume_constant_result
    def _scale_payload_key(self) -> Optional[tuple]:
        """Identity of the current inverse-scale payload, in-place edits included.

        ``id``/``data_ptr`` catch a rebind (including a ``_buffers[...]`` write,
        which bypasses ``__setattr__``); ``_version`` catches an in-place
        ``copy_`` or slice write that keeps the storage address. Both the
        decoded-weight bound and the block-decode plan key on this tuple, so a
        scale change cannot leave a stale answer behind (#5592).
        """

        if torch.compiler.is_exporting():
            # Export may substitute fake buffers with no accessible storage.
            return None
        scale = self.weight_scale_inv
        return (
            id(scale),
            scale.data_ptr(),
            _tensor_version(scale),
            scale.dtype,
            scale.device,
        )

    @property
    def _fp8_block_plan_key(self) -> Optional[tuple]:
        """The cached block-decode plan key; assign ``None`` to force a recompute."""

        plan = self._fp8_block_plan
        return None if plan is None else plan[0]

    @_fp8_block_plan_key.setter
    def _fp8_block_plan_key(self, value: Optional[tuple]) -> None:
        if value is not None:
            raise AttributeError("the block-decode plan key is derived; assign None to clear it")
        self._fp8_block_plan = None

    @property
    def _decoded_weight_bound_ready(self) -> bool:
        """Whether the range-bound cache still describes the current scale payload."""

        cache = self._decoded_weight_cache
        return cache is not None and cache[0] == self._scale_payload_key()

    def _decoded_weight_absmax_bound(self) -> Optional[float]:
        """Upper bound on ``|decoded weight|`` without materialising it.

        Stored codes are bounded by ``finfo(fp8_dtype).max`` and the scale is
        either multiplied in or divided in, so only the (small) scale tensor is
        needed. ``None`` means no bound could be established, and callers keep
        the wide path.
        """
        cache = self._decoded_weight_cache
        scale = self.weight_scale_inv
        key = self._scale_payload_key()
        if key is None:
            return None
        if cache is not None and cache[0] == key:
            return cache[1]
        if _probe_must_wait():
            # A cold or stale cache would require a host read. Use the wide
            # path during capture or tracing and refresh the bound eagerly.
            return None
        bound: Optional[float] = None
        smallest_scale: Optional[float] = None
        block_products_fit = False
        try:
            code_max = float(torch.finfo(self.fp8_dtype).max)
        except (TypeError, ValueError):
            code_max = None
        if code_max is not None and scale.numel() > 0:
            scale_abs = to_cpu(scale.detach(), dtype=torch.float32).abs()
            smallest_scale = float(scale_abs.min())
            if self.weight_scale_semantics == "multiplier":
                bound = code_max * float(scale_abs.max())
            else:
                bound = float("inf") if smallest_scale == 0.0 else code_max / smallest_scale
            if self.weight_scale_method == "block":
                # The token scale can restore a tiny code product only if
                # decode and reduction have not already rounded it to zero.
                info = torch.finfo(self.fp8_dtype)
                min_code = info.tiny * info.eps
                if self.weight_scale_semantics == "multiplier":
                    min_product = min_code ** 2 * smallest_scale
                else:
                    largest_scale = float(scale_abs.max())
                    min_product = min_code ** 2 / largest_scale if largest_scale else 0.0
                block_products_fit = min_product >= torch.finfo(torch.float32).tiny
        self._decoded_weight_cache = (key, bound, smallest_scale, block_products_fit)
        return bound

    def _weights_fit_activation_dtype(self, dtype: torch.dtype) -> bool:
        """Whether every decoded weight stays finite in *dtype* when narrowed.

        An exponent range is not sufficient. BF16 spans the FP32 exponent
        range but keeps only 8 significand bits, so a finite FP32 value just
        above BF16's maximum rounds to ``inf`` when narrowed. Check the decoded
        bound against the target dtype's own finite maximum, as FP16 already
        does.
        """
        if dtype not in (torch.float16, torch.bfloat16):
            return False
        bound = self._decoded_weight_absmax_bound()
        return bound is not None and bound <= float(torch.finfo(dtype).max)

    def _native_gemm_eligible(
        self,
        x_flat: torch.Tensor,
        device_type: str | None = None,
        *,
        check_weight_range: bool = True,
    ) -> bool:
        """Whether both GEMM operands can use the activation dtype.

        By default, the decoded weights must fit. The BF16 row/tensor
        epilogue can skip this check because its GEMM uses the FP8 codes.
        A wide checkpoint bias stays in the FP32 epilogue (#4681).
        ``device_type`` can stand in for an accelerator in CPU tests.
        """

        device_type = x_flat.device.type if device_type is None else device_type
        return (
            x_flat.dtype in (torch.float16, torch.bfloat16)
            and device_type == "cuda"
            and not autocast_active(device_type)
            and (not check_weight_range or self._weights_fit_activation_dtype(x_flat.dtype))
        )

    def _inverse_scales_are_nonzero(self) -> bool:
        """Whether every inverse scale is nonzero, so the epilogue can divide.

        A zero inverse scale decodes a stored code to ``inf``/``NaN`` on the
        full-weight path. Dividing the product by it would instead turn a zero
        product into ``NaN`` and a nonzero one into ``inf``, which differs for
        exactly the rows whose dot product cancels to zero. Those payloads keep
        the exact reference path.
        """

        if not self._decoded_weight_bound_ready:
            if _probe_must_wait():
                # Unknown while capturing/tracing; keep the exact reference
                # path instead of synchronising the device (#5195).
                return False
            self._decoded_weight_absmax_bound()
        cache = self._decoded_weight_cache
        smallest_scale = None if cache is None else cache[2]
        return smallest_scale is not None and smallest_scale > 0.0

    def _block_scale_matches_weight(self) -> bool:
        """Whether the block scale has the exact per-block shape of the weight.

        Padded or cropped checkpoint scales are handled by
        ``_expanded_scale_inv`` on the reference path; the in-dtype block
        decode only accepts the exact divisible layout.
        """

        if self.weight_block_size is None:
            return False
        block_rows, block_cols = self.weight_block_size
        rows, cols = self.weight.shape
        if rows % block_rows or cols % block_cols:
            return False
        return self.weight_scale_inv.shape == (rows // block_rows, cols // block_cols)

    def _lean_epilogue_eligible(self, x_flat: torch.Tensor) -> bool:
        """Whether the scale can move from the weight into an output epilogue.

        Row and tensor scales apply to the FP32 product. The BF16 GEMM
        sees only the FP8 codes, so a decoded weight can exceed BF16 or FP32
        range while the scaled product stays finite. Block scales apply to
        the weight before GEMM and require the decoded weight to fit. FP16
        retains its decoded-weight range check for all scale methods.

        Everything this gate rejects keeps the existing dequantize-then-matmul
        fallback: a device whose measured native FP8 cast is not
        bit-exact (ROCm measures it once per process, #5429), the E8M0 format
        (its CUDA cast produces NaNs), a disabled native cast, a non-range-safe
        payload, zero inverse scales, padded block scales, and an autograd graph
        that needs the wide-GEMM ``Function``.
        """

        if self._native_dequant_disabled:
            return False
        if self.fp8_format == "float8_e8m0fnu":
            return False
        if self.weight_scale_method not in {"row", "tensor", "block"}:
            return False
        check_weight_range = x_flat.dtype == torch.float16 or self.weight_scale_method == "block"
        if not self._native_gemm_eligible(x_flat, check_weight_range=check_weight_range):
            return False
        if not _native_fp8_cast_supported(x_flat.device, self.fp8_dtype, x_flat.dtype):
            return False
        if torch.is_grad_enabled() and (
            x_flat.requires_grad
            or self.weight.requires_grad
            or self.weight_scale_inv.requires_grad
        ):
            return False
        if (
            self.weight_scale_semantics == "inverse"
            and not self._inverse_scales_are_nonzero()
        ):
            return False
        if self.weight_scale_method == "block" and not self._block_scale_matches_weight():
            return False
        return True

    def _block_decode_plan(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[bool, bool]:
        """Payload facts for the block-scale decode, computed once per payload.

        The checks below inspect shapes and read the smallest scale tensor on
        the host, which is far too slow for a per-forward gate. They depend
        only on the stored payload and its placement, so the answer is cached
        and invalidated by ``_invalidate_compiled`` and by a weight/scale
        rebind (the cache key carries both storage addresses). Returns
        ``(decode, fused)``.
        """

        weight = self.weight
        key = (
            weight.data_ptr(),
            self._scale_payload_key(),
            device,
            dtype,
            self._native_dequant_disabled,
        )
        # Read the pair into one local and publish it with one assignment: a
        # concurrent reader cannot observe a new key next to the old value
        # under ``PYTHON_GIL=0`` (#5592).
        plan = self._fp8_block_plan
        if plan is not None and plan[0] == key:
            return plan[1]

        if _probe_must_wait():
            # Deciding needs the smallest scale on the host. Inside a graph
            # capture or a trace that copy is forbidden, so this call takes
            # the portable decode and does not cache the answer.
            return (False, False)
        value = self._compute_block_decode_plan(device=device, dtype=dtype)
        self._fp8_block_plan = (key, value)
        return value

    def _compute_block_decode_plan(
        self, *, device: torch.device, dtype: torch.dtype
    ) -> tuple[bool, bool]:
        if self.weight_scale_method != "block" or self.weight_block_size is None:
            return (False, False)
        if self.fp8_format not in FP8_BLOCK_FORMATS:
            return (False, False)
        if self._native_dequant_disabled:
            return (False, False)
        weight = self.weight
        scale = self.weight_scale_inv
        if weight.device != device or scale.device != device:
            return (False, False)
        if not self._block_scale_matches_weight():
            return (False, False)
        if self.weight_scale_semantics == "inverse" and not self._inverse_scales_are_nonzero():
            # A zero inverse scale decodes a code to inf and can turn a zero
            # product into NaN. Keep the exact reference path for it.
            return (False, False)
        if device.type != "cuda" or IS_ROCM:
            return (False, False)
        block_rows, block_cols = self.weight_block_size
        block = (int(block_rows), int(block_cols))
        # A checkpoint may store the tiny per-block scale narrower than FP32;
        # the forward converts one small tensor per call, so the plan only needs
        # the float kind, not the exact storage width.
        # Keep range checks common to both paths. Narrowing 65536 to FP16
        # before the GEMM would turn a finite dot into NaN (#5405).
        if not scale.is_floating_point() or not self._decode_dtype_is_range_safe(dtype):
            return (False, False)
        decode = fp8_block_decode_supported(
            weight,
            scale.to(dtype=torch.float32) if scale.dtype != torch.float32 else scale,
            fp8_format=self.fp8_format,
            block_size=block,
            dtype=dtype,
        )
        # Only the fused CUDA product needs the optional compiler.
        from ...utils.fp8_block_triton import fp8_block_gemv_payload_supported

        fused = fp8_block_gemv_payload_supported(
            weight,
            scale,
            fp8_format=self.fp8_format,
            block_size=block,
            dtype=dtype,
        ) and self._native_gemm_eligible_dtype(dtype)
        return (decode, fused)

    def _decode_dtype_is_range_safe(self, dtype: torch.dtype) -> bool:
        """Whether a decoded block weight can be narrowed into *dtype*.

        ``_forward_block_decode`` decodes into the activation dtype before the
        FP32-reduced GEMM, so it inherits the finite-range requirement of the
        native GEMM. FP32 is the decode dtype itself, so it adds no narrowing.
        FP16 and BF16 both need the decoded-weight bound that
        ``_weights_fit_activation_dtype`` establishes: BF16 shares FP32's
        exponent range but not its mantissa, so a finite FP32 value just above
        BF16's maximum rounds to ``inf`` when narrowed. A payload above it
        keeps the exact reference path, which decodes and multiplies in FP32
        and narrows only the result.
        """

        if dtype == torch.float32:
            return True
        if dtype in (torch.float16, torch.bfloat16):
            return self._weights_fit_activation_dtype(dtype)
        return False

    def _native_gemm_eligible_dtype(self, dtype: torch.dtype) -> bool:
        """``_native_gemm_eligible`` for a dtype instead of a live tensor.

        ``autocast_active`` stays a per-forward check; every other input is a
        property of the payload, so the cached block-decode plan can hold it.
        """

        return dtype in (torch.float16, torch.bfloat16) and self._weights_fit_activation_dtype(
            dtype
        )

    def _block_decode_eligible(
        self, x_flat: torch.Tensor, *, fused: bool
    ) -> bool:
        """Whether a block decode kernel may serve this call.

        The decode keeps the reference arithmetic (FP32 scale application, one
        rounding into the activation dtype), so it is selected on the same
        payloads the portable block decode accepts, minus any payload whose
        decoded weight would overflow the activation dtype on that rounding.
        What it cannot do is run inside a traced/exported graph: the launch is
        an opaque Python call, so ``torch.compile``/``export`` keep the Torch
        decode and its exact graph behaviour. CUDA-graph capture can use a
        plan warmed for the current payload. Autocast uses the wide Torch path
        so it cannot narrow GEMM operands after the range check.

        ``fused`` selects the W8A16 product that folds the decode into the
        GEMM. It needs the exact divisible 128-wide block layout, a range-safe
        payload, and no autograd graph on the activation, weight, scale or
        bias; every other range-safe payload uses the single-pass decode
        followed by ``matmul_fp32_reduce``.
        """

        if not x_flat.is_contiguous():
            return False
        if not self._block_decode_available(x_flat.device, x_flat.dtype):
            return False
        decode, fused_ok = self._block_decode_plan(x_flat.device, x_flat.dtype)
        if not fused:
            return decode
        if not fused_ok:
            return False
        limit = (
            _FUSED_DECODE_MAX_ROWS_WIDE
            if self.out_features >= _FUSED_DECODE_WIDE_OUT_FEATURES
            else _FUSED_DECODE_MAX_ROWS
        )
        if x_flat.shape[0] > limit:
            # A measured crossover: past these row counts a general GEMM beats
            # this kernel's decode-in-the-loop tiling, so the single-pass
            # decode is the faster of the two.
            return False
        return not (
            torch.is_grad_enabled()
            and (
                x_flat.requires_grad
                or self.weight.requires_grad
                or self.weight_scale_inv.requires_grad
                # The bias is added inside the opaque CUDA epilogue, so a
                # trainable bias needs the differentiable decode path too
                # (#5402). A frozen bias is a constant and keeps the fused
                # product.
                or (self.bias is not None and self.bias.requires_grad)
            )
        )

    def _block_decode_available(
        self, device: torch.device, dtype: torch.dtype
    ) -> bool:
        """Whether a block decode may launch for *dtype* on *device*.

        The payload plan is independent of the activation tensor's values, so
        a caller holding only the FP8 code plane (the W8A8 per-token fast
        branch) can test the same dispatch predicate without materialising the
        FP32 activation plane first.
        """

        if self.weight_scale_method != "block" or _is_compiling() or autocast_active(device.type):
            return False
        if device != self.weight.device:
            return False
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        decode, _ = self._block_decode_plan(device, dtype)
        return decode

    def _forward_block_decode(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Bounded single-pass block decode, then the shared FP32-reduced GEMM.

        Each decoded weight panel is a temporary of this call only: it is
        released after its output-column GEMM, so no decoded or expanded weight
        outlives its consuming operation.  When the full weight already fits
        the panel budget, the call keeps the original single-GEMM path.
        """

        device = x_flat.device
        weight = self.weight
        scale = self.weight_scale_inv
        if weight.device != device:
            weight = weight.to(device=device)
        if scale.device != device or scale.dtype != torch.float32:
            # The per-block scale is tiny next to the payload, and the kernel
            # divides in FP32 like the reference decode.
            scale = scale.to(device=device, dtype=torch.float32)
        block_rows, block_cols = self.weight_block_size
        rows, in_features = x_flat.shape
        out_features = weight.shape[0]
        block_size = (int(block_rows), int(block_cols))
        inverse = self.weight_scale_semantics != "multiplier"
        if rows == 0 or out_features == 0:
            return torch.empty(
                (rows, out_features), dtype=x_flat.dtype, device=device
            )
        bias_tileable = (
            bias is None
            or bias.numel() == 1
            or (bias.ndim == 1 and bias.shape[0] == out_features)
            or (bias.ndim == 2 and bias.shape[0] == 1 and bias.shape[1] == out_features)
        )
        tile_columns = (
            _block_decode_tile_columns(
                out_features,
                in_features,
                rows,
                x_flat.dtype,
                int(block_rows),
            )
            if bias_tileable
            else out_features
        )

        def bias_tile(start: int, stop: int) -> torch.Tensor | None:
            if bias is None or bias.numel() == 1:
                return bias
            if bias.ndim == 1:
                return bias[start:stop]
            return bias[:, start:stop]

        if tile_columns >= out_features:
            codes = fp8_block_decode(
                weight,
                scale,
                block_size=block_size,
                inverse=inverse,
                dtype=x_flat.dtype,
            )
            out = matmul_fp32_reduce(x_flat, codes.t(), bias=bias)
            if x_flat.dtype == torch.bfloat16 and not out.requires_grad:
                # A finite BF16 operand can still overflow an FP32 dot product.
                # Revisit only the nonfinite outputs on-device, without retaining
                # the decoded weight or synchronizing the CPU with the result.
                return _repair_bf16(x_flat, codes, out, bias)
            return out

        needs_grad = torch.is_grad_enabled() and (
            x_flat.requires_grad
            or (bias is not None and bias.requires_grad)
        )
        parts: list[torch.Tensor] | None = [] if needs_grad else None
        out = (
            None
            if needs_grad
            else torch.empty((rows, out_features), dtype=x_flat.dtype, device=device)
        )
        for start in range(0, out_features, tile_columns):
            stop = min(out_features, start + tile_columns)
            codes = fp8_block_decode(
                weight[start:stop],
                scale[start // block_rows : stop // block_rows],
                block_size=block_size,
                inverse=inverse,
                dtype=x_flat.dtype,
            )
            bias_chunk = bias_tile(start, stop)
            part = matmul_fp32_reduce(x_flat, codes.t(), bias=bias_chunk)
            if x_flat.dtype == torch.bfloat16 and not part.requires_grad:
                # Repair each output-column panel independently.  The repair
                # kernel reads only this panel's decoded codes and bias slice.
                part = _repair_bf16(x_flat, codes, part, bias_chunk)
            if parts is not None:
                parts.append(part)
            else:
                out[:, start:stop].copy_(part)
                del part
            del codes
        if parts is not None:
            return torch.cat(parts, dim=1)
        return out

    def _forward_portable_block_matmul(
        self,
        x_flat: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Torch block-scale decode for payloads the CUDA path cannot serve.

        The reference block decode casts the exact FP8 codes to the activation
        dtype and applies the block scale before the GEMM.  Output columns are
        independent, so a wide projection decodes and multiplies one bounded
        panel at a time under the ``_FP8_BLOCK_DECODE_SCRATCH_BYTES`` combined
        budget.  Padded grids decode through ``_decode_block_panel``, which
        bounds each chunk's internal planes independently; exact divisible
        grids keep their block-view cast.  Each panel keeps the exact block
        layout and mixed-dtype scale op, so the arithmetic matches the
        full-width path; only the GEMM tile width can change the last
        reduction bits.
        """

        device = x_flat.device
        weight = self.weight if weight is None else weight
        if weight.device != device:
            weight = weight.to(device=device)
        block_rows, block_cols = self.weight_block_size
        block_rows, block_cols = int(block_rows), int(block_cols)
        rows, in_features = x_flat.shape
        out_features, _ = weight.shape
        scale = self.weight_scale_inv
        if rows == 0 or out_features == 0:
            return torch.empty(
                (rows, out_features), dtype=x_flat.dtype, device=device
            )
        bias_tileable = (
            bias is None
            or bias.numel() == 1
            or (bias.ndim == 1 and bias.shape[0] == out_features)
            or (bias.ndim == 2 and bias.shape[0] == 1 and bias.shape[1] == out_features)
        )
        tile_columns = (
            _block_decode_tile_columns(
                out_features,
                in_features,
                rows,
                x_flat.dtype,
                block_rows,
            )
            if bias_tileable
            else out_features
        )

        def bias_tile(start: int, stop: int) -> torch.Tensor | None:
            if bias is None or bias.numel() == 1:
                return bias
            if bias.ndim == 1:
                return bias[start:stop]
            return bias[:, start:stop]

        def decode_panel(start: int, stop: int) -> torch.Tensor:
            if not self._block_scale_matches_weight():
                return self._decode_block_panel(
                    start,
                    stop,
                    target_device=device,
                    target_dtype=x_flat.dtype,
                    compute_dtype=torch.float32,
                    weight=weight,
                    scale_inv=scale,
                )
            codes = weight[start:stop].to(dtype=x_flat.dtype)
            blocks = codes.view(
                (stop - start) // block_rows,
                block_rows,
                in_features // block_cols,
                block_cols,
            )
            scale_panel = scale[start // block_rows : stop // block_rows]
            # Keep the scale in FP32: the mixed-dtype in-place op promotes to
            # FP32, divides there and rounds once into the activation dtype.
            if self.weight_scale_semantics == "multiplier":
                blocks.mul_(scale_panel[:, None, :, None])
            else:
                blocks.div_(scale_panel[:, None, :, None])
            return codes.t()

        if tile_columns >= out_features:
            weight_panel = decode_panel(0, out_features)
            return matmul_fp32_reduce(x_flat, weight_panel, bias=bias)

        needs_grad = torch.is_grad_enabled() and (
            x_flat.requires_grad
            or (bias is not None and bias.requires_grad)
            or self.weight.requires_grad
            or self.weight_scale_inv.requires_grad
        )
        parts: list[torch.Tensor] | None = [] if needs_grad else None
        out = (
            None
            if needs_grad
            else torch.empty((rows, out_features), dtype=x_flat.dtype, device=device)
        )
        for start in range(0, out_features, tile_columns):
            stop = min(out_features, start + tile_columns)
            weight_panel = decode_panel(start, stop)
            part = matmul_fp32_reduce(
                x_flat, weight_panel, bias=bias_tile(start, stop)
            )
            del weight_panel
            if parts is not None:
                parts.append(part)
            else:
                out[:, start:stop].copy_(part)
                del part
        if parts is not None:
            return torch.cat(parts, dim=1)
        return out

    def _forward_quantized_block_decode(
        self,
        x_q: torch.Tensor,
        scale_a: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        out_dtype: torch.dtype,
        out_device: torch.device,
        portable: bool = False,
    ) -> torch.Tensor:
        """Per-token W8A8 block product with bounded activation/product planes.

        The FP8 code plane stays whole, but the FP32 activation copy and the
        FP32 GEMM product are bounded to row and output-column slices.  Both
        axes are independent in the block decode, the FP32 reduction and the
        per-token epilogue, so each slice writes its rounded result straight
        into the visible activation-dtype output.  When the whole planes
        already fit ``_FP8_W8A8_BLOCK_FULL_BYTES`` the original whole-plane
        path runs unchanged.

        ``portable`` selects the Torch block decode for payloads whose native
        decode is unavailable (non-divisible blocks, CPU, autocast or tracing).
        Small whole-plane payloads keep the original single-GEMM path up to
        ``_FP8_W8A8_BLOCK_FULL_FALLBACK_BYTES``; larger payloads decode each
        output-column panel through ``_decode_block_panel``, whose internal
        planes are bounded independently, and reuse one FP32 activation plane
        across panels when only one row chunk is needed.
        """

        device = x_q.device
        weight = self.weight
        scale = self.weight_scale_inv
        if weight.device != device:
            weight = weight.to(device=device)
        if scale.device != device or scale.dtype != torch.float32:
            scale = scale.to(device=device, dtype=torch.float32)
        rows, in_features = x_q.shape
        out_features = weight.shape[0]
        block_rows, block_cols = self.weight_block_size
        block_rows, block_cols = int(block_rows), int(block_cols)
        block_size = (block_rows, block_cols)
        inverse = self.weight_scale_semantics != "multiplier"
        bias_work = None if bias is None else bias.to(device=device)

        if rows == 0 or out_features == 0:
            return torch.empty(
                (rows, out_features), dtype=out_dtype, device=out_device
            )

        fits_whole_plane = _w8a8_block_fits_whole_plane(
            rows, in_features, out_features
        )
        if not portable and fits_whole_plane:
            activations = x_q.float()
            product = self._forward_block_decode(activations)
            del activations
            return _scale_per_token_output(
                product,
                scale_a,
                out_device=out_device,
                out_dtype=out_dtype,
                bias=bias_work,
            )

        row_chunk = _w8a8_block_row_chunk(rows, in_features)
        col_tile = _block_decode_tile_columns(
            out_features,
            in_features,
            row_chunk,
            torch.float32,
            block_rows,
            budget_bytes=(
                _FP8_BLOCK_FALLBACK_PANEL_BYTES if portable else None
            ),
        )
        if portable and fits_whole_plane:
            full_plane_bytes = 4 * (
                rows * in_features
                + out_features * in_features
                + rows * out_features
            )
            if full_plane_bytes <= _FP8_W8A8_BLOCK_FULL_FALLBACK_BYTES:
                activations = x_q.float()
                weight = self.dequantize_weight(
                    device=device, dtype=torch.float32
                )
                product = torch.mm(activations, weight)
                del weight, activations
                return _scale_per_token_output(
                    product,
                    scale_a,
                    out_device=out_device,
                    out_dtype=out_dtype,
                    bias=bias_work,
                )
        out = torch.empty((rows, out_features), dtype=out_dtype, device=out_device)
        row_chunks = (rows + row_chunk - 1) // row_chunk
        col_panels = (out_features + col_tile - 1) // col_tile
        # Row-outer repeats the weight decode once per row chunk; column-outer
        # repeats the FP8->FP32 activation conversion once per column panel.
        # Pick the cheaper order from the shape alone (never from tensor data).
        # A single row chunk keeps its FP32 activation plane beside the panel
        # and avoids repeating that conversion for every column panel.  A
        # single column panel likewise decodes its weight only once.
        row_outer = (
            row_chunks > 1
            and col_panels > 1
            and row_chunks * out_features <= col_panels * rows
        )

        def bias_slice(
            row_start: int, row_stop: int, col_start: int, col_stop: int
        ) -> torch.Tensor | None:
            if bias_work is None or bias_work.numel() == 1 or bias_work.ndim == 0:
                return bias_work
            if bias_work.ndim == 1:
                return (
                    bias_work[col_start:col_stop]
                    if bias_work.shape[0] == out_features
                    else bias_work
                )
            if bias_work.ndim == 2:
                col = (
                    bias_work[:, col_start:col_stop]
                    if bias_work.shape[-1] == out_features
                    else bias_work
                )
                if col.shape[0] == rows and col.shape[0] != 1:
                    return col[row_start:row_stop]
                return col
            return bias_work

        def decode_weight(col_start: int, col_stop: int) -> torch.Tensor:
            if portable:
                return self._decode_block_panel(
                    col_start,
                    col_stop,
                    target_device=device,
                    target_dtype=torch.float32,
                    compute_dtype=torch.float32,
                    weight=weight,
                    scale_inv=scale,
                )
            return fp8_block_decode(
                weight[col_start:col_stop],
                scale[col_start // block_rows : col_stop // block_rows],
                block_size=block_size,
                inverse=inverse,
                dtype=torch.float32,
            ).t()

        if row_outer:
            for row_start in range(0, rows, row_chunk):
                row_stop = min(rows, row_start + row_chunk)
                activations = x_q[row_start:row_stop].float()
                for col_start in range(0, out_features, col_tile):
                    col_stop = min(out_features, col_start + col_tile)
                    weight_panel = decode_weight(col_start, col_stop)
                    part = matmul_fp32_reduce(activations, weight_panel)
                    del weight_panel
                    _scale_per_token_output(
                        part,
                        scale_a[row_start:row_stop],
                        out_device=out_device,
                        out_dtype=out_dtype,
                        bias=bias_slice(
                            row_start, row_stop, col_start, col_stop
                        ),
                        out=out[row_start:row_stop, col_start:col_stop],
                    )
                    del part
                del activations
        else:
            shared_activations = (
                x_q.float() if row_chunks == 1 else None
            )
            for col_start in range(0, out_features, col_tile):
                col_stop = min(out_features, col_start + col_tile)
                weight_panel = decode_weight(col_start, col_stop)
                for row_start in range(0, rows, row_chunk):
                    row_stop = min(rows, row_start + row_chunk)
                    if shared_activations is not None:
                        activations = shared_activations
                    else:
                        activations = x_q[row_start:row_stop].float()
                    part = matmul_fp32_reduce(activations, weight_panel)
                    if shared_activations is None:
                        del activations
                    _scale_per_token_output(
                        part,
                        scale_a[row_start:row_stop],
                        out_device=out_device,
                        out_dtype=out_dtype,
                        bias=bias_slice(
                            row_start, row_stop, col_start, col_stop
                        ),
                        out=out[row_start:row_stop, col_start:col_stop],
                    )
                    del part
                del weight_panel
            del shared_activations
        return out

    def _forward_block_gemv(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Block-scaled W8A16 product with no decoded-weight temporary."""

        device = x_flat.device
        weight = self.weight
        scale = self.weight_scale_inv
        if weight.device != device:
            weight = weight.to(device=device)
        if scale.device != device or scale.dtype != torch.float32:
            scale = scale.to(device=device, dtype=torch.float32)
        block_rows, block_cols = self.weight_block_size
        from ...utils.fp8_block_triton import fp8_block_gemv

        return fp8_block_gemv(
            x_flat,
            weight,
            scale,
            block_size=(int(block_rows), int(block_cols)),
            inverse=self.weight_scale_semantics != "multiplier",
            bias=bias,
        )

    def _forward_lean_scaled_matmul(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Decode FP8 codes straight to the activation dtype and scale the output.

        The cast, and the in-place block scaling, exist only for this call. No
        decoded weight is stored on the module, so a repeated forward re-reads
        the packed payload (and observes any mutation of it).

        For BF16 row/tensor scales, an ordinary single-GEMM path applies the
        scale in a CUDA epilogue that widens nonfinite results and near bias
        cancellation. The Torch prescale split stays the fallback for
        compilation, unavailable CUDA kernels, and trainable bias.
        """

        device = x_flat.device
        weight = self.weight
        if weight.device != device:
            weight = weight.to(device=device)

        if self.weight_scale_method == "block":
            if self._block_decode_eligible(x_flat, fused=False):
                return self._forward_block_decode(x_flat, bias=bias)
            return self._forward_portable_block_matmul(
                x_flat, bias=bias, weight=weight
            )

        scale = self.weight_scale_inv
        if scale.device != device or scale.dtype != torch.float32:
            scale = scale.to(device=device, dtype=torch.float32)
        if self.weight_scale_method == "row":
            scale = scale.view(-1)
        elif scale.ndim > 1 and scale.numel() == 1:
            # Checkpoints may retain singleton matrix axes on a tensor scale.
            scale = scale.reshape(())
        inverse = self.weight_scale_semantics != "multiplier"
        bias_fp32 = None
        if bias is not None:
            bias_fp32 = bias.to(device=device, dtype=torch.float32)

        # Ordinary BF16 ranges take one M-row GEMM; the CUDA epilogue applies
        # the scale and bias and repairs exceptional elements in FP64.
        # During a torch.compile trace the opaque kernel is not traceable, so
        # the Torch prescale path below keeps the full graph. That path also
        # preserves the gradient of a trainable bias.
        if (
            x_flat.dtype == torch.bfloat16
            and x_flat.numel() > 0
            and not _is_compiling()
            and fp8_lean_epilogue_supported(device, x_flat.shape[1])
            # CUDA grid.y indexes output tiles and is limited to 65535 blocks.
            and weight.shape[0] <= 65535 * (64 if x_flat.shape[0] <= 16 else 256)
            and (bias is None or bias.dim() <= 1)
            and not (bias is not None and bias.requires_grad and torch.is_grad_enabled())
        ):
            safe_exponent, min_activation = self._lean_prescale_limits()
            activations, restore = fp8_lean_prescale(
                x_flat, safe_exponent=safe_exponent, min_activation=min_activation
            )
            rows, in_features = x_flat.shape
            out_features = weight.shape[0]
            tile_budget = (
                _FP8_LEAN_TILE_SMALL_ROW_BYTES
                if rows <= _FP8_LEAN_TILE_ROWS
                else _FP8_LEAN_TILE_BYTES
            )
            code_budget = (
                _FP8_LEAN_CODE_SMALL_ROW_BYTES
                if rows <= _FP8_LEAN_TILE_ROWS
                else _FP8_LEAN_CODE_BYTES
            )
            tile_columns = _lean_tile_columns(
                out_features, in_features, rows, tile_budget, code_budget
            )
            if tile_columns >= out_features:
                codes = weight.to(dtype=x_flat.dtype)
                product = torch.mm(activations, codes.t(), out_dtype=torch.float32)
                del activations
                return fp8_lean_epilogue(
                    product,
                    x_flat,
                    codes,
                    scale,
                    bias_fp32,
                    restore,
                    inverse=inverse,
                    min_activation=min_activation,
                )
            out = torch.empty(
                (rows, out_features), dtype=x_flat.dtype, device=device
            )
            return fp8_lean_epilogue_tiled(
                activations,
                weight,
                x_flat,
                scale,
                bias_fp32,
                restore,
                out,
                inverse=inverse,
                min_activation=min_activation,
                tile_columns=tile_columns,
            )

        rows, in_features = x_flat.shape
        out_features = weight.shape[0]
        two_part = x_flat.dtype == torch.bfloat16 and x_flat.numel() > 0
        gemm_factor = 2 if two_part else 1
        # The whole-plane path already stays small for narrow or short layers;
        # keep its single-panel staging instead of paying tile/chunk overhead.
        full_bytes = (
            2 * out_features * in_features
            + 4 * gemm_factor * rows * out_features
            + (24 if two_part else 4) * rows * out_features
            + 2 * rows * out_features
        )
        if out_features <= 0 or full_bytes <= _FP8_LEAN_FALLBACK_FULL_BYTES:
            activations, restore = self._prescale_lean_activations(x_flat)
            return _lean_full_output(
                activations,
                weight.to(dtype=x_flat.dtype),
                scale,
                bias_fp32,
                restore,
                inverse=inverse,
                dtype=x_flat.dtype,
            )

        # Decode-sized batches cast and GEMM bounded output-column tiles, which
        # stay cache-resident and never materialise the full code panel.  The
        # two-part BF16 GEMM doubles the row count, so narrow-output wide-K
        # shapes keep one full-width GEMM instead of splitting it.
        if rows <= _FP8_LEAN_FALLBACK_COLUMN_TILE_ROWS and (
            not two_part or out_features > in_features
        ):
            activations, restore = self._prescale_lean_activations(x_flat)
            tile_columns = _lean_tile_columns(
                out_features,
                in_features,
                rows,
                _FP8_LEAN_TILE_SMALL_ROW_BYTES,
                _FP8_LEAN_CODE_SMALL_ROW_BYTES,
                product_rows=2 * rows if two_part else rows,
            )
            out = torch.empty(
                (rows, out_features), dtype=x_flat.dtype, device=device
            )
            for start in range(0, out_features, tile_columns):
                stop = min(out_features, start + tile_columns)
                codes = weight[start:stop].to(dtype=x_flat.dtype)
                product = torch.mm(activations, codes.t(), out_dtype=torch.float32)
                del codes
                _lean_torch_epilogue(
                    product,
                    _lean_slice_metadata(scale, start, stop, out_features),
                    _lean_slice_metadata(bias_fp32, start, stop, out_features),
                    restore,
                    out,
                    start=start,
                    stop=stop,
                    inverse=inverse,
                    scratch_bytes=_FP8_LEAN_FALLBACK_EPILOGUE_BYTES,
                )
                del product
            return out

        # Larger batches keep the full output width per GEMM and bound the
        # activation operand, FP32 product and FP64 epilogue by row chunks.
        per_row = gemm_factor * (2 * in_features + 4 * out_features)
        budget_rows = _FP8_LEAN_FALLBACK_CHUNK_BYTES // max(1, per_row)
        if budget_rows > 0:
            budget_rows = 1 << (budget_rows.bit_length() - 1)
        chunk_rows = max(
            1,
            _FP8_LEAN_FALLBACK_MIN_CHUNK_ROWS,
            budget_rows,
        )
        out = torch.empty(
            (rows, out_features), dtype=x_flat.dtype, device=device
        )
        codes = weight.to(dtype=x_flat.dtype)
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            activations, restore = self._prescale_lean_activations(
                x_flat[start:stop]
            )
            product = torch.mm(activations, codes.t(), out_dtype=torch.float32)
            _lean_torch_epilogue(
                product,
                scale,
                bias_fp32,
                restore,
                out[start:stop],
                start=0,
                stop=out_features,
                inverse=inverse,
                scratch_bytes=_FP8_LEAN_FALLBACK_EPILOGUE_BYTES,
            )
            del activations, restore, product
        return out

    def _lean_prescale_limits(self) -> tuple[int, float]:
        fp8 = torch.finfo(self.fp8_dtype)
        fp32 = torch.finfo(torch.float32)
        # Bound |x|max * |code|max * K, leaving headroom for the FP32 sum.
        safe_exponent = math.floor(
            math.log2(fp32.max * _LEAN_UNSCALED_HEADROOM / (fp8.max * max(self.in_features, 1)))
        )
        min_activation = fp32.tiny / (fp8.tiny * fp8.eps)
        return safe_exponent, min_activation

    def _prescale_lean_activations(
        self, x_flat: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Traceable Torch fallback for extreme BF16 rows.

        Used on CPU, when native prescaling is unavailable, and inside torch.compile
        traces. Feed both parts to one GEMM so no device value controls launch
        or allocation. The second part keeps small activations from vanishing
        when an outlier in the same row forces the first part to shrink.
        """
        if x_flat.dtype != torch.bfloat16 or x_flat.numel() == 0:
            return x_flat, None

        safe_exponent, min_activation = self._lean_prescale_limits()
        rows, cols = x_flat.shape
        combined = torch.empty((2 * rows, cols), dtype=x_flat.dtype, device=x_flat.device)
        restore = torch.empty((rows, 1), dtype=torch.float32, device=x_flat.device)
        large_part = combined[:rows]
        small_part = combined[rows:]

        # Each row's magnitude, mask and part writes are independent. Bound
        # the working rows and fill the returned two-part operand in place,
        # instead of holding four full-size part planes beside a concatenate.
        chunk_rows = max(1, _FP8_PRESCALE_SCRATCH_BYTES // max(1, cols * 3))
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            chunk = x_flat[start:stop]
            magnitude = chunk.detach().abs()
            row_max = magnitude.amax(dim=1, keepdim=True).float()
            exponent = (torch.ceil(torch.log2(row_max)) - safe_exponent).clamp_min(0)
            # Preserve ordinary, zero, and non-finite rows in the main operand.
            exponent = torch.where(torch.isfinite(row_max), exponent, 0.0)
            restore_chunk = torch.exp2(exponent)
            restore[start:stop] = restore_chunk

            # Keep products with the smallest nonzero FP8 code out of the FP32
            # subnormal range whenever a row needs shifting. The low-magnitude
            # part uses a positive shift so even the smallest BF16 input survives.
            # Keep only one magnitude and one comparison tile live at peak.
            shifted = restore_chunk > 1
            below = magnitude < restore_chunk * min_activation
            del magnitude
            small = shifted & below
            del below
            large_chunk = large_part[start:stop]
            large_chunk.copy_(chunk)
            large_chunk.masked_fill_(small, 0.0)
            large_chunk.mul_(restore_chunk.reciprocal().to(x_flat.dtype))
            small_chunk = small_part[start:stop]
            small_chunk.copy_(chunk)
            small_chunk.masked_fill_(~small, 0.0)
            small_chunk.mul_(_LEAN_SMALL_ACTIVATION_BOOST)
            del small
        return combined, restore

    def _recover_cpu_bf16(self, output: torch.Tensor, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        # The decoded FP32 weight itself may already be infinite. Retry from
        # the stored codes so scaling, reduction and bias all stay in FP64.
        def retry(out, x, bias):
            return self._forward_wide_matmul(
                x,
                self.weight,
                self.weight_scale_inv,
                bias,
                defer_scale=False,
            )

        finite = torch.isfinite(output).all()
        if dynamo_is_compiling():
            return torch.cond(finite, lambda out, x, bias: out.clone(), retry, (output, x, bias))
        return output if bool(finite) else retry(output, x, bias)

    def _needs_wide_fallback(self) -> bool:
        if self.weight_scale_method not in {"row", "tensor"}:
            return False
        if self.fp8_format == "float8_e8m0fnu" or self.weight_scale_inv.numel() == 0:
            return False
        bound = self._decoded_weight_absmax_bound()
        return bound is None or bound > float(torch.finfo(torch.float32).max)

    def _forward_wide_matmul(
        self,
        x_flat: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        defer_scale: bool,
    ) -> torch.Tensor:
        device = x_flat.device
        if device.type == "mps" or (
            device.type == "xpu" and not torch.xpu.get_device_properties(device).has_fp64
        ):
            device = torch.device("cpu")
        needs_cpu_cast = self._native_dequant_disabled or (
            not IS_ROCM
            and any(
                dev.type == "cuda" and not device_supports_native_fp8(dev)
                for dev in (weight.device, device)
            )
        )
        cast_device = torch.device("cpu") if needs_cpu_cast else device
        scale_arg = scales
        scales = scales.to(device=device, dtype=torch.float64)
        if self.weight_scale_method == "row":
            scales = scales.reshape(-1)
        apply_scale = torch.Tensor.mul_ if self.weight_scale_semantics == "multiplier" else torch.Tensor.div_
        x_wide = x_flat.to(device=device, dtype=torch.float64)
        out_features, in_features = weight.shape
        if x_wide.shape[0] == 0 or out_features == 0:
            return torch.empty(
                (x_wide.shape[0], out_features), dtype=x_flat.dtype, device=x_flat.device
            )
        bias_wide = (
            None
            if bias is None
            else bias.to(device=device, dtype=torch.float64)
        )
        # Output columns are independent. Decode one bounded FP64 weight chunk
        # at a time, apply the scale/bias and cast it, then assemble the output
        # in the activation dtype. A small projection keeps its single GEMM.
        chunk_cols = max(
            1,
            _FP8_WIDE_SCRATCH_BYTES // max(1, in_features * 12),
        )
        if chunk_cols < out_features and chunk_cols >= 128:
            chunk_cols -= chunk_cols % 128
        parts = []
        for start in range(0, out_features, chunk_cols):
            stop = min(out_features, start + chunk_cols)
            # Casting through FP32 preserves all FP8 code values.
            codes = self._decode_weight_chunk(
                start,
                stop,
                target_device=device,
                target_dtype=torch.float64,
                compute_dtype=torch.float64,
                cast_device=cast_device,
                apply_scale=not defer_scale,
                weight=weight,
                scale_inv=scale_arg,
            )
            part = torch.matmul(x_wide, codes.t())
            del codes
            if defer_scale:
                scale_chunk = (
                    scales[start:stop]
                    if self.weight_scale_method == "row" and scales.numel() > 1
                    else scales
                )
                apply_scale(part, scale_chunk)
            if bias_wide is not None:
                bias_chunk = (
                    bias_wide[..., start:stop]
                    if bias_wide.ndim > 0
                    and bias_wide.shape[-1] == out_features
                    and bias_wide.numel() > 1
                    else bias_wide
                )
                part = part + bias_chunk
            parts.append(part.to(device=x_flat.device, dtype=x_flat.dtype))
            del part
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=1)

    def _forward_block_fp32_matmul(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Bounded FP32 decode and matmul for block payloads the lean path declines.

        The block decode is widened to FP32 before the reduction when the
        activation dtype cannot hold the decoded weight (CPU, autocast or FP32
        activations).  The original single-GEMM plane is kept when its
        activation, weight and product fit ``_FP8_BLOCK_FALLBACK_FULL_BYTES``.
        Larger projections tile activation rows under
        ``_FP8_BLOCK_FALLBACK_ACT_BYTES`` and output columns under
        ``_FP8_BLOCK_FALLBACK_PANEL_BYTES``.  Output columns and activation
        rows are independent, so each output element keeps the original FP32
        arithmetic and is rounded once into the activation dtype; a single row
        chunk reuses its FP32 activation plane across column panels, and a
        differentiable call concatenates row tiles then column tiles.
        """

        device = x_flat.device
        weight = self.weight
        if weight.device != device:
            weight = weight.to(device=device)
        rows, in_features = x_flat.shape
        out_features = weight.shape[0]
        if rows == 0 or out_features == 0:
            return torch.empty(
                (rows, out_features), dtype=x_flat.dtype, device=device
            )
        full_plane_bytes = 4 * (
            rows * in_features
            + out_features * in_features
            + rows * out_features
        )
        if full_plane_bytes <= _FP8_BLOCK_FALLBACK_FULL_BYTES:
            weight = self.dequantize_weight(device=device, dtype=torch.float32)
            output = torch.matmul(x_flat.float(), weight)
            if bias is not None:
                bias = bias.to(device=device, dtype=torch.float32)
                output = output + bias
            output = output.to(x_flat.dtype)
            if (
                bias is not None
                and device.type == "cpu"
                and x_flat.dtype == torch.bfloat16
            ):
                return self._recover_cpu_bf16(output, x_flat, bias)
            return output
        block_rows = int(self.weight_block_size[0])
        bias_work = (
            None
            if bias is None
            else bias.to(device=device, dtype=torch.float32)
        )
        bias_tileable = (
            bias_work is None
            or bias_work.numel() == 1
            or (bias_work.ndim == 1 and bias_work.shape[0] == out_features)
            or (
                bias_work.ndim == 2
                and bias_work.shape[0] == 1
                and bias_work.shape[1] == out_features
            )
        )
        if bias_tileable:
            row_chunk = _block_fallback_row_chunk(rows, in_features)
            tile_columns = _block_decode_tile_columns(
                out_features,
                in_features,
                row_chunk,
                torch.float32,
                block_rows,
                budget_bytes=_FP8_BLOCK_FALLBACK_PANEL_BYTES,
            )
        else:
            row_chunk = rows
            tile_columns = out_features
        row_chunks = (rows + row_chunk - 1) // row_chunk
        col_panels = (out_features + tile_columns - 1) // tile_columns
        row_outer = (
            row_chunks > 1
            and col_panels > 1
            and row_chunks * out_features <= col_panels * rows
        )

        needs_grad = torch.is_grad_enabled() and (
            x_flat.requires_grad
            or self.weight.requires_grad
            or self.weight_scale_inv.requires_grad
            or (bias is not None and bias.requires_grad)
        )
        out = (
            None
            if needs_grad
            else torch.empty((rows, out_features), dtype=x_flat.dtype, device=device)
        )

        def bias_tile(
            row_start: int, row_stop: int, col_start: int, col_stop: int
        ) -> torch.Tensor | None:
            if bias_work is None or bias_work.numel() == 1 or bias_work.ndim == 0:
                return bias_work
            if bias_work.ndim == 1:
                return (
                    bias_work[col_start:col_stop]
                    if bias_work.shape[0] == out_features
                    else bias_work
                )
            if bias_work.ndim == 2:
                col = (
                    bias_work[:, col_start:col_stop]
                    if bias_work.shape[-1] == out_features
                    else bias_work
                )
                if col.shape[0] == rows and col.shape[0] != 1:
                    return col[row_start:row_stop]
                return col
            return bias_work

        def emit(
            row_start: int,
            row_stop: int,
            col_start: int,
            col_stop: int,
            part: torch.Tensor,
        ) -> torch.Tensor | None:
            bias_chunk = bias_tile(row_start, row_stop, col_start, col_stop)
            if bias_chunk is not None:
                part.add_(bias_chunk)
            if needs_grad:
                return part.to(x_flat.dtype)
            out[row_start:row_stop, col_start:col_stop].copy_(part)
            return None

        if row_outer:
            row_outputs: list[torch.Tensor] = []
            for row_start in range(0, rows, row_chunk):
                row_stop = min(rows, row_start + row_chunk)
                activations = x_flat[row_start:row_stop].float()
                row_parts: list[torch.Tensor] = []
                for col_start in range(0, out_features, tile_columns):
                    col_stop = min(out_features, col_start + tile_columns)
                    codes = self._decode_block_panel(
                        col_start,
                        col_stop,
                        target_device=device,
                        target_dtype=torch.float32,
                        compute_dtype=torch.float32,
                        weight=weight,
                    )
                    part = torch.matmul(activations, codes)
                    del codes
                    tile = emit(
                        row_start, row_stop, col_start, col_stop, part
                    )
                    if tile is not None:
                        row_parts.append(tile)
                    del part
                del activations
                if needs_grad:
                    row_outputs.append(torch.cat(row_parts, dim=1))
            result = (
                torch.cat(row_outputs, dim=0)
                if needs_grad
                else out
            )
        else:
            shared_activations = (
                x_flat.float() if row_chunks == 1 else None
            )
            col_outputs: list[torch.Tensor] = []
            for col_start in range(0, out_features, tile_columns):
                col_stop = min(out_features, col_start + tile_columns)
                codes = self._decode_block_panel(
                    col_start,
                    col_stop,
                    target_device=device,
                    target_dtype=torch.float32,
                    compute_dtype=torch.float32,
                    weight=weight,
                )
                col_parts: list[torch.Tensor] = []
                for row_start in range(0, rows, row_chunk):
                    row_stop = min(rows, row_start + row_chunk)
                    if shared_activations is not None:
                        activations = shared_activations
                    else:
                        activations = x_flat[row_start:row_stop].float()
                    part = torch.matmul(activations, codes)
                    if shared_activations is None:
                        del activations
                    tile = emit(
                        row_start, row_stop, col_start, col_stop, part
                    )
                    if tile is not None:
                        col_parts.append(tile)
                    del part
                del codes
                if needs_grad:
                    col_outputs.append(torch.cat(col_parts, dim=0))
            del shared_activations
            result = (
                torch.cat(col_outputs, dim=1)
                if needs_grad
                else out
            )
        if (
            bias is not None
            and device.type == "cpu"
            and x_flat.dtype == torch.bfloat16
        ):
            return self._recover_cpu_bf16(result, x_flat, bias)
        return result

    def _forward_dequant_matmul(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self._uses_per_token_activations(x_flat):
            return self._forward_quantized_wide_matmul(x_flat, bias)
        # Block scales cannot move into an output epilogue, so a block-scaled
        # payload takes a fused product (no decoded temporary at all) or the
        # single-pass CUDA decode here. Each checks its range before
        # narrowing weights. Other payloads use the Torch paths below.
        if self._block_decode_eligible(x_flat, fused=True):
            return self._forward_block_gemv(x_flat, bias=bias)
        if self._block_decode_eligible(x_flat, fused=False):
            return self._forward_block_decode(x_flat, bias=bias)
        if self._lean_epilogue_eligible(x_flat):
            return self._forward_lean_scaled_matmul(x_flat, bias=bias)
        if not self._native_gemm_eligible(x_flat):
            # Decode into temporary FP32 storage only when narrowing is not
            # range-safe: a decoded FP8 weight above the activation dtype's
            # finite range (for example 65536 under FP16) becomes inf and turns
            # a finite dot product into NaN. In-range weights take the native
            # GEMM with an FP32 reduction below, which also keeps a wide bias
            # wide.
            with torch.autocast(device_type=x_flat.device.type, enabled=False):
                if self._needs_wide_fallback():
                    bound = self._decoded_weight_absmax_bound()
                    defer_scale = bound is not None and math.isfinite(bound)
                    operands = (x_flat, self.weight, self.weight_scale_inv, bias)
                    if torch.is_grad_enabled() and any(
                        tensor is not None and tensor.requires_grad for tensor in operands
                    ):
                        # Recreate the decoded weight in backward from the packed
                        # operands instead of keeping an expanded copy alive.
                        return checkpoint(
                            self._forward_wide_matmul,
                            *operands,
                            defer_scale=defer_scale,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        )
                    return self._forward_wide_matmul(*operands, defer_scale=defer_scale)
                if self.weight_scale_method == "block":
                    return self._forward_block_fp32_matmul(x_flat, bias=bias)
                weight = self.dequantize_weight(device=x_flat.device, dtype=torch.float32)
                output = torch.matmul(x_flat.float(), weight)
                if bias is not None:
                    bias = bias.to(device=x_flat.device, dtype=torch.float32)
                    output = output + bias
                output = output.to(x_flat.dtype)
                if bias is not None and x_flat.device.type == "cpu" and x_flat.dtype == torch.bfloat16:
                    return self._recover_cpu_bf16(output, x_flat, bias)
                return output
        if self.weight_scale_method == "block":
            decoded_bytes = self.weight.numel() * torch.empty(
                0, dtype=x_flat.dtype
            ).element_size()
            if decoded_bytes <= _FP8_BLOCK_DECODE_SCRATCH_BYTES:
                weight = self.dequantize_weight(
                    device=x_flat.device, dtype=x_flat.dtype
                )
                return matmul_fp32_reduce(x_flat, weight, bias=bias)
            return self._forward_portable_block_matmul(x_flat, bias=bias)
        weight = self.dequantize_weight(device=x_flat.device, dtype=x_flat.dtype)
        return matmul_fp32_reduce(x_flat, weight, bias=bias)

    def optimize(
        self,
        backend: str = "inductor",
        mode: Optional[str] = None,
        fullgraph: bool = False,
    ) -> "TorchFP8Linear":
        """Compile the CPU dequant+matmul path after the caller explicitly opts in."""

        if self.optimized:
            return self
        if not TORCH_HAS_COMPILE or self.weight.device.type != "cpu":
            return self

        compiled = torch_compile(
            self._forward_dequant_matmul,
            backend=backend,
            mode=mode,
            fullgraph=fullgraph,
        )
        if compiled is self._forward_dequant_matmul:
            return self

        self._compiled_forward = compiled
        self.optimized = True
        log.info.once("Optimize: `TorchFP8Linear` CPU compilation triggered.")
        return self

    def _invalidate_compiled(self) -> None:
        self._compiled_forward = None
        self.optimized = False
        # A new payload, device or dtype invalidates the cached decode plan and
        # the range facts derived from it. Dropping the single plan tuple is the
        # whole reset: the value can never outlive its key (#5592).
        self._fp8_block_plan = None
        self._decoded_weight_cache = None
        self._scaled_mm_weight_scale_cache = None

    def clear_weight_cache(self) -> None:
        """Clear runtime decisions after a packed payload update."""

        self._invalidate_compiled()

    def _apply(self, fn, recurse=True):
        # Module.to()/half()/bfloat16() normally cast every floating buffer.
        # FP8 codes, inverse scales, and the checkpoint bias are storage
        # metadata; move their bytes without changing their native dtypes.
        native_buffers = {
            id(value): (value.dtype, value.shape)
            for name in ("weight", "weight_scale_inv", "bias")
            if isinstance(value := self._buffers.get(name), torch.Tensor)
        }

        def preserve_storage(tensor):
            native = native_buffers.get(id(tensor))
            if native is None:
                return fn(tensor)
            dtype, shape = native
            raw = fn(tensor.reshape(-1).view(torch.uint8))
            if raw.dtype != torch.uint8 or raw.numel() != tensor.numel() * tensor.element_size():
                raise RuntimeError("FP8 buffer move changed its packed byte representation")
            return raw.view(dtype).reshape(shape)

        result = super()._apply(preserve_storage, recurse=recurse)
        self._invalidate_compiled()
        # A device/dtype move invalidates the range bound and can change the
        # ``_scaled_mm`` answer (device index, output dtype). Re-resolve both
        # while still in eager code so the next capture/trace sees a warm
        # cache (#5195).
        self._warm_runtime_decisions()
        return result

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._invalidate_compiled()

    def _forward_quantized_wide_matmul(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Reduce per-token FP8 activations and add bias before output rounding."""

        # FP8 casts and FP64 arithmetic are not supported on every accelerator.
        x_work = x_flat if x_flat.device.type in {"cpu", "cuda"} else to_cpu(x_flat)
        device = x_work.device
        x_q, scale_a = self._quantize_input_for_scaled_mm(x_work)
        with fp32_epilogue_context(device.type):
            if self.weight_scale_method == "block":
                # Apply block scales before reducing K. Bound the product of
                # the unscaled activation codes and decoded weights separately
                # from the final, token-scaled output.
                bound = self._decoded_weight_absmax_bound()
                code_sum_max = torch.finfo(self.fp8_dtype).max * self.in_features
                cache = self._decoded_weight_cache
                if (
                    bound is not None
                    and cache is not None
                    and cache[3]
                    and bound * code_sum_max <= torch.finfo(torch.float32).max / 2
                ):
                    if x_q.is_contiguous() and self._block_decode_available(
                        device, torch.float32
                    ):
                        return self._forward_quantized_block_decode(
                            x_q,
                            scale_a,
                            bias,
                            out_dtype=x_flat.dtype,
                            out_device=x_flat.device,
                        )
                    return self._forward_quantized_block_decode(
                        x_q,
                        scale_a,
                        bias,
                        out_dtype=x_flat.dtype,
                        out_device=x_flat.device,
                        portable=True,
                    )
                else:
                    rows, out_features = x_q.shape[0], self.out_features
                    if rows == 0 or out_features == 0:
                        return torch.empty(
                            (rows, out_features), dtype=x_flat.dtype, device=x_flat.device
                        )
                    bias_work = None if bias is None else bias.to(device=device)
                    # Output columns are independent. Decode and reduce one
                    # bounded FP64 weight chunk at a time so the wide fallback
                    # never materialises a full N x K FP64 plane. Activation
                    # rows are independent too, so the FP64 activation and
                    # product planes are bounded row slices of that weight
                    # chunk, and the result is written directly into the
                    # activation-dtype output instead of concatenating parts.
                    chunk_cols = max(
                        1,
                        _FP8_W8A8_BLOCK_SCRATCH_BYTES // max(1, self.in_features * 8),
                    )
                    if chunk_cols < out_features and chunk_cols >= 128:
                        chunk_cols -= chunk_cols % 128
                    def bias_slice(start: int, stop: int) -> torch.Tensor | None:
                        if bias_work is None:
                            return None
                        if (
                            bias_work.ndim > 0
                            and bias_work.shape[-1] == out_features
                            and bias_work.numel() > 1
                        ):
                            return bias_work[..., start:stop]
                        return bias_work

                    if rows * self.in_features * 8 <= _FP8_W8A8_WIDE_ROW_BYTES:
                        chunk_rows = rows
                    else:
                        row_bytes = max(
                            1,
                            (self.in_features + min(chunk_cols, out_features)) * 8,
                        )
                        budget_rows = (
                            (_FP8_W8A8_WIDE_ROW_BYTES // row_bytes) // 1024
                        ) * 1024
                        chunk_rows = min(rows, max(1024, budget_rows))

                    if chunk_rows >= rows:
                        # The whole FP64 activation plane fits the budget, so
                        # keep the original single plane and output parts.
                        x_wide = x_q.double()
                        parts = []
                        for start in range(0, out_features, chunk_cols):
                            stop = min(out_features, start + chunk_cols)
                            weight = self._decode_weight_chunk(
                                start,
                                stop,
                                target_device=device,
                                target_dtype=torch.float64,
                                compute_dtype=torch.float64,
                            )
                            part = torch.mm(x_wide, weight.t())
                            del weight
                            part.mul_(scale_a)
                            bias_chunk = bias_slice(start, stop)
                            if bias_chunk is not None:
                                part = part + bias_chunk
                            parts.append(
                                part.to(device=x_flat.device, dtype=x_flat.dtype)
                            )
                            del part
                        if len(parts) == 1:
                            return parts[0]
                        return torch.cat(parts, dim=1)

                    # The FP64 activation plane exceeds the budget: process
                    # bounded row slices of each column chunk and write directly
                    # into the activation-dtype output, avoiding both a full
                    # FP64 activation plane and the parts/cat output copy.
                    out = torch.empty(
                        (rows, out_features), dtype=x_flat.dtype, device=x_flat.device
                    )
                    for start in range(0, out_features, chunk_cols):
                        stop = min(out_features, start + chunk_cols)
                        weight = self._decode_weight_chunk(
                            start,
                            stop,
                            target_device=device,
                            target_dtype=torch.float64,
                            compute_dtype=torch.float64,
                        )
                        bias_chunk = bias_slice(start, stop)
                        weight_t = weight.t()
                        for row_start in range(0, rows, chunk_rows):
                            row_stop = min(rows, row_start + chunk_rows)
                            x_chunk = x_q[row_start:row_stop].double()
                            part = torch.mm(x_chunk, weight_t)
                            del x_chunk
                            part.mul_(scale_a[row_start:row_stop])
                            if bias_chunk is not None:
                                bias_part = (
                                    bias_chunk[row_start:row_stop]
                                    if bias_chunk.ndim == 2
                                    and bias_chunk.shape[0] == rows
                                    else bias_chunk
                                )
                                part = part + bias_part
                            source = (
                                part
                                if part.device == out.device
                                else part.to(device=out.device)
                            )
                            out[row_start:row_stop, start:stop].copy_(source)
                            del source, part
                        del weight_t, weight
                    return out
            else:
                # Signed FP8 codes fit exactly in FP16. With an FP32 result,
                # this allows a low-precision GEMM without narrowing the sum.
                weight = self.weight.to(device=device)
                if device.type == "cuda" and _native_fp8_cast_supported(device, self.fp8_dtype, torch.float16):
                    output = torch.mm(x_q.half(), weight.half().t(), out_dtype=torch.float32)
                else:
                    output = torch.mm(x_q.float(), weight.float().t())
        weight_scale = None
        if self.weight_scale_method != "block":
            weight_scale = (
                self.weight_scale_inv.to(device=device, dtype=torch.float64).reshape(1, -1)
            )
        return _scale_per_token_output(
            output,
            scale_a,
            out_device=x_flat.device,
            out_dtype=x_flat.dtype,
            weight_scale=weight_scale,
            weight_scale_inverse=self.weight_scale_semantics == "inverse",
            bias=None if bias is None else bias.to(device=device),
        )

    def _forward_scaled_mm(self, x_flat: torch.Tensor) -> torch.Tensor:
        weight = self.weight if self.weight.device == x_flat.device else self.weight.to(device=x_flat.device)
        x_q, scale_a = self._quantize_input_for_scaled_mm(x_flat)
        scale_b = self._scaled_mm_weight_scale(device=x_flat.device)
        out_dtype = self._scaled_mm_out_dtype(x_flat)
        output = torch._scaled_mm(
            x_q,
            weight.t(),
            scale_a=scale_a,
            scale_b=scale_b,
            out_dtype=out_dtype,
        )
        if self.bias is None:
            output = output.to(x_flat.dtype)
        return output

    def forward(self, x: torch.Tensor):
        if x.shape[-1] != self.in_features:
            raise RuntimeError(f"TorchFP8Linear expected input width {self.in_features}, got {x.shape[-1]}.")
        if x.numel() == 0 or self.out_features == 0:
            out = empty_linear_output(x, self.out_features)
            if torch.is_grad_enabled():
                for operand in (self.weight, self.weight_scale_inv, self.bias):
                    if operand is None or not operand.requires_grad:
                        continue
                    zero = operand.reshape(-1)[:0].to(
                        device=out.device, dtype=out.dtype
                    ).sum()
                    out = out + zero
            if self.adapter is not None:
                out = finish_flat_adapter(x, out, self.adapter, math.prod(x.shape[:-1]))
            return out

        original_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1])
        bias = self.bias
        if bias is not None and bias.device != x_flat.device:
            bias = bias.to(device=x_flat.device)

        if self._can_use_scaled_mm(x_flat):
            if self._scaled_mm_weight_scale_is_finite(device=x_flat.device):
                try:
                    output = self._forward_scaled_mm(x_flat)
                except torch.OutOfMemoryError:
                    raise
                except Exception as exc:
                    self._scaled_mm_hard_disabled = True
                    log.warn.once(
                        f"FP8 `torch._scaled_mm` is unavailable for `{self.fp8_format}` on "
                        f"{x_flat.device} ({type(exc).__name__}: {exc}); "
                        "falling back to the per-token FP8 Torch matmul for this layer."
                    )
                    output = self._forward_dequant_matmul(x_flat, bias=bias)
                    bias = None
            else:
                output = self._forward_quantized_wide_matmul(x_flat, bias)
                bias = None
        elif self._compiled_forward is not None:
            try:
                output = self._compiled_forward(x_flat, bias=bias)
                bias = None
            except Exception as exc:
                log.warn.once(
                    f"FP8 compiled CPU forward failed; falling back to eager: {exc}"
                )
                self._invalidate_compiled()
                output = self._forward_dequant_matmul(x_flat, bias=bias)
                bias = None
        else:
            output = self._forward_dequant_matmul(x_flat, bias=bias)
            bias = None

        if bias is not None:
            output = (output + bias.to(dtype=output.dtype)).to(x_flat.dtype)

        return finish_adapter(x_flat, output, self.adapter).reshape(original_shape)


__all__ = ["TorchFP8Linear"]
